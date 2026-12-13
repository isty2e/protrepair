"""Read amino-acid chemistry without confusing selection with realization."""

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from protrepair.chemistry.component.template import ResidueTemplate
from protrepair.chemistry.microstate.bound_protonation import (
    BoundSiteProtonations,
    active_site_protonations,
    requested_site,
    site_protonation_run,
)
from protrepair.chemistry.microstate.catalog import (
    PeptideLinkage,
    PolymerChemicalSite,
)
from protrepair.chemistry.microstate.graph import MicrostateGraph
from protrepair.chemistry.microstate.polymer import PolymerMicrostateSite
from protrepair.chemistry.microstate.resolution import (
    AppliedMicrostateChoice,
    MicrostateConstraints,
    MicrostateResolution,
    MicrostateResolutionStatus,
    MicrostateSelectionBasis,
    SiteProtonationReason,
)
from protrepair.chemistry.peptide_caps import (
    LinkedPeptideCap,
    observe_linked_peptide_cap,
)
from protrepair.chemistry.retained_non_polymer.template_binding import (
    is_resolved_acyl_amide_link,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import (
    BackboneAvailability,
    active_backbone_availability,
    backbone_repair_run,
    unresolved_backbone,
)
from protrepair.structure.bound_peptide_ports import (
    BoundPeptidePorts,
    active_peptide_ports,
    peptide_port_run,
)
from protrepair.structure.constitution import (
    AtomSite,
    ResidueRole,
    StructureConstitution,
)
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.observation import StructureObservation
from protrepair.structure.peptide import PEPTIDE_CAP_COMPONENT_IDS
from protrepair.structure.slots import AtomIndex
from protrepair.structure.topology import (
    BondProvenance,
    BondRelationshipType,
    TopologyBond,
)


@dataclass(frozen=True, slots=True)
class PolymerChemistryBindings:
    """Capture the run-local inputs to polymer chemistry on a given structure."""

    backbone: BackboneAvailability | None = field(
        init=False, default_factory=active_backbone_availability
    )
    ports: BoundPeptidePorts | None = field(
        init=False, default_factory=active_peptide_ports
    )
    protonations: BoundSiteProtonations | None = field(
        init=False, default_factory=active_site_protonations
    )

    def is_current(self) -> bool:
        """Check whether all three original bindings are still active."""
        return (
            self.backbone is active_backbone_availability()
            and self.ports is active_peptide_ports()
            and self.protonations is active_site_protonations()
        )

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Use the captured bindings for a deferred read, then restore the caller's."""
        with (
            site_protonation_run(self.protonations),
            peptide_port_run(self.ports),
            backbone_repair_run(self.backbone),
        ):
            yield


def _hydrogen_parent(
    constitution: StructureConstitution,
    index: AtomIndex,
    bonds: tuple[TopologyBond, ...],
    named: str | None,
    charge: int | None,
) -> str:
    if charge not in (None, 0):
        raise ValueError("charged H is outside fixed-template chemistry")
    ref = constitution.atom_ref_at(index)
    parents = []
    untyped = []
    for bond in bonds:
        if bond.relationship_type is BondRelationshipType.HYDROGEN_BOND:
            continue
        other = bond.atom_index_2 if index == bond.atom_index_1 else bond.atom_index_1
        other_ref = constitution.atom_ref_at(other)
        if (
            other_ref.residue_id != ref.residue_id
            or constitution.atom_site_at(other).is_hydrogen()
            or bond.order not in (None, 1)
            or bond.aromatic
        ):
            raise ValueError("H attachment requires one local heavy parent")
        if bond.relationship_type is BondRelationshipType.COVALENT:
            parents.append(other_ref.atom_name)
        elif (
            bond.relationship_type is BondRelationshipType.UNKNOWN
            and bond.provenance is BondProvenance.SOURCE_EXPLICIT
        ):
            untyped.append(other_ref.atom_name)
        else:
            raise ValueError("unsupported H relationship")
    if len(parents) > 1:
        raise ValueError("H has multiple covalent parents")
    parent = parents[0] if parents else named
    if parent is None or any(other != parent for other in untyped):
        raise ValueError(f"unresolved H attachment: {ref.atom_name}")
    return parent


def input_declares_thiolate(structure: ProteinStructure, residue_id: ResidueId) -> bool:
    """Read SG=-1 from the original input, or the supplied canonical graph.

    Parameters
    ----------
    structure : ProteinStructure
        Current carrier; an available original observation takes precedence.
    residue_id : ResidueId
        Cysteine occurrence being assessed.

    Returns
    -------
    bool
        True for an explicit sulfur charge, never from the absence of HG.
    """
    sulfur = AtomRef(residue_id, "SG")
    if structure.provenance.replacement_for(residue_id) is not None:
        return False
    observation = structure.provenance.ingress.observation
    if observation is not None:
        return observation.formal_charge(sulfur) == -1
    index = structure.constitution.resolve_atom_index(sulfur)
    return index is not None and structure.topology.formal_charge(index) == -1


@dataclass(frozen=True, slots=True, eq=False)
class AminoAcidMicrostateContext:
    """Bind source evidence, applied choices and current bonds to one snapshot.

    Parameters
    ----------
    source : ProteinStructure
        Immutable snapshot. Build a new context after any chemistry edit.

    Notes
    -----
    The adjacency index is built once and shared across site queries. Resolution
    says which graph is selected; realization separately checks current atoms,
    charges and bonds. Neither operation changes the structure or places H.

    Raises
    ------
    TypeError
        The source is not a canonical structure.
    """

    source: ProteinStructure = field(repr=False)
    _bonds_by_atom: Mapping[AtomIndex, tuple[TopologyBond, ...]] = field(
        init=False, repr=False
    )
    _choices_by_residue: Mapping[ResidueId, tuple[AppliedMicrostateChoice, ...]] = (
        field(init=False, repr=False)
    )
    _hydrogen_attachment_memo: dict[
        tuple[ResidueId, int, int],
        tuple[PolymerMicrostateSite, MicrostateResolution, dict[str, str]],
    ] = field(default_factory=dict, init=False, repr=False, compare=False, hash=False)
    _linked_cap_memo: dict[ResidueId, LinkedPeptideCap | None] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.source, ProteinStructure):
            raise TypeError("microstate context requires a canonical structure")
        object.__setattr__(
            self, "_bonds_by_atom", self.source.topology.incident_bonds_by_atom()
        )
        overrides: dict[ResidueId, list[AppliedMicrostateChoice]] = defaultdict(list)
        for entry in self.source.provenance.microstate_choices:
            overrides[entry.residue_id].append(entry)
        object.__setattr__(
            self,
            "_choices_by_residue",
            MappingProxyType(
                {
                    residue_id: tuple(entries)
                    for residue_id, entries in overrides.items()
                }
            ),
        )

    def linked_peptide_cap(self, residue_id: ResidueId) -> LinkedPeptideCap | None:
        """Interpret occupied stock cap chemistry on the current carrier."""
        residue = self.source.constitution.residue_or_ligand(residue_id)
        if residue is None or residue.component_id not in PEPTIDE_CAP_COMPONENT_IDS:
            return None
        if residue_id not in self._linked_cap_memo:
            self._linked_cap_memo[residue_id] = observe_linked_peptide_cap(
                self.source, residue
            )
        return self._linked_cap_memo[residue_id]

    def external_heavy_bonds(self, atom_ref: AtomRef) -> tuple[TopologyBond, ...]:
        """Read inter-residue heavy relationships from this snapshot's adjacency.

        Parameters
        ----------
        atom_ref : AtomRef
            Stable identity of a present amino-acid atom.

        Returns
        -------
        tuple[TopologyBond, ...]
            External heavy edges, including unresolved and non-covalent links.
            Chemistry admission belongs to the caller.

        Raises
        ------
        AtomNotFoundError
            The atom is absent from this snapshot.
        """
        constitution = self.source.constitution
        index = constitution.atom_index(atom_ref)
        return tuple(
            bond
            for bond in self._bonds_by_atom.get(index, ())
            for other in bond.endpoint_pair()
            if other != index
            and constitution.atom_ref_at(other).residue_id != atom_ref.residue_id
            and not constitution.atom_site_at(other).is_hydrogen()
        )

    def existing_hydrogen_preferences(
        self, residue_id: ResidueId, site: PolymerMicrostateSite
    ) -> tuple[MicrostateConstraints, ...]:
        """Read a compatible H-bearing inventory as a preference, not evidence.

        Parameters
        ----------
        residue_id : ResidueId
            Amino-acid occurrence in this snapshot.
        site : PolymerMicrostateSite
            Catalogued chemical site whose source parents are interpreted.

        Returns
        -------
        tuple[MicrostateConstraints, ...]
            One preference matching the H-bearing site's parent counts, or
            empty for absent, uninterpretable or nonmatching inventories.
            Hard chemistry requirements still filter candidates first.
            H from an applied choice is not promoted into source evidence.
        """
        catalog = site.candidates()
        if catalog is None:
            return ()
        names = {atom.name for atom in catalog.candidates[0].atoms}
        saved = next(
            (
                choice.graph
                for choice in self._choices_by_residue.get(residue_id, ())
                if names == {atom.name for atom in choice.graph.atoms}
                and choice.component_id == site.template.component_id
            ),
            None,
        )
        try:
            parents = self.hydrogen_parents(residue_id, site, original=True)
            if not any(
                any(atom.name in names for atom in choice.graph.atoms)
                for choice in self._choices_by_residue.get(residue_id, ())
            ):
                parents.update(self.hydrogen_parents(residue_id, site))
        except ValueError:
            return ()
        counts = Counter(parent for parent in parents.values() if parent in names)
        if not counts:
            return ()
        constitution = self.source.constitution
        preference = MicrostateConstraints(
            charges=tuple(
                (name, charge)
                for name in sorted(names)
                if (index := constitution.resolve_atom_index(AtomRef(residue_id, name)))
                is not None
                and (charge := self.source.topology.formal_charge(index)) is not None
                and (saved is None or saved.atom(name).charge != charge)
            ),
            hydrogens=tuple((name, counts[name]) for name in sorted(names)),
        )
        return (
            (preference,)
            if any(
                preference.violations(graph).is_empty() for graph in catalog.candidates
            )
            else ()
        )

    def site_observation(
        self, residue_id: ResidueId, site: PolymerMicrostateSite
    ) -> StructureObservation | None:
        """Return deposited evidence, or the requested site's frozen canonical input."""
        if self.source.provenance.replacement_for(residue_id) is not None:
            return None
        selection = requested_site(self.source, residue_id, site.kind)
        binding = active_site_protonations()
        if binding is not None and selection is not None:
            return binding.observation
        return self.source.provenance.ingress.observation

    def resolve(
        self,
        residue_id: ResidueId,
        site: PolymerMicrostateSite,
        *,
        override: MicrostateConstraints | None = None,
        preferences: tuple[MicrostateConstraints, ...] = (),
        retain_applied_choice: bool = True,
    ) -> MicrostateResolution:
        """Resolve a site, retaining a compatible choice at its original authority.

        Parameters
        ----------
        residue_id : ResidueId
            Current amino-acid occurrence identity.
        site : PolymerMicrostateSite
            Standard site with caller-established linkage.
        override : MicrostateConstraints or None
            New explicit request, taking precedence over a saved choice.
        preferences : tuple[MicrostateConstraints, ...]
            Ordered preparation preferences; never original observations.
        retain_applied_choice : bool
            Reuse a saved choice when no new constraint is supplied. False resets
            selection to original evidence and preferences, not neutral chemistry.

        Returns
        -------
        MicrostateResolution
            Desired chemistry, not current conformance. Saved choices with stale
            component or boundary identity are reconsidered when DEFAULT, and
            refused when OVERRIDE.

        Raises
        ------
        ResidueNotFoundError
            The residue is absent from the snapshot.
        ValueError
            An applicable explicit request is empty.
        """
        if type(retain_applied_choice) is not bool:
            raise TypeError("retaining an applied microstate choice requires a bool")
        constitution = self.source.constitution
        index = constitution.residue_index(residue_id)
        residue = constitution.residue_site_at(index)
        catalog = site.candidates()
        replacement = self.source.provenance.replacement_for(residue_id)
        selection = requested_site(self.source, residue_id, site.kind)
        if selection is not None:
            binding = active_site_protonations()
            assert binding is not None
            limitation = binding.limitation(self.source, selection, site)
            if limitation is not None:
                return limitation
            try:
                physical = self.coordination_requirements(residue_id, site)
            except ValueError as error:
                return MicrostateResolution(
                    MicrostateResolutionStatus.UNSUPPORTED,
                    details=(str(error),),
                    reason=SiteProtonationReason.PHYSICAL_CONSTRAINT,
                )
            resolution = site.resolve(
                residue,
                self.source.provenance.ingress.observation
                if replacement is not None
                else binding.observation,
                selection=selection,
                requirements=physical,
                replacement=replacement,
            )
            if resolution.graph is not None:
                for attachment in resolution.observed_hydrogens:
                    ref = attachment.hydrogen
                    original = binding.observation.constitution.atom_index(ref)
                    current = constitution.resolve_atom_index(ref)
                    if current is None:
                        anchor = constitution.resolve_atom_index(attachment.parent)
                        original_anchor = (
                            binding.observation.constitution.resolve_atom_index(
                                attachment.parent
                            )
                        )
                        if (
                            anchor is None
                            or original_anchor is None
                            or self.source.geometry.atom_geometry(anchor).position
                            != binding.observation.geometry.atom_geometry(
                                original_anchor
                            ).position
                        ):
                            return MicrostateResolution(
                                MicrostateResolutionStatus.INSUFFICIENT,
                                reason=SiteProtonationReason.CHANGED_HYDROGEN_ANCHOR,
                                details=(
                                    "cannot restore an original hydrogen on a changed anchor",
                                ),
                            )
                    elif (
                        constitution.atom_site_at(current)
                        != binding.observation.constitution.atom_site_at(original)
                        or self.source.geometry.atom_geometry(current).altloc
                        != binding.observation.geometry.atom_geometry(original).altloc
                    ):
                        return MicrostateResolution(
                            MicrostateResolutionStatus.CONFLICT,
                            reason=SiteProtonationReason.SOURCE_CONFLICT,
                            details=("original hydrogen identity has changed",),
                        )
                if len(resolution.candidates) > 1:
                    # Adding missing H need not move a compatible resonance charge.
                    realized = self.realized_heavy_graph(residue_id, site, resolution)
                    if (
                        realized in resolution.candidates
                        and realized != resolution.graph
                    ):
                        resolution = replace(
                            resolution,
                            candidates=(
                                realized,
                                *(g for g in resolution.candidates if g != realized),
                            ),
                        )
            return resolution
        names = (
            set()
            if catalog is None
            else {atom.name for atom in catalog.candidates[0].atoms}
        )
        saved = tuple(
            entry
            for entry in (
                self._choices_by_residue.get(residue_id, ())
                if retain_applied_choice
                else ()
            )
            if any(atom.name in names for atom in entry.graph.atoms)
        )
        if override is None and len(saved) > 1:
            return MicrostateResolution(
                MicrostateResolutionStatus.UNSUPPORTED,
                details=("multiple applied choices overlap the current site",),
            )
        try:
            requirements = self.site_requirements(residue_id, site)
        except ValueError as error:
            return MicrostateResolution(
                MicrostateResolutionStatus.UNSUPPORTED, details=(str(error),)
            )
        return site.resolve(
            residue,
            self.source.provenance.ingress.observation,
            override=override,
            applied_choice=saved[0] if len(saved) == 1 else None,
            replacement=replacement,
            preferences=preferences,
            requirements=requirements,
        )

    def site_requirements(
        self, residue_id: ResidueId, site: PolymerMicrostateSite
    ) -> MicrostateConstraints:
        """Bind physical requirements without original-evidence authority.

        Parameters
        ----------
        residue_id : ResidueId
            Present occurrence in the context snapshot.
        site : PolymerMicrostateSite
            Coupled site with caller-established linkage.

        Returns
        -------
        MicrostateConstraints
            Required current physical relationships, separate from preferences.

        Raises
        ------
        ValueError
            Current or original coordination cannot be admitted.
        """
        return self.coordination_requirements(residue_id, site)

    def coordination_requirements(
        self, residue_id: ResidueId, site: PolymerMicrostateSite
    ) -> MicrostateConstraints:
        """Bind the site's coordination grammar to this snapshot's incident edges.

        Parameters
        ----------
        residue_id : ResidueId
            Present site identity in this snapshot.
        site : PolymerMicrostateSite
            Active template and standard chemical decision unit.

        Returns
        -------
        MicrostateConstraints
            Additional donor-H feasibility constraints after edge admission.
            Supported O coordination adds none; it is not protonation evidence.

        Raises
        ------
        ResidueNotFoundError
            The residue is absent from this snapshot.
        ValueError
            Current typed coordination cannot be interpreted by this site grammar,
            or an original site partner relationship is missing or changed.
        """
        constitution = self.source.constitution
        bonds = tuple(
            dict.fromkeys(
                bond
                for index in constitution.atom_indices_for_residue_index(
                    constitution.residue_index(residue_id)
                )
                for bond in self._bonds_by_atom.get(index, ())
                if bond.relationship_type is BondRelationshipType.METAL_COORDINATION
            )
        )
        requirements = site.coordination_requirements(residue_id, constitution, bonds)
        observation = self.source.provenance.ingress.observation
        original_bonds = (
            ()
            if observation is None
            else tuple(
                bond
                for bond in observation.bonds_for_residue(residue_id)
                if bond.relationship_type is BondRelationshipType.METAL_COORDINATION
            )
        )
        if original_bonds:
            assert observation is not None
            catalog = site.candidates()
            names = (
                set()
                if catalog is None
                else {atom.name for atom in catalog.candidates[0].atoms}
            )
            current_pairs = {
                frozenset(
                    constitution.atom_ref_at(index) for index in bond.endpoint_pair()
                )
                for bond in bonds
            }
            for bond in original_bonds:
                refs = tuple(
                    observation.constitution.atom_ref_at(index)
                    for index in bond.endpoint_pair()
                )
                if (
                    any(
                        ref.residue_id == residue_id and ref.atom_name in names
                        for ref in refs
                    )
                    and frozenset(refs) not in current_pairs
                ):
                    raise ValueError(
                        "original coordination partner relationship "
                        "is missing or changed"
                    )
        return requirements

    def backbone_site(
        self,
        residue_id: ResidueId,
        template: ResidueTemplate,
        kind: PolymerChemicalSite,
        *,
        assume_free_chain_ends: bool = False,
    ) -> PolymerMicrostateSite:
        """Bind a backbone site to actual links or an explicit preparation assumption.

        Parameters
        ----------
        residue_id : ResidueId
            Current polymer residue identity.
        template : ResidueTemplate
            Active component template, checked for applicability by resolution.
        kind : PolymerChemicalSite
            BACKBONE_N or BACKBONE_C, not a side-chain decision.
        assume_free_chain_ends : bool
            Permit FREE at the corresponding outer chain end only when no current
            external relationship occupies that backbone atom. False leaves such
            ends UNKNOWN. This does not certify biological chain completeness.

        Returns
        -------
        PolymerMicrostateSite
            LINKED for one supported canonical C-N bond, marked FREE for the
            permitted preparation assumption, or UNKNOWN. Original observations
            and the full current site boundary still require validation.

        Raises
        ------
        ResidueNotFoundError
            The residue is absent from this snapshot.
        ValueError
            The target is not a polymer backbone site.
        TypeError
            The kind is noncanonical or the assumption option is not boolean.
        """
        if not isinstance(kind, PolymerChemicalSite):
            raise TypeError("backbone site kind must be canonical")
        if kind not in (PolymerChemicalSite.BACKBONE_N, PolymerChemicalSite.BACKBONE_C):
            raise ValueError("backbone binding requires a backbone site kind")
        if type(assume_free_chain_ends) is not bool:
            raise TypeError("chain-end assumption must be a boolean")
        if unresolved_backbone(self.source, residue_id):
            return PolymerMicrostateSite(template, kind, PeptideLinkage.UNKNOWN)
        constitution = self.source.constitution
        residue_index = constitution.residue_index(residue_id)
        if constitution.role_at(residue_index) is not ResidueRole.POLYMER:
            raise ValueError("backbone binding requires a polymer residue")
        name, partner_name = (
            ("N", "C") if kind is PolymerChemicalSite.BACKBONE_N else ("C", "N")
        )
        index = constitution.resolve_atom_index(AtomRef(residue_id, name))
        linkage = PeptideLinkage.UNKNOWN
        assumed = False
        if index is not None:
            external = tuple(
                (bond, other)
                for bond in self._bonds_by_atom.get(index, ())
                if bond.relationship_type is not BondRelationshipType.HYDROGEN_BOND
                for other in bond.endpoint_pair()
                if other != index
                and constitution.atom_ref_at(other).residue_id != residue_id
            )
            if len(external) == 1:
                bond, other = external[0]
                partner = constitution.atom_ref_at(other)
                if (
                    bond.relationship_type is BondRelationshipType.COVALENT
                    and bond.order == 1
                    and not bond.aromatic
                    and partner.atom_name == partner_name
                    and not unresolved_backbone(self.source, partner.residue_id)
                    and constitution.atom_site_at(other).element == partner_name
                    and constitution.atom_site_at(index).element == name
                    and self._is_supported_peptide_partner(index, other, kind)
                ):
                    linkage = PeptideLinkage.LINKED
            elif not external and assume_free_chain_ends:
                chain = constitution.chain(residue_id.chain_id)
                end = chain.residues[
                    0 if kind is PolymerChemicalSite.BACKBONE_N else -1
                ]
                ports = active_peptide_ports()
                port = AtomRef(residue_id, name)
                if (
                    end.residue_id == residue_id
                    and not self.source.provenance.replacement_reserves_port(port)
                    and (ports is None or not ports.reserves(self.source, port))
                ):
                    linkage = PeptideLinkage.FREE
                    assumed = True
        return PolymerMicrostateSite(
            template, kind, linkage, free_terminal_assumption=assumed
        )

    def _is_supported_peptide_partner(
        self, index: AtomIndex, other: AtomIndex, kind: PolymerChemicalSite
    ) -> bool:
        constitution = self.source.constitution
        partner = constitution.atom_ref_at(other)
        partner_residue = constitution.residue_site_at(
            constitution.residue_index(partner.residue_id)
        )
        if partner_residue.component_id in PEPTIDE_CAP_COMPONENT_IDS and not (
            partner_residue.component_id == "ACE" and partner_residue.is_hetero
        ):
            cap = self.linked_peptide_cap(partner.residue_id)
            return (
                cap is not None
                and cap.partner == constitution.atom_ref_at(index)
                and cap.link_is_realized()
            )
        return constitution.role_at(
            constitution.residue_index(partner.residue_id)
        ) is ResidueRole.POLYMER or (
            kind is PolymerChemicalSite.BACKBONE_N
            and is_resolved_acyl_amide_link(
                self.source, partner, constitution.atom_ref_at(index)
            )
        )

    def hydrogen_attachments(
        self,
        residue_id: ResidueId,
        site: PolymerMicrostateSite,
        resolution: MicrostateResolution,
        *,
        proposed_parents: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Interpret current H identities and validate this site's edit boundary.

        Parameters
        ----------
        residue_id : ResidueId
            Amino-acid occurrence in this snapshot.
        site : PolymerMicrostateSite
            Template and explicitly established chemical linkage.
        resolution : MicrostateResolution
            Desired graph resolved for this snapshot; not a claim of realization.
        proposed_parents : Mapping[str, str] or None
            Additional placement names and their graph-local parents. Used to
            reject collisions or reparenting before applying a patch.

        Returns
        -------
        dict[str, str]
            Current H names and parents, including known but detached H atoms.
            Detached atoms can be repaired but do not count as realized bonds.

        Raises
        ------
        ValueError
            The graph is unresolved, the scaffold/boundary changed, or existing
            H atoms have unsupported charges, relationships or attachments.
        """
        memo_key = (residue_id, id(site), id(resolution))
        if proposed_parents is None:
            cached = self._hydrogen_attachment_memo.get(memo_key)
            if cached is not None:
                return dict(cached[2])

        graph = resolution.graph
        if graph is None:
            raise ValueError("current chemistry requires a resolved microstate")
        coordination = self.coordination_requirements(residue_id, site)
        if not coordination.violations(graph).is_empty():
            raise ValueError(
                "current microstate violates coordination donor requirements"
            )
        reuse_attachments = proposed_parents is None
        proposed_parents = {} if proposed_parents is None else proposed_parents
        if not set(proposed_parents.values()) <= {atom.name for atom in graph.atoms}:
            raise ValueError("proposed H parent is outside the microstate")
        bonds_by_atom = self._bonds_by_atom
        constitution = self.source.constitution
        site_names = {atom.name for atom in graph.atoms}
        template_heavy_names = set(site.template.expected_polymer_heavy_atom_names())
        boundary_pairs = {
            frozenset((bond.atom_name_1, bond.atom_name_2)): bond.order
            for bond in site.template.definition.bonds
            if (bond.atom_name_1 in site_names) != (bond.atom_name_2 in site_names)
            and bond.atom_name_1 in template_heavy_names
            and bond.atom_name_2 in template_heavy_names
        }
        boundary_orders: Counter[str] = Counter()
        hydrogens: dict[str, str] = {}
        external_partners: set[AtomRef] = set()
        resolved_pairs = {
            frozenset((bond.atom_name_1, bond.atom_name_2)) for bond in graph.bonds
        }
        resolved_pairs.update(
            frozenset((parent, name)) for name, parent in proposed_parents.items()
        )
        resolved_pairs.update(
            frozenset((entry.parent.atom_name, entry.hydrogen.atom_name))
            for entry in resolution.observed_hydrogens
        )
        for atom in graph.atoms:
            index = constitution.resolve_atom_index(AtomRef(residue_id, atom.name))
            if (
                index is None
                or constitution.atom_site_at(index).element != atom.element
            ):
                raise ValueError(
                    "current microstate heavy scaffold is incomplete or changed"
                )
            for bond in bonds_by_atom.get(index, ()):
                if bond.relationship_type in (
                    BondRelationshipType.HYDROGEN_BOND,
                    BondRelationshipType.METAL_COORDINATION,
                ):
                    continue
                other = (
                    bond.atom_index_2
                    if bond.atom_index_1 == index
                    else bond.atom_index_1
                )
                other_ref = constitution.atom_ref_at(other)
                other_atom = constitution.atom_site_at(other)
                source_pair_resolved = (
                    bond.relationship_type is BondRelationshipType.UNKNOWN
                    and bond.provenance is BondProvenance.SOURCE_EXPLICIT
                    and other_ref.residue_id == residue_id
                    and frozenset((atom.name, other_atom.name)) in resolved_pairs
                )
                if (
                    bond.relationship_type is not BondRelationshipType.COVALENT
                    and not source_pair_resolved
                ):
                    raise ValueError("unsupported current microstate relationship")
                if other_atom.is_hydrogen():
                    if other_ref.residue_id != residue_id or (
                        bond.order != 1
                        and not (source_pair_resolved and bond.order is None)
                    ):
                        raise ValueError("unsupported current microstate H attachment")
                    if (
                        other_atom.name in hydrogens
                        and hydrogens[other_atom.name] != atom.name
                    ):
                        raise ValueError("current microstate H has multiple parents")
                    hydrogens[other_atom.name] = atom.name
                    continue
                if other_ref.residue_id == residue_id and other_atom.name in site_names:
                    if graph.bond_order(atom.name, other_atom.name) is None:
                        raise ValueError("current bonds change the microstate skeleton")
                    continue

                if other_ref.residue_id == residue_id:
                    expected_order = boundary_pairs.get(
                        frozenset((atom.name, other_atom.name))
                    )
                    allowed = (
                        expected_order is not None and bond.order == expected_order
                    )
                else:
                    expected_names = (
                        ("N", "C")
                        if site.kind is PolymerChemicalSite.BACKBONE_N
                        else ("C", "N")
                    )
                    allowed = (
                        site.kind is not PolymerChemicalSite.SIDECHAIN
                        and site.linkage is PeptideLinkage.LINKED
                        and (atom.name, other_atom.name) == expected_names
                        and other_atom.element == expected_names[1]
                        and bond.order == 1
                        and self._is_supported_peptide_partner(index, other, site.kind)
                    )
                    external_partners.add(other_ref)
                if not allowed or bond.order is None or len(external_partners) > 1:
                    raise ValueError("current bonds disagree with microstate boundary")
                boundary_orders[atom.name] += bond.order

            if boundary_orders[atom.name] != atom.boundary_order:
                raise ValueError("current microstate boundary is incomplete or changed")

        for name in hydrogens:
            index = constitution.resolve_atom_index(AtomRef(residue_id, name))
            assert index is not None
            covalent = [
                bond
                for bond in bonds_by_atom.get(index, ())
                if bond.relationship_type is not BondRelationshipType.HYDROGEN_BOND
            ]
            if len(covalent) != 1 or self.source.topology.formal_charge(index) not in (
                None,
                0,
            ):
                raise ValueError("unsupported current microstate hydrogen chemistry")
        expected_parents = {
            entry.hydrogen.atom_name: entry.parent.atom_name
            for entry in resolution.observed_hydrogens
        }
        residue = constitution.residue_site_at(constitution.residue_index(residue_id))
        for name, parent in site.named_hydrogen_parents(residue).items():
            if parent in site_names:
                expected_parents.setdefault(name, parent)
        expected_parents.update(proposed_parents)
        for name, parent in expected_parents.items():
            index = constitution.resolve_atom_index(AtomRef(residue_id, name))
            if index is None:
                continue
            if self.source.topology.formal_charge(index) not in (None, 0):
                raise ValueError("unsupported current microstate hydrogen chemistry")
            for bond in bonds_by_atom.get(index, ()):
                if bond.relationship_type is BondRelationshipType.HYDROGEN_BOND:
                    continue
                other = (
                    bond.atom_index_2
                    if bond.atom_index_1 == index
                    else bond.atom_index_1
                )
                if (
                    (
                        bond.relationship_type is not BondRelationshipType.COVALENT
                        and not (
                            bond.relationship_type is BondRelationshipType.UNKNOWN
                            and bond.provenance is BondProvenance.SOURCE_EXPLICIT
                        )
                    )
                    or bond.order not in (None, 1)
                    or constitution.atom_ref_at(other) != AtomRef(residue_id, parent)
                ):
                    raise ValueError("current H attachment disagrees with the site")
            if not constitution.atom_site_at(index).is_hydrogen():
                raise ValueError("microstate H identity collides with a heavy atom")
            hydrogens[name] = parent
        if reuse_attachments:
            # Retain the identity keys' objects to prevent id reuse in this context.
            self._hydrogen_attachment_memo[memo_key] = (
                site,
                resolution,
                dict(hydrogens),
            )
        return hydrogens

    def inventory_hydrogen_parents(
        self, residue_id: ResidueId, site: PolymerMicrostateSite
    ) -> dict[str, str]:
        """Identify current H/D/T parents for counting; leave uncertain atoms unassigned."""
        constitution = self.source.constitution
        residue = constitution.residue_site_at(constitution.residue_index(residue_id))
        named = site.named_hydrogen_parents(residue)
        result = {}
        for atom in residue.atom_sites:
            if atom.is_hydrogen():
                index = constitution.atom_index(AtomRef(residue_id, atom.name))
                try:
                    result[atom.name] = _hydrogen_parent(
                        constitution,
                        index,
                        self._bonds_by_atom.get(index, ()),
                        named.get(atom.name),
                        self.source.topology.formal_charge(index),
                    )
                except ValueError:
                    continue
        return result

    def hydrogen_parents(
        self,
        residue_id: ResidueId,
        site: PolymerMicrostateSite,
        *,
        original: bool = False,
    ) -> dict[str, str]:
        """Interpret H attachment from explicit bonds, then unambiguous names.

        Parameters
        ----------
        residue_id : ResidueId
            Residue whose fixed-template H identities are being selected.
        site : PolymerMicrostateSite
            Owner of the component's H naming grammar.
        original : bool
            Read immutable observations instead of the current graph.

        Returns
        -------
        dict[str, str]
            Local H name to heavy parent name; no connectivity is manufactured.

        Raises
        ------
        ValueError
            A hydrogen has unresolved, nonlocal, charged or contradictory chemistry.
        """
        observation = self.source.provenance.local_chemistry_observation(residue_id)
        if original and observation is None:
            return {}
        constitution = (
            observation.constitution
            if original and observation is not None
            else self.source.constitution
        )
        residue = constitution.residue_or_ligand(residue_id)
        if residue is None:
            return {}
        by_atom = self._bonds_by_atom
        if original and observation is not None:
            indexed: dict[AtomIndex, list[TopologyBond]] = defaultdict(list)
            for bond in observation.bonds_for_residue(residue_id):
                for index in bond.endpoint_pair():
                    indexed[index].append(bond)
            by_atom = {index: tuple(bonds) for index, bonds in indexed.items()}

        named = site.named_hydrogen_parents(residue)
        original_parents = (
            {} if original else self.hydrogen_parents(residue_id, site, original=True)
        )
        named.update(original_parents)
        result = {}
        for atom in residue.atom_sites:
            if not atom.is_hydrogen():
                continue
            ref = AtomRef(residue_id, atom.name)
            index = constitution.atom_index(ref)
            charge = (
                observation.formal_charge(ref)
                if original and observation is not None
                else self.source.topology.formal_charge(index)
            )
            parent = _hydrogen_parent(
                constitution,
                index,
                by_atom.get(index, ()),
                named.get(atom.name),
                charge,
            )
            if atom.name in original_parents and parent != original_parents[atom.name]:
                raise ValueError("current H attachment contradicts its source parent")
            result[atom.name] = parent
        return result

    def hydrogen_topology_updates(
        self, residue_id: ResidueId, site: PolymerMicrostateSite
    ) -> tuple[TopologyBond, ...]:
        """Propose missing single bonds for supported present amino-acid H.

        Parameters
        ----------
        residue_id : ResidueId
            Amino-acid occurrence in this snapshot.
        site : PolymerMicrostateSite
            Component naming grammar, not a new protonation selection.

        Returns
        -------
        tuple[TopologyBond, ...]
            Missing bonds or resolutions of incomplete source bonds. Existing
            source metadata and endpoint provenance survive resolution.
            This observation does not change the structure.

        Raises
        ------
        ValueError
            A parent is absent or unsupported, or H chemistry contradicts source
            evidence or a known relationship.
        """
        constitution = self.source.constitution
        updates = []
        for name, parent in self.hydrogen_parents(residue_id, site).items():
            hydrogen_index = constitution.atom_index(AtomRef(residue_id, name))
            parent_index = constitution.resolve_atom_index(AtomRef(residue_id, parent))
            if parent_index is None or constitution.atom_site_at(
                parent_index
            ).element not in {"C", "N", "O", "S", "SE"}:
                raise ValueError(f"unsupported H parent: {parent}")
            existing = next(
                (
                    bond
                    for bond in self._bonds_by_atom.get(hydrogen_index, ())
                    if parent_index in bond.endpoint_pair()
                ),
                None,
            )
            if existing is None:
                updates.append(TopologyBond(parent_index, hydrogen_index))
            elif existing.relationship_type not in {
                BondRelationshipType.COVALENT,
                BondRelationshipType.UNKNOWN,
            }:
                raise ValueError("H parent contradicts a known relationship")
            elif (
                existing.relationship_type is not BondRelationshipType.COVALENT
                or existing.order != 1
            ):
                updates.append(
                    replace(
                        existing,
                        relationship_type=BondRelationshipType.COVALENT,
                        order=1,
                    )
                )
        return tuple(updates)

    def realized_heavy_graph(
        self,
        residue_id: ResidueId,
        site: PolymerMicrostateSite,
        resolution: MicrostateResolution,
    ) -> MicrostateGraph | None:
        """Match current heavy chemistry to an independently selected state.

        Parameters
        ----------
        residue_id : ResidueId
            Current amino-acid occurrence identity.
        site : PolymerMicrostateSite
            Supported site with established linkage.
        resolution : MicrostateResolution
            Selection from original evidence or an applied choice, not geometry.

        Returns
        -------
        MicrostateGraph or None
            A protonation-equivalent graph matching current charges and bonds.
            Missing H is allowed; incompatible present H, unsupported boundaries
            or a changed heavy graph refuse the projection. No coordinates are read.
        """
        selected = resolution.graph
        catalog = site.candidates()
        if selected is None or catalog is None:
            return None
        try:
            hydrogens = Counter(
                self.hydrogen_attachments(residue_id, site, resolution).values()
            )
        except ValueError:
            return None
        constitution = self.source.constitution
        topology = self.source.topology
        indices = {
            atom.name: constitution.atom_index(AtomRef(residue_id, atom.name))
            for atom in selected.atoms
        }
        bonds_by_pair = {
            frozenset(bond.endpoint_pair()): bond
            for index in indices.values()
            for bond in self._bonds_by_atom.get(index, ())
        }
        for graph in catalog.candidates:
            if graph.protonation_key() != selected.protonation_key():
                continue
            if any(hydrogens[a.name] > a.hydrogens for a in graph.atoms):
                continue
            if any(
                (topology.formal_charge(indices[a.name]) or 0) != a.charge
                for a in graph.atoms
            ):
                continue
            if all(
                (
                    bond := bonds_by_pair.get(
                        frozenset(
                            (indices[target.atom_name_1], indices[target.atom_name_2])
                        )
                    )
                )
                is not None
                and bond.relationship_type is BondRelationshipType.COVALENT
                and bond.order == target.order
                and not bond.aromatic
                for target in graph.bonds
            ):
                return graph
        return None

    def is_realized(
        self,
        residue_id: ResidueId,
        site: PolymerMicrostateSite,
        resolution: MicrostateResolution,
    ) -> bool:
        """Check exact current H counts, charges and site bonds.

        Parameters
        ----------
        residue_id : ResidueId
            Current amino-acid occurrence identity.
        site : PolymerMicrostateSite
            Standard site and established chemical linkage.
        resolution : MicrostateResolution
            Desired chemistry resolved for this snapshot.

        Returns
        -------
        bool
            False for unresolved chemistry or missing/mismatched site chemistry.
            Heavy coordinates are not assessed by this graph-only predicate.

        Raises
        ------
        ValueError
            Current boundary or H chemistry is outside the supported repair
            contract. This is not merely an incomplete but repairable graph.
        """
        graph = resolution.graph
        if graph is None:
            return False
        hydrogens = self.hydrogen_attachments(residue_id, site, resolution)
        constitution = self.source.constitution
        topology = self.source.topology
        counts = Counter(hydrogens.values())
        if any(counts[atom.name] != atom.hydrogens for atom in graph.atoms):
            return False
        for atom in graph.atoms:
            index = constitution.resolve_atom_index(AtomRef(residue_id, atom.name))
            assert index is not None
            if (topology.formal_charge(index) or 0) != atom.charge:
                return False
        pairs = [
            (bond.atom_name_1, bond.atom_name_2, bond.order) for bond in graph.bonds
        ]
        pairs.extend((parent, name, 1) for name, parent in hydrogens.items())
        for first, second, order in pairs:
            first_index = constitution.resolve_atom_index(AtomRef(residue_id, first))
            second_index = constitution.resolve_atom_index(AtomRef(residue_id, second))
            assert first_index is not None and second_index is not None
            bond = next(
                (
                    candidate
                    for candidate in self._bonds_by_atom.get(first_index, ())
                    if second_index in candidate.endpoint_pair()
                ),
                None,
            )
            if (
                bond is None
                or bond.relationship_type is not BondRelationshipType.COVALENT
                or bond.order != order
                or bond.aromatic
            ):
                return False
        return True

    def hydrogen_atom_sites(
        self,
        residue_id: ResidueId,
        site: PolymerMicrostateSite,
        resolution: MicrostateResolution,
    ) -> tuple[tuple[AtomSite, str], ...]:
        """Select final H identities and parents for a resolved site.

        Parameters
        ----------
        residue_id : ResidueId
            Current amino-acid occurrence identity.
        site : PolymerMicrostateSite
            Standard chemical site with established linkage.
        resolution : MicrostateResolution
            Desired coupled graph and original H attachment evidence.

        Returns
        -------
        tuple[tuple[AtomSite, str], ...]
            Final atoms and their parent names, preserving original H/D/T first,
            then current H identities, then choosing unoccupied standard names.
            No coordinates or source-removal authority are inferred here.

        Raises
        ------
        ValueError
            Chemistry is unresolved, current attachments are unsupported, or
            standard names cannot represent the selected graph without collision.
        """
        current = self.hydrogen_attachments(residue_id, site, resolution)
        graph = resolution.graph
        assert graph is not None
        constitution = self.source.constitution
        residue = constitution.residue_site_at(constitution.residue_index(residue_id))
        observation = self.site_observation(residue_id, site)
        original: dict[str, tuple[AtomSite, str]] = {}
        for attachment in resolution.observed_hydrogens:
            assert observation is not None
            index = observation.constitution.resolve_atom_index(attachment.hydrogen)
            assert index is not None
            original[attachment.hydrogen.atom_name] = (
                observation.constitution.atom_site_at(index),
                attachment.parent.atom_name,
            )

        reserved = dict(current)
        reserved.update((name, parent) for name, (_atom, parent) in original.items())
        final: list[tuple[AtomSite, str]] = []
        for parent in graph.atoms:
            candidates = [
                atom
                for name, (atom, owner) in sorted(original.items())
                if owner == parent.name
            ]
            candidates.extend(
                residue.atom_site(name)
                for name, owner in sorted(current.items())
                if owner == parent.name and name not in original
            )
            selected = candidates[: parent.hydrogens]
            for name in site.hydrogen_name_candidates(parent.name):
                if len(selected) == parent.hydrogens:
                    break
                if name in reserved or residue.has_atom_site(name):
                    continue
                selected.append(AtomSite(name, "H"))
                reserved[name] = parent.name
            if len(selected) != parent.hydrogens:
                raise ValueError(
                    "microstate H identities collide with occupied atom names"
                )
            final.extend((atom, parent.name) for atom in selected)
        return tuple(final)

    def covalent_neighbors(
        self, atom_ref: AtomRef, *, order: int | None = None
    ) -> tuple[AtomRef, ...]:
        """Read current covalent neighbors through the snapshot adjacency index.

        Parameters
        ----------
        atom_ref : AtomRef
            Atom identity in this snapshot.
        order : int or None
            Restrict to an effective integral bond order; None admits any order.

        Returns
        -------
        tuple[AtomRef, ...]
            Stable, sorted neighbor identities. Absent atoms have no neighbors;
            untyped and non-covalent relationships are not guessed as covalent.
        """
        constitution = self.source.constitution
        index = constitution.resolve_atom_index(atom_ref)
        return (
            tuple(
                sorted(
                    constitution.atom_ref_at(other)
                    for bond in self._bonds_by_atom.get(index, ())
                    if bond.relationship_type is BondRelationshipType.COVALENT
                    and (order is None or bond.order == order)
                    for other in bond.endpoint_pair()
                    if other != index
                )
            )
            if index is not None
            else ()
        )


@dataclass(frozen=True, slots=True, eq=False)
class PolymerMicrostateContext(AminoAcidMicrostateContext):
    """Restrict amino-acid decisions to canonical polymer membership.

    Parameters
    ----------
    source : ProteinStructure
        Immutable snapshot containing the queried polymer residues.
    """

    def has_coupled_cysteine_sulfur(self, residue_id: ResidueId) -> bool:
        """Check sulfur evidence before assigning the fixed template's HG.

        Parameters
        ----------
        residue_id : ResidueId
            Cysteine occurrence being prepared.

        Returns
        -------
        bool
            A present, non-crosslinked SG has a coordination constraint, an
            anionic input declaration, or a requested or committed protonation.
        """
        sulfur = AtomRef(residue_id, "SG")
        index = self.source.constitution.resolve_atom_index(sulfur)
        if index is None:
            return False
        external = self.external_heavy_bonds(sulfur)
        if any(
            bond.relationship_type
            not in (
                BondRelationshipType.HYDROGEN_BOND,
                BondRelationshipType.METAL_COORDINATION,
            )
            for bond in external
        ):
            return False
        if any(
            bond.relationship_type is BondRelationshipType.METAL_COORDINATION
            for bond in external
        ):
            return True
        if requested_site(
            self.source, residue_id, PolymerChemicalSite.SIDECHAIN
        ) is not None or any(
            choice.basis is MicrostateSelectionBasis.COMMITTED_REQUEST
            and choice.component_id == "CYS"
            and any(atom.name == "SG" for atom in choice.graph.atoms)
            for choice in self._choices_by_residue.get(residue_id, ())
        ):
            return True
        observation = self.source.provenance.ingress.observation
        return input_declares_thiolate(self.source, residue_id) or (
            observation is not None
            and any(
                bond.relationship_type is BondRelationshipType.METAL_COORDINATION
                for bond in observation.bonds_for_atom(sulfur)
            )
        )

    def site_requirements(
        self, residue_id: ResidueId, site: PolymerMicrostateSite
    ) -> MicrostateConstraints:
        """Keep supplied sulfur chemistry when original observations are unavailable.

        Parameters
        ----------
        residue_id : ResidueId
            Present polymer occurrence.
        site : PolymerMicrostateSite
            Bound site and its linkage.

        Returns
        -------
        MicrostateConstraints
            Physical donor requirements, or the supplied uncrosslinked thiolate
            charge and lower bound on attached H/D/T.

        Raises
        ------
        ValueError
            An incident relationship or H attachment cannot be interpreted.
        """
        physical = self.coordination_requirements(residue_id, site)
        if (
            self.source.provenance.ingress.observation is not None
            or site.kind is not PolymerChemicalSite.SIDECHAIN
            or site.template.component_id != "CYS"
        ):
            return physical
        sulfur = AtomRef(residue_id, "SG")
        if not input_declares_thiolate(self.source, residue_id) or any(
            bond.relationship_type is not BondRelationshipType.HYDROGEN_BOND
            for bond in self.external_heavy_bonds(sulfur)
        ):
            return physical
        count = sum(
            parent == "SG"
            for parent in self.hydrogen_parents(residue_id, site).values()
        )
        return MicrostateConstraints(
            charges=(("SG", -1),), minimum_hydrogens=(("SG", count),)
        )

    def resolve(
        self,
        residue_id: ResidueId,
        site: PolymerMicrostateSite,
        *,
        override: MicrostateConstraints | None = None,
        preferences: tuple[MicrostateConstraints, ...] = (),
        retain_applied_choice: bool = True,
    ) -> MicrostateResolution:
        """Resolve a polymer site without admitting retained slots.

        Parameters
        ----------
        residue_id : ResidueId
            Polymer occurrence in the context snapshot.
        site : PolymerMicrostateSite
            Coupled site with caller-established linkage.
        override : MicrostateConstraints or None
            Explicit replacement authority.
        preferences : tuple[MicrostateConstraints, ...]
            Ordered source-compatible preparation preferences.
        retain_applied_choice : bool
            Retain compatible prior selections at their original authority.

        Returns
        -------
        MicrostateResolution
            Desired chemistry, or unsupported for retained occurrences.

        Raises
        ------
        ResidueNotFoundError
            The occurrence is absent from the snapshot.
        ValueError
            An applicable explicit request is empty.
        """
        constitution = self.source.constitution
        index = constitution.residue_index(residue_id)
        if constitution.role_at(index) is not ResidueRole.POLYMER:
            return MicrostateResolution(
                MicrostateResolutionStatus.UNSUPPORTED,
                details=("polymer microstates require a polymer residue",),
            )
        return AminoAcidMicrostateContext.resolve(
            self,
            residue_id,
            site,
            override=override,
            preferences=preferences,
            retain_applied_choice=retain_applied_choice,
        )

    def hydrogen_topology_updates(
        self, residue_id: ResidueId, site: PolymerMicrostateSite
    ) -> tuple[TopologyBond, ...]:
        """Propose supported H bonds only for canonical polymer occurrences.

        Parameters
        ----------
        residue_id : ResidueId
            Polymer occurrence in this snapshot.
        site : PolymerMicrostateSite
            Owner of the component's H naming grammar.

        Returns
        -------
        tuple[TopologyBond, ...]
            Missing bonds or resolutions retaining source metadata.

        Raises
        ------
        ValueError
            Membership, H parents or current chemistry cannot be admitted.
        """
        constitution = self.source.constitution
        index = constitution.residue_index(residue_id)
        if constitution.role_at(index) is not ResidueRole.POLYMER:
            raise ValueError("polymer H topology requires a polymer residue")
        return AminoAcidMicrostateContext.hydrogen_topology_updates(
            self, residue_id, site
        )
