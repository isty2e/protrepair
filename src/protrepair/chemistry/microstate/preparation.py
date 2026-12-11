"""Shared amino-acid preparation targets, separate from observed chemistry."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from protrepair.chemistry.component.defaults import build_default_component_library
from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.chemistry.component.semantics import HydrogenSemantics
from protrepair.chemistry.component.template import ResidueTemplate
from protrepair.chemistry.microstate.bound_protonation import (
    BoundSiteProtonations,
    active_site_protonations,
    requested_site,
)
from protrepair.chemistry.microstate.catalog import (
    PeptideLinkage,
    PolymerChemicalSite,
    standard_microstate_candidates,
)
from protrepair.chemistry.microstate.context import (
    AminoAcidMicrostateContext,
    PolymerMicrostateContext,
)
from protrepair.chemistry.microstate.graph import MicrostateGraph
from protrepair.chemistry.microstate.histidine_environment import HistidineEnvironment
from protrepair.chemistry.microstate.polymer import PolymerMicrostateSite
from protrepair.chemistry.microstate.resolution import (
    MicrostateConstraints,
    MicrostateResolution,
    MicrostateResolutionStatus,
)
from protrepair.chemistry.microstate.retained import RetainedAminoAcidContext
from protrepair.chemistry.microstate.selection import SiteProtonation
from protrepair.chemistry.peptide_caps import LinkedPeptideCap
from protrepair.chemistry.retained_non_polymer.covalent_context import (
    RetainedCovalentContext,
)
from protrepair.chemistry.retained_non_polymer.evidence import SelectedRetainedChemistry
from protrepair.chemistry.retained_non_polymer.glycosidic import (
    GlycosidicTemplateBinding,
)
from protrepair.chemistry.retained_non_polymer.glycosidic_links import (
    AlcoholSubstitution,
    GlycosidicLinks,
)
from protrepair.chemistry.retained_non_polymer.michael_adduct import (
    CysteineMichaelAdductBinding,
)
from protrepair.chemistry.retained_non_polymer.template_binding import (
    RetainedTemplateBinding,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.bound_peptide_ports import (
    BoundPeptidePorts,
    active_peptide_ports,
)
from protrepair.structure.constitution import AtomSite, ResidueSite
from protrepair.structure.disulfide import (
    disulfide_atom_ref_pair,
    disulfide_bonded_cysteine_residue_ids,
)
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.peptide import PEPTIDE_CAP_COMPONENT_IDS
from protrepair.structure.topology import (
    BondRelationshipType,
    StructureTopology,
    TopologyBond,
)


@dataclass(frozen=True, slots=True)
class AminoAcidSitePreparation:
    """Bind desired chemistry and realization queries to the same snapshot.

    Parameters
    ----------
    context : AminoAcidMicrostateContext
        Current structure and immutable original observations.
    residue_id : ResidueId
        Admitted amino-acid occurrence identity.
    site : PolymerMicrostateSite
        Chemical site and established linkage context.
    preferences : tuple[MicrostateConstraints, ...]
        Ordered defaults after the compatible existing-H preference.
    override : MicrostateConstraints or None
        Explicit replacement constraints, if requested.
    retain_applied_choice : bool
        False resets an earlier choice to source-compatible preparation preferences.

    Notes
    -----
    This is a target, not proof that the structure already realizes it. Placement
    and mutation remain transformer responsibilities.
    """

    context: AminoAcidMicrostateContext = field(repr=False)
    residue_id: ResidueId
    site: PolymerMicrostateSite
    preferences: tuple[MicrostateConstraints, ...]
    override: MicrostateConstraints | None = None
    retain_applied_choice: bool = True
    selection_preferences: tuple[MicrostateConstraints, ...] = field(init=False)
    resolution: MicrostateResolution = field(init=False)
    selection: SiteProtonation | None = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "selection",
            requested_site(self.context.source, self.residue_id, self.site.kind),
        )
        preferences = (
            ()
            if self.is_requested()
            else (
                *self.context.existing_hydrogen_preferences(self.residue_id, self.site),
                *self.preferences,
            )
        )
        object.__setattr__(self, "selection_preferences", preferences)
        object.__setattr__(
            self,
            "resolution",
            self.context.resolve(
                self.residue_id,
                self.site,
                override=self.override,
                preferences=preferences,
                retain_applied_choice=self.retain_applied_choice,
            ),
        )

    def is_requested(self) -> bool:
        """Whether this snapshot's site is reserved by a source-compatible request."""
        return self.selection is not None

    def hydrogen_atom_sites(self) -> tuple[tuple[AtomSite, str], ...]:
        """Return selected H identities and parents, or reject an unresolved target.

        Returns
        -------
        tuple[tuple[AtomSite, str], ...]
            Complete desired H inventory, preserving original isotope identities.

        Raises
        ------
        ValueError
            Selection, current boundaries or atom naming cannot be realized.
        """
        return self.context.hydrogen_atom_sites(
            self.residue_id, self.site, self.resolution
        )

    def is_realized(self) -> bool:
        """Test the current graph, without treating selection as conformance.

        Returns
        -------
        bool
            Whether H, charges, orders and current boundaries match the target.
            Unresolved or unsupported current chemistry returns False.
        """
        try:
            if self.is_requested():
                return self.realized_requested_graph() is not None
            return self.context.is_realized(self.residue_id, self.site, self.resolution)
        except ValueError:
            return False

    def realized_requested_graph(self) -> MicrostateGraph | None:
        """Find the complete current drawing within the unique source-compatible class."""
        if self.resolution.graph is None:
            return None
        constitution = self.context.source.constitution
        if any(
            constitution.resolve_atom_index(item.hydrogen) is None
            for item in self.resolution.observed_hydrogens
        ):
            return None
        for graph in self.resolution.candidates:
            candidate = replace(self.resolution, candidates=(graph,))
            try:
                if self.context.is_realized(self.residue_id, self.site, candidate):
                    return graph
            except ValueError:
                continue
        return None

    def controlled_parent_names(self) -> frozenset[str]:
        """Identify this site's atoms even when source evidence prevents selection.

        Returns
        -------
        frozenset[str]
            Parent names whose H cannot be independently chosen by a template.
        """
        if self.site.kind is PolymerChemicalSite.BACKBONE_N:
            return frozenset({"N"})
        if self.site.kind is PolymerChemicalSite.BACKBONE_C:
            return frozenset({"C", "O", "OXT"})
        catalog = standard_microstate_candidates(
            self.site.template.component_id, self.site.kind, self.site.linkage
        )
        return (
            frozenset()
            if catalog is None
            else frozenset(atom.name for atom in catalog.candidates[0].atoms)
        )

    def requires_terminal_oxygen(self) -> bool:
        """Identify the heavy-atom prerequisite for an assumed free C terminus.

        Returns
        -------
        bool
            True only for a free C site without OXT. The heavy-atom transformer
            must still validate its own placement prerequisites.
        """
        residue = self.context.source.constitution.residue_or_ligand(self.residue_id)
        assert residue is not None
        possible = (
            self.site.kind is PolymerChemicalSite.BACKBONE_C
            and self.site.linkage is PeptideLinkage.FREE
            and not residue.has_atom_site("OXT")
            and self.resolution.status is not MicrostateResolutionStatus.UNSUPPORTED
        )
        if not possible:
            return False
        binding = active_site_protonations()
        return (
            binding is None
            or self.selection is None
            or binding.free_end_failure(self.context.source, self.selection) is None
        )


@dataclass(frozen=True, slots=True, init=False)
class FixedPolymerHydrogenContext:
    """Select fixed H while retaining uncertainty at unresolved linked parents.

    Parameters
    ----------
    context : PolymerMicrostateContext
        Current snapshot and source observations.
    residue_id : ResidueId
        Present polymer residue with a component template.
    template : ResidueTemplate
        Isolated fixed-H chemistry.
    component_library : ComponentLibrary
        Partner definitions for contextual ASN chemistry.
    controlled_parent_names : frozenset[str]
        Parents whose inventory belongs to coupled microstate targets.
    cysteine_adduct : CysteineMichaelAdductBinding or None
        Realized product selected for this polymer site, when available.

    Notes
    -----
    Unexplained external covalent-like relationships leave only the affected
    parents unresolved. Supported products and coupled sites keep their owners.
    This value does not place atoms or certify completed H coverage.
    """

    isolated_template: ResidueTemplate
    glycosidic: GlycosidicTemplateBinding | None
    failure_reason: str
    _unresolved_parent_names: frozenset[str]
    _alcohol_substitutions: tuple[AlcoholSubstitution, ...]

    def __init__(
        self,
        context: AminoAcidMicrostateContext,
        residue_id: ResidueId,
        template: ResidueTemplate,
        component_library: ComponentLibrary,
        *,
        controlled_parent_names: frozenset[str],
        cysteine_adduct: CysteineMichaelAdductBinding | None = None,
        glycosidic_links: GlycosidicLinks | None = None,
    ) -> None:
        if cysteine_adduct is not None:
            template = cysteine_adduct.cysteine_template
        object.__setattr__(self, "isolated_template", template)
        object.__setattr__(self, "glycosidic", None)
        object.__setattr__(self, "failure_reason", "")
        object.__setattr__(self, "_unresolved_parent_names", frozenset())
        object.__setattr__(self, "_alcohol_substitutions", ())
        residue = context.source.constitution.residue_or_ligand(residue_id)
        if residue is None:
            raise ValueError("fixed H preparation requires a present residue")
        covalent_or_untyped = (
            BondRelationshipType.COVALENT,
            BondRelationshipType.DISULFIDE,
            BondRelationshipType.UNKNOWN,
        )
        cysteine_sg_explained = cysteine_adduct is not None
        if residue.component_id == "CYS" and residue.has_atom_site("SG"):
            external = context.external_heavy_bonds(AtomRef(residue_id, "SG"))
            cysteine_sg_explained = cysteine_sg_explained or any(
                disulfide_atom_ref_pair(context.source.constitution, bond) is not None
                for bond in external
            )
            if not cysteine_sg_explained and any(
                bond.relationship_type
                not in (
                    BondRelationshipType.HYDROGEN_BOND,
                    BondRelationshipType.METAL_COORDINATION,
                )
                for bond in external
            ):
                object.__setattr__(
                    self,
                    "failure_reason",
                    "contextual cysteine product is unsupported or not yet realized",
                )
                object.__setattr__(self, "_unresolved_parent_names", frozenset(("SG",)))
        if (
            residue.component_id == "ASN"
            and residue.has_atom_site("ND2")
            and any(
                bond.relationship_type in covalent_or_untyped
                for bond in context.external_heavy_bonds(AtomRef(residue_id, "ND2"))
            )
        ):
            try:
                binding = GlycosidicTemplateBinding(
                    context.source, residue, template, component_library
                )
            except ValueError as error:
                object.__setattr__(self, "failure_reason", str(error))
                object.__setattr__(
                    self, "_unresolved_parent_names", frozenset(("ND2",))
                )
            else:
                object.__setattr__(self, "glycosidic", binding)

        active = self.template
        parents = set(
            active.template_hydrogen_anchor_by_name(
                active.expected_polymer_hydrogen_atom_names()
            ).values()
        ).difference(controlled_parent_names, self.unresolved_parent_names)
        if cysteine_sg_explained:
            parents.discard("SG")
        if self.glycosidic is not None and self.glycosidic.amide_partner is not None:
            parents.discard("ND2")
        unresolved = set(self.unresolved_parent_names)
        alcohol_substitutions: list[AlcoholSubstitution] = []
        reasons = [self.failure_reason] if self.failure_reason else []
        active_links = glycosidic_links
        for parent in sorted(parents):
            if not residue.has_atom_site(parent):
                continue
            ref = AtomRef(residue_id, parent)
            external = tuple(
                bond
                for bond in context.external_heavy_bonds(ref)
                if bond.relationship_type in covalent_or_untyped
            )
            if not external:
                continue
            partners = tuple(
                context.source.constitution.atom_ref_at(index)
                for bond in external
                for index in bond.endpoint_pair()
                if context.source.constitution.atom_ref_at(index) != ref
            )
            if active_links is None:
                active_links = GlycosidicLinks(context.source, component_library)
            substitution: AlcoholSubstitution | None = None
            alcohol_error: str | None = None
            if partners:
                try:
                    candidate = active_links.for_alcohol(ref, partners[0])
                    if len(external) == 1 and len(partners) == 1:
                        substitution = candidate
                except ValueError as error:
                    alcohol_error = str(error)
            if substitution is not None:
                alcohol_substitutions.append(substitution)
                continue
            unresolved.add(parent)
            if alcohol_error is not None:
                reasons.append(alcohol_error)
            else:
                partner_tokens = sorted(partner.display_token() for partner in partners)
                reasons.append(
                    f"isolated fixed H inventory at {ref.display_token()} cannot "
                    f"interpret external covalent-like relationship with {', '.join(partner_tokens)}"
                )
        object.__setattr__(self, "_unresolved_parent_names", frozenset(unresolved))
        object.__setattr__(self, "_alcohol_substitutions", tuple(alcohol_substitutions))
        object.__setattr__(self, "failure_reason", "; ".join(reasons))

    @property
    def template(self) -> ResidueTemplate:
        """Return the product or isolated grammar for unaffected parents.

        Returns
        -------
        ResidueTemplate
            Placement grammar; unresolved parents must still be excluded.
        """
        return (
            self.isolated_template
            if self.glycosidic is None
            else self.glycosidic.template
        )

    @property
    def unresolved_parent_names(self) -> frozenset[str]:
        """Identify fixed parents whose contextual H inventory is unknown.

        Returns
        -------
        frozenset[str]
            Present parents whose linked H inventory is not selected.
        """
        return self._unresolved_parent_names

    @property
    def substituted_zero_h_parents(self) -> frozenset[str]:
        """Identify fixed parents whose contextual H inventory is known zero.

        Returns
        -------
        frozenset[str]
            Admitted substituted alcohol parents requiring zero hydroxyl H.
        """
        return frozenset(
            substitution.acceptor.atom_name
            for substitution in self._alcohol_substitutions
        )

    @property
    def removable_alcohol_hydrogen_names(self) -> tuple[str, ...]:
        """Identify non-source hydroxyl H removable on admitted alcohol parents.

        Returns
        -------
        tuple[str, ...]
            Generated H names on admitted alcohol acceptors that may be pruned.
        """
        return tuple(
            dict.fromkeys(
                name
                for substitution in self._alcohol_substitutions
                for name in substitution.removable_hydrogens
            )
        )

    @property
    def alcohol_substitutions(self) -> tuple[AlcoholSubstitution, ...]:
        """Return admitted alcohol substitutions attached to this residue.

        Returns
        -------
        tuple[AlcoholSubstitution, ...]
            Validated acceptor-side alcohol substitution projections.
        """
        return self._alcohol_substitutions

    def hydrogen_atom_names(self) -> tuple[str, ...]:
        """Return only H identities with a resolved parent inventory.

        Returns
        -------
        tuple[str, ...]
            Selected template names outside unresolved or zero-H fixed parents.
        """
        template = self.template
        names = template.expected_polymer_hydrogen_atom_names()
        anchors = template.template_hydrogen_anchor_by_name(names)
        excluded = self.unresolved_parent_names | self.substituted_zero_h_parents
        return tuple(name for name in names if anchors.get(name) not in excluded)


@dataclass(frozen=True, slots=True, init=False)
class AminoAcidPreparation:
    """Resolve one snapshot's amino-acid targets for placement and observation.

    Parameters
    ----------
    context : PolymerMicrostateContext
        Snapshot whose original and current chemistry are interpreted once.
    component_library : ComponentLibrary
        Active definitions. Custom definitions remain explicitly unsupported by
        the standard-site resolver, not silently replaced by stock chemistry.
    requests : Mapping or None
        Keys are (ResidueId, PolymerChemicalSite), values are constraints or None.
        An absent key preserves a saved choice. A present None resets that site
        to source-compatible preferences; constraints request an explicit override.
    excluded_retained_residue_ids : frozenset[ResidueId]
        Retained occurrences owned by explicit chemistry rather than this policy.
    retained_selections : Mapping or None
        Per-occurrence chemistry overrides, including refused assignments.

    Notes
    -----
    Charge defaults are resolved together before local neutral-HIS preferences.
    Ambiguous neighboring rings supply no polar support, so residue iteration
    order cannot act as an implicit H-bond network optimizer. Unselected HIS
    preferences depend on coordinates and cannot be reused after coordinate edits.

    Raises
    ------
    ValueError
        A request targets a site absent from this polymer preparation.
    """

    _targets: Mapping[ResidueId, tuple[AminoAcidSitePreparation, ...]]
    context: PolymerMicrostateContext
    component_library: ComponentLibrary
    _disulfides: frozenset[ResidueId]
    _coordinate_dependent: bool
    _site_binding: BoundSiteProtonations | None
    _peptide_ports: BoundPeptidePorts | None
    _cysteine_adducts: Mapping[ResidueId, CysteineMichaelAdductBinding]
    _requests: Mapping[
        tuple[ResidueId, PolymerChemicalSite], MicrostateConstraints | None
    ]
    _retained_selections: Mapping[ResidueId, SelectedRetainedChemistry]
    _excluded_retained_residue_ids: frozenset[ResidueId]
    _retained_context: RetainedAminoAcidContext
    _glycosidic_links: GlycosidicLinks | None
    _fixed_context_by_residue: dict[ResidueId, FixedPolymerHydrogenContext | None]
    _cap_preparation_by_residue: dict[ResidueId, LinkedPeptideCap | None]

    def __init__(
        self,
        context: PolymerMicrostateContext,
        component_library: ComponentLibrary,
        *,
        requests: Mapping[
            tuple[ResidueId, PolymerChemicalSite], MicrostateConstraints | None
        ]
        | None = None,
        excluded_retained_residue_ids: frozenset[ResidueId] = frozenset(),
        retained_selections: Mapping[ResidueId, SelectedRetainedChemistry]
        | None = None,
    ) -> None:
        requested = {} if requests is None else dict(requests)
        selections = MappingProxyType(dict(retained_selections or {}))
        excluded = frozenset(excluded_retained_residue_ids)
        binding = active_site_protonations()
        object.__setattr__(self, "_site_binding", binding)
        object.__setattr__(self, "_peptide_ports", active_peptide_ports())
        pending = dict(requested)
        adducts = {}
        coordinate_dependent_adducts = False
        for ligand in context.source.constitution.ligands:
            attachments = RetainedCovalentContext(
                context.source, ligand.residue_id
            ).attachments
            if not any(
                bond.relationship_type is BondRelationshipType.COVALENT
                and outside.atom_name == "SG"
                and (
                    partner := context.source.constitution.residue_or_ligand(
                        outside.residue_id
                    )
                )
                is not None
                and partner.component_id == "CYS"
                for bond, _, outside in attachments
            ):
                continue
            coordinate_dependent_adducts = True
            ligand_template = component_library.get(ligand.component_id)
            if ligand_template is None:
                continue
            try:
                binding = CysteineMichaelAdductBinding(
                    context.source, ligand, ligand_template, component_library
                )
                if binding.cysteine_is_realized():
                    adducts[binding.sulfur.residue_id] = binding
            except ValueError:
                continue
        targets = {}
        for chain in context.source.constitution.chains:
            for residue in chain.residues:
                template = component_library.get(residue.component_id)
                if template is None:
                    continue
                if (
                    standard_microstate_candidates(
                        template.backbone_family_component_id,
                        PolymerChemicalSite.BACKBONE_N,
                        PeptideLinkage.LINKED,
                    )
                    is None
                ):
                    continue
                entries = []
                for site in pras_polymer_microstate_sites(
                    context, residue.residue_id, template
                ):
                    key = (residue.residue_id, site.kind)
                    retain = key not in pending
                    preferences = pras_microstate_preferences(site)
                    if site.kind is PolymerChemicalSite.SIDECHAIN:
                        if template.component_id == "HIS":
                            preferences = preferences[:1]
                        elif template.component_id == "CYS":
                            preferences = _cysteine_microstate_preferences(
                                context, residue.residue_id, component_library
                            )
                    entries.append(
                        AminoAcidSitePreparation(
                            context,
                            residue.residue_id,
                            site,
                            preferences=preferences,
                            override=pending.pop(key, None),
                            retain_applied_choice=retain,
                        )
                    )
                targets[residue.residue_id] = tuple(entries)
        retained_context = RetainedAminoAcidContext(context.source)
        object.__setattr__(self, "_retained_context", retained_context)
        coordinate_dependent_retained = False
        for residue in context.source.constitution.ligands:
            if residue.residue_id in excluded or residue.residue_id in selections:
                continue
            template = component_library.get(residue.component_id)
            if template is None:
                continue
            entries = []
            for site in retained_context.admitted_sites(residue.residue_id, template):
                preferences = pras_microstate_preferences(site)
                if site.kind is PolymerChemicalSite.SIDECHAIN:
                    if template.component_id == "HIS":
                        preferences = preferences[:1]
                    elif template.component_id == "CYS" and any(
                        bond.relationship_type
                        is BondRelationshipType.METAL_COORDINATION
                        for bond in retained_context.external_heavy_bonds(
                            AtomRef(residue.residue_id, "SG")
                        )
                    ):
                        preferences = _cysteine_microstate_preferences(
                            context, residue.residue_id, component_library
                        )
                entries.append(
                    AminoAcidSitePreparation(
                        retained_context,
                        residue.residue_id,
                        site,
                        preferences=preferences,
                    )
                )
            if entries:
                targets[residue.residue_id] = tuple(entries)
                coordinate_dependent_retained = True
        if pending:
            raise ValueError("microstate request targets an absent polymer site")
        unresolved_histidines = tuple(
            target
            for entries in targets.values()
            for target in entries
            if not target.is_requested()
            and target.site.template.component_id == "HIS"
            and target.site.kind is PolymerChemicalSite.SIDECHAIN
            and target.resolution.status is MicrostateResolutionStatus.AMBIGUOUS
            and all(
                graph.protonation_key()[0] == 0
                for graph in target.resolution.candidates
            )
        )
        if unresolved_histidines:
            environment = HistidineEnvironment(
                context,
                component_library,
                {
                    target.residue_id: target.resolution
                    for entries in targets.values()
                    for target in entries
                    if target.site.kind is PolymerChemicalSite.SIDECHAIN
                },
            )
            for target in unresolved_histidines:
                preference = environment.preference(target.residue_id)
                defaults = pras_microstate_preferences(target.site)
                updated = replace(
                    target,
                    preferences=(
                        defaults[0],
                        *((preference,) if preference is not None else ()),
                        *defaults[1:],
                    ),
                )
                targets[target.residue_id] = tuple(
                    updated if entry is target else entry
                    for entry in targets[target.residue_id]
                )
        object.__setattr__(
            self,
            "_coordinate_dependent",
            binding is not None
            or bool(unresolved_histidines)
            or coordinate_dependent_adducts
            or coordinate_dependent_retained
            or any(
                residue.component_id in PEPTIDE_CAP_COMPONENT_IDS
                for residue in context.source.constitution.iter_residues(
                    include_ligands=True
                )
            ),
        )
        object.__setattr__(self, "_cysteine_adducts", MappingProxyType(adducts))
        object.__setattr__(self, "_targets", MappingProxyType(targets))
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "_glycosidic_links", None)
        object.__setattr__(self, "_fixed_context_by_residue", {})
        object.__setattr__(self, "_cap_preparation_by_residue", {})
        object.__setattr__(self, "component_library", component_library)
        object.__setattr__(self, "_requests", MappingProxyType(requested))
        object.__setattr__(self, "_retained_selections", selections)
        object.__setattr__(self, "_excluded_retained_residue_ids", excluded)
        object.__setattr__(
            self, "_disulfides", disulfide_bonded_cysteine_residue_ids(context.source)
        )

    @property
    def retained_selections(self) -> Mapping[ResidueId, SelectedRetainedChemistry]:
        """Return explicit retained chemistry selections keyed by residue."""

        return self._retained_selections

    @property
    def glycosidic_links(self) -> GlycosidicLinks:
        """Return the shared snapshot-scoped O-glycosidic link evaluator."""

        links = self._glycosidic_links
        if links is None:
            links = GlycosidicLinks(
                self.context.source,
                self.component_library,
                self._retained_selections,
            )
            object.__setattr__(self, "_glycosidic_links", links)
        return links

    def for_inputs(
        self,
        structure: ProteinStructure,
        component_library: ComponentLibrary,
        *,
        requests: Mapping[
            tuple[ResidueId, PolymerChemicalSite], MicrostateConstraints | None
        ]
        | None = None,
        retained_selections: Mapping[ResidueId, SelectedRetainedChemistry]
        | None = None,
    ) -> "AminoAcidPreparation":
        """Bind placement targets to the exact snapshot and complete requests.

        Parameters
        ----------
        structure : ProteinStructure
            Snapshot whose coordinates and source evidence will be consumed.
        component_library : ComponentLibrary
            Definitions for this operation; identity is required for reuse.
        requests : Mapping or None
            Complete new request map, not a patch over this preparation's map.
            None and an empty map retain saved choices. A present None resets
            that site and is distinct from an absent key.
        retained_selections : Mapping or None
            Explicit retained chemistry selections to bind; None preserves the
            current selections on this preparation.

        Returns
        -------
        AminoAcidPreparation
            This instance only for identical bindings; otherwise a fresh one.

        Raises
        ------
        ValueError
            A request targets an absent polymer site.
        """
        requested = {} if requests is None else requests
        selections = (
            self._retained_selections
            if retained_selections is None
            else retained_selections
        )
        if (
            self.context.source is structure
            and self.component_library is component_library
            and self._requests == requested
            and self._retained_selections == selections
            and self._site_binding is active_site_protonations()
            and self._peptide_ports is active_peptide_ports()
        ):
            return self
        return AminoAcidPreparation(
            PolymerMicrostateContext(structure),
            component_library,
            requests=requested,
            excluded_retained_residue_ids=self._excluded_retained_residue_ids,
            retained_selections=selections,
        )

    def matches_chemistry(self, structure: ProteinStructure) -> bool:
        """Check every input to selection, including an evaluated environment.

        Returns
        -------
        bool
            Whether all inputs to identity selection and realization are equal.
            This does not authorize reuse of coordinate placements.
        """
        source = self.context.source
        return (
            self._site_binding is active_site_protonations()
            and self._peptide_ports is active_peptide_ports()
            and (
                self._site_binding is None
                or source.polymer_blueprint == structure.polymer_blueprint
            )
            and source.constitution == structure.constitution
            and source.topology == structure.topology
            and source.provenance == structure.provenance
            and (
                not self._coordinate_dependent or source.geometry == structure.geometry
            )
        )

    def linked_peptide_cap(self, residue_id: ResidueId) -> LinkedPeptideCap | None:
        """Return stock linked-cap preparation, subordinate to explicit chemistry."""
        if (
            residue_id in self._excluded_retained_residue_ids
            or residue_id in self._retained_selections
        ):
            return None
        structure = self.context.source
        residue = structure.constitution.residue_or_ligand(residue_id)
        if residue is None:
            return None
        pdb_attachment = structure.provenance.ingress.pdb_adjacent_cap_link_for(
            residue_id
        )
        if (
            residue.component_id == "ACE"
            and residue.is_hetero
            and pdb_attachment is None
        ):
            return None
        cap = self.context.linked_peptide_cap(residue_id)
        if cap is None:
            return None
        if residue_id in self._cap_preparation_by_residue:
            return self._cap_preparation_by_residue[residue_id]

        template = self.component_library.get(cap.component_id)
        selected = cap
        if cap.component_id == "NME":
            if template is not None:
                return None
        elif template is None or template != build_default_component_library().get(
            "ACE"
        ):
            return None
        if cap.refusal is None:
            try:
                if pdb_attachment is not None:
                    self._validate_pdb_cap_partner(cap, residue, template)
                elif template is not None:
                    RetainedTemplateBinding(
                        structure, residue, template, self.component_library
                    )
            except ValueError as error:
                selected = LinkedPeptideCap(
                    residue_id, cap.component_id, refusal=str(error)
                )
        self._cap_preparation_by_residue[residue_id] = selected
        return selected

    def _validate_pdb_cap_partner(
        self,
        cap: LinkedPeptideCap,
        residue: ResidueSite,
        template: ResidueTemplate | None,
    ) -> None:
        """Check linked partner valence in the proposed graph before publication."""
        context = self.context
        source = context.source
        constitution = source.constitution
        if cap.heavy_bond_updates:
            bonds = {bond.endpoint_pair(): bond for bond in source.topology.bonds}
            bonds.update(
                (bond.endpoint_pair(), bond) for bond in cap.heavy_bond_updates
            )
            staged = ProteinStructure.from_payload(
                constitution=constitution,
                geometry=source.geometry,
                topology=StructureTopology(
                    constitution=constitution,
                    atom_topologies=source.topology.atom_topologies,
                    bonds=tuple(bonds.values()),
                ),
                polymer_blueprint=source.polymer_blueprint,
                provenance=source.provenance,
            )
            context = PolymerMicrostateContext(staged)

        partner = cap.partner
        assert partner is not None
        if template is not None:
            binding = RetainedTemplateBinding(
                context.source, residue, template, self.component_library
            )
            if binding.external_bonds != ((AtomRef(residue.residue_id, "C"), partner),):
                raise ValueError(
                    "the stock acyl template did not bind the proposed attachment"
                )

        neighbor = constitution.residue_or_ligand(partner.residue_id)
        assert neighbor is not None
        backbone_template = self.component_library.get(neighbor.component_id)
        if backbone_template is None:
            raise ValueError("the cap partner has no supported backbone template")
        kind = (
            PolymerChemicalSite.BACKBONE_N
            if partner.atom_name == "N"
            else PolymerChemicalSite.BACKBONE_C
        )
        site = context.backbone_site(partner.residue_id, backbone_template, kind)
        resolution = context.resolve(partner.residue_id, site)
        graph = resolution.graph
        if site.linkage is not PeptideLinkage.LINKED or graph is None:
            detail = "; ".join(resolution.details) or "backbone linkage is unresolved"
            raise ValueError(
                f"the cap partner's linked chemistry is incompatible: {detail}"
            )
        parents = context.hydrogen_attachments(partner.residue_id, site, resolution)
        if (
            sum(parent == partner.atom_name for parent in parents.values())
            > graph.atom(partner.atom_name).hydrogens
        ):
            raise ValueError(
                "the cap partner carries excess H/D/T for a linked backbone"
            )

    def fixed_hydrogen_context(
        self, residue_id: ResidueId
    ) -> FixedPolymerHydrogenContext | None:
        """Select fixed H inventories and retain unresolved parent identities.

        Parameters
        ----------
        residue_id : ResidueId
            Amino-acid occurrence in the preparation snapshot.

        Returns
        -------
        FixedPolymerHydrogenContext or None
            Partial or resolved fixed-H selection; None when no template exists.

        Raises
        ------
        ValueError
            The occurrence is absent from this snapshot.
        """
        residue = self.context.source.constitution.residue_or_ligand(residue_id)
        if residue is None:
            raise ValueError("fixed H preparation requires a present residue")
        if residue_id in self._fixed_context_by_residue:
            return self._fixed_context_by_residue[residue_id]
        template = self.component_library.get(residue.component_id)
        if template is None:
            self._fixed_context_by_residue[residue_id] = None
            return None
        fixed_context = FixedPolymerHydrogenContext(
            self.context,
            residue_id,
            template,
            self.component_library,
            controlled_parent_names=frozenset(
                name
                for target in self.targets_for(residue_id)
                for name in target.controlled_parent_names()
            ),
            cysteine_adduct=self._cysteine_adducts.get(residue_id),
            glycosidic_links=self.glycosidic_links,
        )
        self._fixed_context_by_residue[residue_id] = fixed_context
        return fixed_context

    def fixed_hydrogen_atom_sites(
        self, residue_id: ResidueId
    ) -> tuple[tuple[AtomSite, str], ...]:
        """Select fixed-template H identities outside coupled chemical sites.

        Parameters
        ----------
        residue_id : ResidueId
            Amino-acid occurrence in this snapshot.

        Returns
        -------
        tuple[tuple[AtomSite, str], ...]
            H identity and parent. Original identities precede current generated
            identities, then template names. No coordinates or bonds are inferred.

        Raises
        ------
        ValueError
            Original fixed-parent H exceed the template inventory, or a required
            identity collides with another atom. Unresolved linked parents are
            excluded rather than assigned the isolated template inventory.
        """
        residue = self.context.source.constitution.residue_or_ligand(residue_id)
        if residue is None:
            raise ValueError("fixed H preparation requires a present residue")
        template = self.component_library.get(residue.component_id)
        if template is None or not template.can_add_hydrogens():
            return ()
        constitution = self.context.source.constitution
        if constitution.residue_index(residue_id).value >= len(
            constitution.residue_slots
        ) - len(constitution.ligands):
            self._retained_context.require_compatible_scaffold(residue_id, template)
        isolated = template
        fixed_context = self.fixed_hydrogen_context(residue_id)
        assert fixed_context is not None
        template = fixed_context.template
        controlled = frozenset(
            name
            for target in self.targets_for(residue_id)
            for name in target.controlled_parent_names()
        )
        expected = fixed_context.hydrogen_atom_names()
        anchors = template.template_hydrogen_anchor_by_name(expected)
        names_by_parent: dict[str, list[str]] = {}
        for name in expected:
            parent = anchors.get(name)
            if parent is None or parent in controlled:
                continue
            if residue_id in self._disulfides and parent == "SG":
                continue
            names_by_parent.setdefault(parent, []).append(name)

        observation = self.context.source.provenance.local_chemistry_observation(
            residue_id
        )
        original = (
            None
            if observation is None
            else observation.constitution.residue_or_ligand(residue_id)
        )
        grammar = PolymerMicrostateSite(isolated, PolymerChemicalSite.SIDECHAIN)
        selected: dict[str, list[AtomSite]] = {parent: [] for parent in names_by_parent}
        for candidate in (original, residue):
            if candidate is None or candidate.component_id != residue.component_id:
                continue
            named = self.context.hydrogen_parents(
                residue_id, grammar, original=candidate is original
            )
            for atom in candidate.atom_sites:
                parent = named.get(atom.name)
                if parent not in selected:
                    continue
                entries = selected[parent]
                if any(entry.name == atom.name for entry in entries):
                    continue
                if len(entries) >= len(names_by_parent[parent]):
                    if candidate is original:
                        raise ValueError(
                            f"source H exceed fixed template inventory at {parent}"
                        )
                    continue
                entries.append(atom)
        result = []
        used = {atom.name for entries in selected.values() for atom in entries}
        for parent, names in names_by_parent.items():
            entries = selected[parent]
            for name in names:
                if len(entries) == len(names):
                    break
                if name in used:
                    continue
                if residue.has_atom_site(name):
                    raise ValueError(f"fixed H identity collides with {name}")
                entries.append(AtomSite(name, "H"))
                used.add(name)
            if len(entries) != len(names):
                raise ValueError(f"fixed H names exhausted at {parent}")
            result.extend((atom, parent) for atom in entries)
        return tuple(result)

    def fixed_hydrogen_topology_updates(
        self, residue_id: ResidueId
    ) -> tuple[TopologyBond, ...]:
        """Propose bonds for present fixed H without placing or renaming atoms.

        Parameters
        ----------
        residue_id : ResidueId
            Polymer residue whose source inventory is to be retained.

        Returns
        -------
        tuple[TopologyBond, ...]
            Supported updates outside coupled microstate sites. Missing atoms
            remain for H placement; absent component support produces no update.

        Raises
        ------
        ValueError
            H inventory or attachment evidence is contradictory or unsupported.
        """
        selected = {atom.name for atom, _ in self.fixed_hydrogen_atom_sites(residue_id)}
        if not selected:
            return ()
        structure = self.context.source
        residue = structure.constitution.residue_site_at(
            structure.constitution.residue_index(residue_id)
        )
        template = self.component_library.get(residue.component_id)
        assert template is not None
        context = self.context
        if structure.constitution.residue_index(residue_id).value >= len(
            structure.constitution.residue_slots
        ) - len(structure.constitution.ligands):
            context = self._retained_context
        return tuple(
            bond
            for bond in context.hydrogen_topology_updates(
                residue_id,
                PolymerMicrostateSite(template, PolymerChemicalSite.SIDECHAIN),
            )
            if any(
                structure.constitution.atom_site_at(index).is_hydrogen()
                and structure.constitution.atom_ref_at(index).atom_name in selected
                for index in bond.endpoint_pair()
            )
        )

    def targets_for(
        self, residue_id: ResidueId
    ) -> tuple[AminoAcidSitePreparation, ...]:
        """Return chemical targets for an admitted amino-acid occurrence.

        Parameters
        ----------
        residue_id : ResidueId
            Residue identity in the bound snapshot.

        Returns
        -------
        tuple[AminoAcidSitePreparation, ...]
            Empty for unknown or unadmitted components; emptiness is
            not evidence of chemistry readiness.
        """
        return self._targets.get(residue_id, ())

    def ordinary_hydrogen_targets_for(
        self, residue_id: ResidueId
    ) -> tuple[AminoAcidSitePreparation, ...]:
        """Return coupled sites writable by ordinary hydrogen completion.

        Parameters
        ----------
        residue_id : ResidueId
            Occurrence in the bound snapshot.

        Returns
        -------
        tuple of AminoAcidSitePreparation
            Targets not reserved for a caller's site-specific write.
        """
        targets = self.targets_for(residue_id)
        if self._site_binding is None:
            return targets
        return tuple(target for target in targets if not target.is_requested())

    def known_hydrogen_atom_sites(
        self, residue_id: ResidueId
    ) -> tuple[tuple[AtomSite, str], ...]:
        """Project selected H identities without claiming whole-residue coverage.

        Parameters
        ----------
        residue_id : ResidueId
            Admitted occurrence in this snapshot.

        Returns
        -------
        tuple[tuple[AtomSite, str], ...]
            Known disjoint inventories. Unresolved sites remain in targets_for
            and readiness; omitting them here never certifies completion.
        """
        try:
            known = list(self.fixed_hydrogen_atom_sites(residue_id))
        except ValueError:
            known = []
        for target in self.targets_for(residue_id):
            try:
                known.extend(target.hydrogen_atom_sites())
            except ValueError:
                continue
        return tuple(known)

    def fixed_hydrogen_placement_names(self, residue_id: ResidueId) -> tuple[str, ...]:
        """Select fixed-H operations whose existing primitive has its anchors.

        Parameters
        ----------
        residue_id : ResidueId
            Admitted occurrence in this snapshot.

        Returns
        -------
        tuple[str, ...]
            Template-coordinate names, not final source-preserving identities.
            This is placement admission, not the whole chemical H requirement.
        """
        fixed = self.fixed_hydrogen_context(residue_id)
        residue = self.context.source.constitution.residue_or_ligand(residue_id)
        if fixed is None or residue is None:
            return ()
        controlled = {
            name
            for target in self.targets_for(residue_id)
            for name in target.controlled_parent_names()
        }
        names = fixed.hydrogen_atom_names()
        anchors = fixed.template.template_hydrogen_anchor_by_name(names)
        present = set(residue.atom_site_names())
        available = set(names)
        semantics = fixed.template.hydrogen_semantics
        if isinstance(semantics, HydrogenSemantics):
            if semantics.rotatable_kind is not None:
                # These fixed-body primitives use N/CA and side-chain anchors,
                # but do not read the peptide carbonyl.
                required = set(fixed.template.expected_polymer_heavy_atom_names()) - {
                    "C",
                    "O",
                }
                if not required <= present:
                    return ()
            else:
                available = {
                    name
                    for outputs, _method, arguments in (
                        semantics.static_plan(include_backbone_hydrogen=False) or ()
                    )
                    if all(
                        not isinstance(arg, str) or arg in present for arg in arguments
                    )
                    for name in outputs
                }
        return tuple(
            name
            for name in names
            if name in available
            and anchors.get(name) in present
            and anchors.get(name) not in controlled
        )

    def has_pending_hydrogen_updates(self, residue_id: ResidueId) -> bool:
        """Return whether ordinary H completion has an edit on this residue.

        Parameters
        ----------
        residue_id : ResidueId
            Amino-acid occurrence in this preparation's snapshot.

        Returns
        -------
        bool
            Whether a selected graph, H identity or fixed H bond needs an edit.
            An unresolved or incompatible fixed inventory does not create work.

        Raises
        ------
        ValueError
            The residue is absent from the snapshot.

        Notes
        -----
        Unresolved parents do not become executable work merely because the
        residue's overall H coverage remains incomplete.
        """
        for target in self.ordinary_hydrogen_targets_for(residue_id):
            if target.resolution.graph is None or target.is_realized():
                continue
            if not isinstance(target.context, RetainedAminoAcidContext):
                return True
            try:
                target.hydrogen_atom_sites()
            except ValueError:
                continue
            return True
        residue = self.context.source.constitution.residue_or_ligand(residue_id)
        if residue is None:
            raise ValueError("H update assessment requires a present residue")
        template = self.component_library.get(residue.component_id)
        if template is None:
            return False
        fixed_context = self.fixed_hydrogen_context(residue_id)
        try:
            selected = self.fixed_hydrogen_atom_sites(residue_id)
            constitution = self.context.source.constitution
            if constitution.residue_index(residue_id).value < len(
                constitution.residue_slots
            ) - len(constitution.ligands):
                return (
                    any(not residue.has_atom_site(atom.name) for atom, _ in selected)
                    or bool(self.fixed_hydrogen_topology_updates(residue_id))
                    or (
                        fixed_context is not None
                        and any(
                            residue.has_atom_site(name)
                            for name in fixed_context.removable_alcohol_hydrogen_names
                        )
                    )
                )
            if residue_id in self._disulfides:
                first, second = RetainedCovalentContext(
                    self.context.source, residue_id
                ).require_neutral_disulfide_pair()
                bond = self.context.source.topology.bond_between(
                    constitution.atom_index(first), constitution.atom_index(second)
                )
                if bond is not None and bond.order != 1:
                    return True
            available_names = self.fixed_hydrogen_placement_names(residue_id)
            available_parents = set(
                template.template_hydrogen_anchor_by_name(available_names).values()
            )
            if any(
                not residue.has_atom_site(atom.name) and parent in available_parents
                for atom, parent in selected
            ):
                return True
            return bool(self.fixed_hydrogen_topology_updates(residue_id))
        except ValueError:
            return False


def pras_polymer_microstate_sites(
    context: PolymerMicrostateContext,
    residue_id: ResidueId,
    template: ResidueTemplate,
) -> tuple[PolymerMicrostateSite, ...]:
    """Select PRAS preparation contexts without promoting assumptions to evidence.

    Parameters
    ----------
    context : PolymerMicrostateContext
        Snapshot-bound current chemistry and original observations.
    residue_id : ResidueId
        Polymer residue to prepare.
    template : ResidueTemplate
        Active component template; its applicability is checked by site resolution.

    Returns
    -------
    tuple[PolymerMicrostateSite, ...]
        Catalogued side-chain sites plus backbone N/C sites. Unbonded outer
        chain ends receive a marked free-terminal preparation assumption; current
        external relationships and original evidence cannot be overridden by it.
        Uncrosslinked CYS uses a coupled site for a declared thiolate or typed
        coordination. Unannotated, uncoordinated CYS keeps its fixed template.
        No pKa prediction or biological completeness claim is made.

    Raises
    ------
    ResidueNotFoundError
        The residue is absent from the snapshot.
    ValueError
        The residue is not polymer.
    """
    sites = []
    if standard_microstate_candidates(
        template.component_id, PolymerChemicalSite.SIDECHAIN, PeptideLinkage.UNKNOWN
    ) is not None and (
        template.component_id != "CYS"
        or context.has_coupled_cysteine_sulfur(residue_id)
    ):
        sites.append(PolymerMicrostateSite(template, PolymerChemicalSite.SIDECHAIN))
    sites.extend(
        context.backbone_site(residue_id, template, kind, assume_free_chain_ends=True)
        for kind in (PolymerChemicalSite.BACKBONE_N, PolymerChemicalSite.BACKBONE_C)
    )
    return tuple(sites)


def pras_microstate_preferences(
    site: PolymerMicrostateSite,
) -> tuple[MicrostateConstraints, ...]:
    """Express the legacy H convention as coupled-graph preferences.

    Parameters
    ----------
    site : PolymerMicrostateSite
        Chemical decision unit with caller-established backbone linkage.
        Applicability, including custom-template refusal, belongs to its resolver.

    Returns
    -------
    tuple[MicrostateConstraints, ...]
        Ordered, source-compatible preferences: charged ARG/LYS, deprotonated
        ASP/GLU, neutral HIS followed by epsilon tautomer, and zwitterionic free
        termini. Linked backbones and sites outside this policy have no preference.

    Notes
    -----
    This is a preparation convention, not a pKa or environmental prediction.
    Optional PRAS histidine-ratio targets supply explicit ring constraints instead
    of changing this default. A predictor can supply different preferences to
    the same resolver without taking ownership of graph application.
    """
    component = site.template.component_id
    if site.kind is PolymerChemicalSite.SIDECHAIN:
        if component == "CYS":
            return (MicrostateConstraints(charges=(("SG", 0),)),)
        if component == "ARG":
            return (
                MicrostateConstraints(hydrogens=(("NE", 1), ("NH1", 2), ("NH2", 2))),
            )
        if component == "LYS":
            return (MicrostateConstraints(hydrogens=(("NZ", 3),)),)
        if component == "ASP":
            return (MicrostateConstraints(hydrogens=(("OD1", 0), ("OD2", 0))),)
        if component == "GLU":
            return (MicrostateConstraints(hydrogens=(("OE1", 0), ("OE2", 0))),)
        if component == "HIS":
            return (
                MicrostateConstraints(charges=(("ND1", 0), ("NE2", 0))),
                MicrostateConstraints(hydrogens=(("ND1", 0), ("NE2", 1))),
            )
    elif site.linkage is PeptideLinkage.FREE:
        if site.kind is PolymerChemicalSite.BACKBONE_N:
            return (
                MicrostateConstraints(
                    hydrogens=(
                        (
                            "N",
                            2
                            if site.template.backbone_family_component_id == "PRO"
                            else 3,
                        ),
                    )
                ),
            )
        if site.kind is PolymerChemicalSite.BACKBONE_C:
            return (MicrostateConstraints(hydrogens=(("O", 0), ("OXT", 0))),)

    return ()


def _cysteine_microstate_preferences(
    context: PolymerMicrostateContext,
    residue_id: ResidueId,
    component_library: ComponentLibrary,
) -> tuple[MicrostateConstraints, ...]:
    sulfur = AtomRef(residue_id, "SG")
    if context.source.constitution.resolve_atom_index(sulfur) is None:
        return ()
    coordination = tuple(
        bond
        for bond in context.external_heavy_bonds(sulfur)
        if bond.relationship_type is BondRelationshipType.METAL_COORDINATION
    )
    if len(coordination) != 1:
        return ()
    partner = next(
        context.source.constitution.atom_ref_at(index)
        for index in coordination[0].endpoint_pair()
        if context.source.constitution.atom_ref_at(index) != sulfur
    )
    residue = context.source.constitution.residue_or_ligand(partner.residue_id)
    if residue is None or residue.component_id != "HEM" or partner.atom_name != "FE":
        return ()
    template = component_library.get("HEM")
    stock = build_default_component_library().get("HEM")
    if (
        template is None
        or template != stock
        or not template.has_complete_heavy_scaffold(residue)
    ):
        return ()

    observation = context.source.provenance.ingress.observation
    if observation is not None and not observation.heavy_atoms_are_preserved_in(
        residue
    ):
        return ()

    # A preparation preference never excludes source-compatible neutral thiol.
    return (MicrostateConstraints(charges=(("SG", -1),)),)
