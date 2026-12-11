"""Constitutional substitution at a represented alcohol-pyranose bond."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType

from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.chemistry.component.pyranose import AlcoholHydroxyl, PyranoseScaffold
from protrepair.chemistry.component.semantics import IdealGeometryHydrogenSemantics
from protrepair.chemistry.component.template import ResidueTemplate
from protrepair.chemistry.microstate.catalog import PolymerChemicalSite
from protrepair.chemistry.microstate.polymer import PolymerMicrostateSite
from protrepair.chemistry.retained_non_polymer.definition import NamedGraphAssignment
from protrepair.chemistry.retained_non_polymer.evidence import (
    RefusedSmiles,
    SelectedRetainedChemistry,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.constitution import (
    ResidueRole,
    ResidueSite,
    StructureConstitution,
)
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.topology import (
    BondProvenance,
    BondRelationshipType,
    StructureTopology,
    TopologyBond,
)

_NONCOVALENT = frozenset(
    {BondRelationshipType.HYDROGEN_BOND, BondRelationshipType.METAL_COORDINATION}
)


@dataclass(frozen=True, slots=True)
class AlcoholSubstitution:
    """A supported ether inventory, independent of donor placement or readiness."""

    donor: AtomRef
    acceptor: AtomRef
    removable_hydrogens: tuple[str, ...]


class GlycosidicLinks:
    """Resolve O-linked products against one snapshot and its selected chemistry.

    Parameters
    ----------
    structure : ProteinStructure
        Structure with the represented attachment and applicable source evidence.
    component_library : ComponentLibrary
        Active precursor templates.
    selections : Mapping[ResidueId, SelectedRetainedChemistry] or None
        Explicit occurrence selections, including refusals. These do not grant
        permission to transform an isolated graph into a glycoside.
    """

    def __init__(
        self,
        structure: ProteinStructure,
        component_library: ComponentLibrary,
        selections: Mapping[ResidueId, SelectedRetainedChemistry] | None = None,
    ) -> None:
        self._structure = structure
        self._library = component_library
        self._selections = MappingProxyType(dict(selections or {}))
        self._precursors: dict[ResidueId, ResidueTemplate] = {}
        self._decisions: dict[
            tuple[AtomRef, AtomRef], AlcoholSubstitution | str | None
        ] = {}
        self._scaffolds: dict[str, tuple[ResidueTemplate, PyranoseScaffold | None]] = {}

    def for_precursor(
        self, residue: ResidueSite, template: ResidueTemplate
    ) -> "GlycosidicLinks":
        """Use a separately supplied precursor only for the occurrence it describes."""
        if self._library.get(residue.component_id) is template:
            return self
        local = GlycosidicLinks(self._structure, self._library, self._selections)
        local._precursors[residue.residue_id] = template
        return local

    def scaffold(self, template: ResidueTemplate) -> PyranoseScaffold | None:
        """Find the pyranose roles shared by the template's heavy and H graphs."""
        cached = self._scaffolds.get(template.component_id)
        if cached is not None and cached[0] is template:
            return cached[1]
        roles = None
        semantics = template.hydrogen_semantics
        if isinstance(semantics, IdealGeometryHydrogenSemantics):
            try:
                roles = PyranoseScaffold(semantics.component)
            except ValueError:
                pass
        if roles is not None:
            definition, precursor = (
                {
                    (frozenset((b.atom_name_1, b.atom_name_2)), b.order, b.aromatic)
                    for b in bonds
                }
                for bonds in (template.definition.bonds, roles.component.heavy_bonds())
            )
            if (
                definition != precursor
                or set(template.expected_heavy_atom_names())
                != set(roles.component.heavy_atom_names())
                or any(
                    template.definition.formal_charges.get(a.atom_name, 0)
                    != a.formal_charge
                    for a in roles.component.heavy_atoms()
                )
            ):
                raise ValueError(
                    "pyranose template and H chemistry disagree on the precursor graph"
                )
        self._scaffolds[template.component_id] = (template, roles)
        return roles

    def for_alcohol(
        self, acceptor: AtomRef, partner: AtomRef
    ) -> AlcoholSubstitution | None:
        """Interpret an incident bond when the first atom can be an alcohol oxygen.

        Returns
        -------
        AlcoholSubstitution or None
            The shared constitutional result, or no alcohol role at this endpoint.

        Raises
        ------
        ValueError
            The represented attachment lacks a compatible precursor or conflicts
            with supplied chemistry. A caller may not fall back to the free OH.
        """
        atom = self._structure.constitution.resolve_atom_site(acceptor)
        if atom is None or atom.element != "O":
            return None
        key = (acceptor, partner) if acceptor < partner else (partner, acceptor)
        if key not in self._decisions:
            try:
                self._decisions[key] = self._substitution(acceptor, partner)
            except ValueError as exc:
                self._decisions[key] = (
                    f"{acceptor.display_token()}--{partner.display_token()}: {exc}"
                )
        decision = self._decisions[key]
        if isinstance(decision, str):
            raise ValueError(decision)  # noqa: TRY004 - The cached rejection describes incompatible input chemistry.
        return decision

    def _substitution(
        self, acceptor: AtomRef, donor: AtomRef
    ) -> AlcoholSubstitution | None:
        s = self._structure
        constitution = s.constitution
        a_site = constitution.residue_or_ligand(acceptor.residue_id)
        d_site = constitution.residue_or_ligand(donor.residue_id)
        if a_site is None or d_site is None or acceptor.residue_id == donor.residue_id:
            return None
        donor_index = constitution.resolve_atom_index(donor)
        if donor_index is None:
            return None
        bond = s.topology.bond_between(constitution.atom_index(acceptor), donor_index)
        if bond is None or bond.relationship_type in _NONCOVALENT:
            return None
        for rid in (acceptor.residue_id, donor.residue_id):
            selection = self._selections.get(rid)
            if selection is not None:
                label = (
                    selection.model_label
                    if isinstance(selection, NamedGraphAssignment)
                    else "caller SMILES"
                )
                reason = (
                    f": {selection.detail}"
                    if isinstance(selection, RefusedSmiles)
                    else ""
                )
                raise ValueError(
                    f"{label} at {rid.display_token()} does not select a glycosidic precursor{reason}"
                )

        a_template = self._precursors.get(acceptor.residue_id) or self._library.get(
            a_site.component_id
        )
        d_template = self._precursors.get(donor.residue_id) or self._library.get(
            d_site.component_id
        )
        if a_template is None or d_template is None:
            missing = a_site if a_template is None else d_site
            raise ValueError(
                f"unclassified attachment: no reference for {missing.component_id}"
            )
        if (
            constitution.role_at(constitution.residue_index(donor.residue_id))
            is not ResidueRole.LIGAND
        ):
            return None
        donor_roles = self.scaffold(d_template)
        if donor_roles is None:
            raise ValueError(f"{d_site.component_id} has no supported pyranose donor")
        donor_roles.require_donor(donor.atom_name)
        if (
            constitution.role_at(constitution.residue_index(acceptor.residue_id))
            is ResidueRole.POLYMER
        ):
            group = AlcoholHydroxyl.in_polymer(a_template, a_site, acceptor.atom_name)
            if group is None:
                raise ValueError(
                    "acceptor is not a represented neutral aliphatic hydroxyl"
                )
            carbon = group.carbon
        else:
            roles = self.scaffold(a_template)
            if roles is None:
                return None
            roles.require_acceptor(acceptor.atom_name)
            (carbon,) = roles.component.bonded_atom_names(acceptor.atom_name) - {
                roles.hydroxyl_hydrogens[acceptor.atom_name]
            }

        if (
            bond.provenance is not BondProvenance.SOURCE_EXPLICIT
            or not _declared_single(bond)
        ):
            raise ValueError(
                "glycosidic attachment requires a declared covalent single bond"
            )

        leaving = donor_roles.exocyclic_oxygen
        leaving_h = donor_roles.hydroxyl_hydrogens[leaving]
        d_obs = s.provenance.local_chemistry_observation(donor.residue_id)
        original = (
            None
            if d_obs is None
            else d_obs.constitution.residue_or_ligand(donor.residue_id)
        )
        grammar = PolymerMicrostateSite(d_template, PolymerChemicalSite.SIDECHAIN)
        if any(
            site is not None
            and (
                site.has_atom_site(leaving)
                or site.has_atom_site(leaving_h)
                or leaving in grammar.named_hydrogen_parents(site).values()
            )
            for site in (d_site, original)
        ):
            raise ValueError("original or current donor leaving group is present")

        bonded = donor_roles.component.bonded_atom_names(donor.atom_name)
        ring_neighbors = {
            atom.atom_name: atom.element
            for atom in donor_roles.component.heavy_atoms()
            if atom.atom_name in bonded and atom.atom_name != leaving
        }
        self._endpoint(donor, acceptor, d_template, "C", ring_neighbors, max_h=1)
        removable = self._endpoint(
            acceptor, donor, a_template, "O", {carbon: "C"}, max_h=0
        )
        return AlcoholSubstitution(donor, acceptor, removable)

    @cached_property
    def _unrepresented(self) -> frozenset[AtomRef]:
        observation = self._structure.provenance.ingress.observation
        if observation is None:
            return frozenset()
        return observation.unrepresented_attachment_endpoints()

    def _endpoint(
        self,
        ref: AtomRef,
        partner: AtomRef,
        template: ResidueTemplate,
        element: str,
        neighbors: Mapping[str, str],
        *,
        max_h: int,
    ) -> tuple[str, ...]:
        s = self._structure
        observation = s.provenance.local_chemistry_observation(ref.residue_id)
        site = s.constitution.residue_site_at(
            s.constitution.residue_index(ref.residue_id)
        )
        original_site = (
            None
            if observation is None
            else observation.constitution.residue_or_ligand(ref.residue_id)
        )
        if observation is not None:
            if ref in self._unrepresented:
                raise ValueError("another source partner is unrepresented")
            if (
                original_site is not None
                and original_site.component_id != site.component_id
            ):
                raise ValueError(
                    "original glycosidic endpoint has a different component"
                )
            try:
                original_h = _endpoint_hydrogens(
                    observation.constitution,
                    observation.topology,
                    ref,
                    partner,
                    template,
                    element,
                    neighbors,
                    require_present=False,
                )
            except ValueError as exc:
                raise ValueError(f"original structure: {exc}") from exc
            if len(original_h) > max_h:
                raise ValueError(
                    "original H contradict the glycosidic endpoint inventory"
                )
        current_h = _endpoint_hydrogens(
            s.constitution,
            s.topology,
            ref,
            partner,
            template,
            element,
            neighbors,
            require_present=True,
        )
        if len(current_h) <= max_h:
            return ()
        if (
            max_h
            or original_site is None
            or not original_site.has_atom_site(ref.atom_name)
            or any(
                original_site.has_atom_site(h) or site.atom_site(h).element != "H"
                for h in current_h
            )
        ):
            raise ValueError("supplied H contradict the glycosidic endpoint inventory")
        return current_h


def _declared_single(bond: TopologyBond) -> bool:
    metadata = bond.source_metadata
    return (
        bond.relationship_type is BondRelationshipType.COVALENT
        and bond.order in (None, 1)
        and not bond.aromatic
        and (
            metadata is None
            or (
                metadata.reported_relationship_type is BondRelationshipType.COVALENT
                and metadata.reported_order in (None, 1)
            )
        )
    )


def _endpoint_hydrogens(
    constitution: StructureConstitution,
    topology: StructureTopology,
    ref: AtomRef,
    partner: AtomRef,
    template: ResidueTemplate,
    element: str,
    neighbors: Mapping[str, str],
    *,
    require_present: bool,
) -> tuple[str, ...]:
    index = constitution.resolve_atom_index(ref)
    site = constitution.residue_or_ligand(ref.residue_id)
    if index is None or site is None:
        if require_present:
            raise ValueError("glycosidic endpoint is absent")
        return ()
    for name, expected in ((ref.atom_name, element), *neighbors.items()):
        atom_index = constitution.resolve_atom_index(AtomRef(ref.residue_id, name))
        if atom_index is None and not require_present:
            continue
        if (
            atom_index is None
            or constitution.atom_site_at(atom_index).element != expected
        ):
            raise ValueError(
                f"missing or incompatible local glycosidic scaffold at {name}"
            )
        if topology.formal_charge(atom_index) not in (None, 0):
            raise ValueError(f"conflicting glycosidic scaffold charge at {name}")

    named = PolymerMicrostateSite(
        template, PolymerChemicalSite.SIDECHAIN
    ).named_hydrogen_parents(site)
    hydrogens = {h for h, parent in named.items() if parent == ref.atom_name}
    incident = topology.incident_bonds_by_atom()
    for bond in incident.get(index, ()):
        if bond.relationship_type in _NONCOVALENT:
            continue
        other = constitution.atom_ref_at(
            bond.atom_index_2 if bond.atom_index_1 == index else bond.atom_index_1
        )
        if other.residue_id != ref.residue_id:
            if other != partner:
                raise ValueError(
                    "glycosidic anchor has a competing external attachment"
                )
            if bond.source_metadata is not None and not _declared_single(bond):
                raise ValueError("incompatible source glycosidic relationship or order")
            continue
        if site.atom_site(other.atom_name).is_hydrogen():
            hydrogens.add(other.atom_name)
        elif other.atom_name not in neighbors:
            raise ValueError("glycosidic endpoint has an incompatible heavy neighbor")
        if (
            bond.order not in (None, 1)
            or bond.aromatic
            or bond.relationship_type
            not in (BondRelationshipType.COVALENT, BondRelationshipType.UNKNOWN)
        ):
            raise ValueError("incompatible local glycosidic bond")
    bonded_parents: Mapping[str, str] | None = None
    attached = []
    for h in sorted(hydrogens):
        h_index = constitution.atom_index(AtomRef(ref.residue_id, h))
        other_attachment = any(
            b.relationship_type not in _NONCOVALENT and not b.involves(index)
            for b in incident.get(h_index, ())
        )
        if other_attachment:
            # A name can suggest this endpoint even when a unique bond selects another.
            if bonded_parents is None:
                bonded_parents = topology.residue_hydrogen_anchor_by_name(
                    constitution=constitution,
                    residue_index=constitution.residue_index(ref.residue_id),
                )
            if (
                parent := bonded_parents.get(h)
            ) is not None and parent != ref.atom_name:
                continue
        if other_attachment or topology.formal_charge(h_index) not in (None, 0):
            raise ValueError(
                "glycosidic endpoint H has a conflicting charge or attachment"
            )
        attached.append(h)
    return tuple(attached)
