"""Contextual pyranose inventory and stereo at deposited glycosidic links."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import isfinite

import numpy as np

from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.chemistry.component.pyranose import PyranoseScaffold
from protrepair.chemistry.component.semantics import (
    HeavyAtomSemantics,
    HydrogenOperation,
    HydrogenSemantics,
    IdealGeometryHeavyAtomSemantics,
    IdealGeometryHydrogenSemantics,
)
from protrepair.chemistry.component.template import ResidueTemplate
from protrepair.chemistry.inference.idealized_stereochemistry import (
    require_compatible_component_reference,
)
from protrepair.chemistry.microstate.catalog import PolymerChemicalSite
from protrepair.chemistry.microstate.polymer import PolymerMicrostateSite
from protrepair.chemistry.retained_non_polymer.covalent_context import (
    RetainedCovalentContext,
)
from protrepair.chemistry.retained_non_polymer.glycosidic_links import GlycosidicLinks
from protrepair.geometry.placement_vector import (
    PLACEMENT_VECTOR_NORM_EPSILON,
    PlacementVector,
)
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.constitution import ResidueRole, ResidueSite
from protrepair.structure.geometry import ResidueGeometry
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.topology import BondRelationshipType, TopologyBond

_NONCOVALENT = frozenset(
    {BondRelationshipType.HYDROGEN_BOND, BondRelationshipType.METAL_COORDINATION}
)
_ExternalLink = tuple[TopologyBond, AtomRef, AtomRef]


@dataclass(frozen=True, slots=True, init=False)
class GlycosidicTemplateBinding:
    """Interpret a supported covalent glycan without changing deposited atoms.

    Parameters
    ----------
    structure : ProteinStructure
        Current graph, coordinates and immutable original chemical observations.
    residue : ResidueSite
        Graph-qualified pyranose or a linked polymer ASN.
    template : ResidueTemplate
        Isolated component chemistry, never modified in place.
    component_library : ComponentLibrary
        Chemistry for both ends of this residue's incident links.
    glycosidic_links : GlycosidicLinks or None
        Shared alcohol decisions for the current snapshot and occurrence selections.

    Notes
    -----
    A donor's leaving O/H inventory is replaced by the actual N/O partner. Acceptor
    hydroxyl H or one ASN ND2 H is excluded from the application, not deleted
    from source. Incident endpoint chemistry must agree; remote residue geometry
    and inventory failures do not invalidate this residue's product.
    Other component families and unlinked templates retain their semantics.
    The alcohol may belong to another supported pyranose or a polymer.
    Polymer ASN ND2 retains its separate amide chemistry.
    An acceptor-only methyl glycoside retains its anomeric O--methyl group;
    only an anomeric donor requires a leaving hydroxyl in its isolated template.
    Sugar geometry must come from an idealized component; static heavy-atom
    placement programs are not adapted to substituted anchors.

    Raises
    ------
    ValueError
        Link type, scaffold, original H, charge or mapped 3D stereo is unsupported
        or contradictory. Placement and topology publication belong to transformers.
    """

    template: ResidueTemplate
    external_bonds: tuple[tuple[AtomRef, AtomRef], ...]
    amide_partner: AtomRef | None
    hydrogen_inventory_complete: bool | None
    _structure: ProteinStructure = field(repr=False)
    _residue_id: ResidueId
    _pyranose: PyranoseScaffold | None = field(repr=False)
    _donor_partner: AtomRef | None
    _removable_hydrogens: tuple[str, ...]

    def __init__(
        self,
        structure: ProteinStructure,
        residue: ResidueSite,
        template: ResidueTemplate,
        component_library: ComponentLibrary,
        *,
        glycosidic_links: GlycosidicLinks | None = None,
    ) -> None:
        object.__setattr__(self, "template", template)
        object.__setattr__(self, "external_bonds", ())
        object.__setattr__(self, "amide_partner", None)
        object.__setattr__(self, "hydrogen_inventory_complete", None)
        object.__setattr__(self, "_structure", structure)
        object.__setattr__(self, "_residue_id", residue.residue_id)
        object.__setattr__(self, "_pyranose", None)
        object.__setattr__(self, "_donor_partner", None)
        object.__setattr__(self, "_removable_hydrogens", ())
        constitution = structure.constitution
        initial_links = RetainedCovalentContext(
            structure, residue.residue_id
        ).attachments
        if residue.component_id == "ASN":
            initial_links = tuple(
                link for link in initial_links if link[1].atom_name == "ND2"
            )
        if not initial_links:
            return
        model = (
            glycosidic_links
            if glycosidic_links is not None
            else GlycosidicLinks(structure, component_library)
        )
        model = model.for_precursor(residue, template)
        roles = model.scaffold(template)
        if residue.component_id != "ASN" and roles is None:
            return

        links = initial_links
        if len({inside.atom_name for _, inside, _ in links}) != len(links):
            raise ValueError("glycosidic anchor requires exactly one external bond")
        removable = []
        for bond, inside, outside in links:
            partner = constitution.residue_or_ligand(outside.residue_id)
            assert partner is not None
            if residue.component_id == "ASN" or partner.component_id == "ASN":
                partner_template = component_library.get(partner.component_id)
                if partner_template is None:
                    raise ValueError("glycosidic partner has no supported template")
                self._require_amide_link(
                    inside,
                    outside,
                    bond,
                    roles,
                    model.scaffold(partner_template),
                    template,
                    partner_template,
                )
                continue
            acceptor, donor_ref = (
                (outside, inside)
                if (roles is not None and inside.atom_name == roles.anomeric_carbon)
                else (inside, outside)
            )
            substitution = model.for_alcohol(acceptor, donor_ref)
            if substitution is None:
                raise ValueError(
                    "glycosidic attachment requires one donor and an eligible alcohol"
                )
            if acceptor == inside:
                removable.extend(substitution.removable_hydrogens)

        object.__setattr__(self, "_removable_hydrogens", tuple(removable))

        if roles is not None:
            require_compatible_component_reference(roles.component)
            projected, donor = self._bind_sugar(residue, template, links, roles)
            anchors = PolymerMicrostateSite(
                template, PolymerChemicalSite.SIDECHAIN
            ).named_hydrogen_parents(residue)
            anchors.update(
                structure.topology.residue_hydrogen_anchor_by_name(
                    constitution=constitution,
                    residue_index=constitution.residue_index(residue.residue_id),
                )
            )
            self._require_sugar_stereo(
                residue.residue_id,
                roles,
                donor,
                structure.residue_geometry(
                    constitution.residue_index(residue.residue_id)
                ),
                anchors,
            )
        else:
            projected = self._bind_asparagine(residue, template)
            donor = None
        self._require_hydrogen_compatibility(residue, template, projected)
        object.__setattr__(self, "template", projected)
        object.__setattr__(
            self,
            "external_bonds",
            tuple((inside, outside) for _, inside, outside in links),
        )
        object.__setattr__(self, "_pyranose", roles)
        object.__setattr__(self, "_donor_partner", donor)
        if residue.component_id == "ASN":
            object.__setattr__(self, "amide_partner", links[0][2])

    def _require_amide_link(
        self,
        inside: AtomRef,
        outside: AtomRef,
        bond: TopologyBond,
        left_roles: PyranoseScaffold | None,
        right_roles: PyranoseScaffold | None,
        left_template: ResidueTemplate,
        right_template: ResidueTemplate,
    ) -> None:
        if (
            bond.relationship_type is not BondRelationshipType.COVALENT
            or bond.order not in (None, 1)
            or bond.aromatic
        ):
            raise ValueError("glycosidic attachment must be a covalent single bond")
        constitution = self._structure.constitution
        left = constitution.residue_or_ligand(inside.residue_id)
        right = constitution.residue_or_ligand(outside.residue_id)
        assert left is not None and right is not None
        if left.component_id == "ASN":
            donor, acceptor, acceptor_site = outside, inside, left
            donor_roles, donor_template, acceptor_template = (
                right_roles,
                right_template,
                left_template,
            )
        else:
            donor, acceptor, acceptor_site = inside, outside, right
            donor_roles, donor_template, acceptor_template = (
                left_roles,
                left_template,
                right_template,
            )
        if donor_roles is None:
            raise ValueError(
                "glycosidic attachment requires a supported anomeric donor"
            )
        donor_roles.require_donor(donor.atom_name)

        if (
            acceptor.atom_name != "ND2"
            or constitution.role_at(constitution.residue_index(acceptor.residue_id))
            is not ResidueRole.POLYMER
        ):
            raise ValueError("N-glycosylation requires polymer ASN ND2")
        self._require_asparagine_amide(acceptor_site, acceptor_template)
        for ref, element in ((donor, "C"), (acceptor, "N")):
            atom = constitution.resolve_atom_site(ref)
            if atom is None or atom.element != element:
                raise ValueError(
                    "glycosidic endpoint element disagrees with its template"
                )
            if self._structure.topology.formal_charge(
                constitution.atom_index(ref)
            ) not in (None, 0):
                raise ValueError("glycosidic endpoint has a conflicting formal charge")
            observation = self._structure.provenance.ingress.observation
            if observation is not None:
                original = observation.constitution.resolve_atom_index(ref)
                if original is not None and observation.topology.formal_charge(
                    original
                ) not in (None, 0):
                    raise ValueError(
                        "original glycosidic endpoint has a conflicting formal charge"
                    )
        for inside_ref, outside_ref in ((inside, outside), (outside, inside)):
            if not RetainedCovalentContext(
                self._structure, inside_ref.residue_id
            ).has_exclusive_attachment(inside_ref, outside_ref):
                raise ValueError("glycosidic anchor requires exactly one external bond")
        self._require_amide_endpoint_h(donor, donor_template)
        self._require_amide_endpoint_h(acceptor, acceptor_template)

    def _require_amide_endpoint_h(
        self, ref: AtomRef, template: ResidueTemplate
    ) -> None:
        observation = self._structure.provenance.ingress.observation
        if observation is None:
            return
        original = observation.constitution.residue_or_ligand(ref.residue_id)
        if original is None:
            return
        anchors = PolymerMicrostateSite(
            template, PolymerChemicalSite.SIDECHAIN
        ).named_hydrogen_parents(original)
        anchors.update(
            observation.topology.residue_hydrogen_anchor_by_name(
                constitution=observation.constitution,
                residue_index=observation.constitution.residue_index(ref.residue_id),
            )
        )
        hydrogens = tuple(
            atom
            for atom in original.atom_sites
            if atom.is_hydrogen() and anchors.get(atom.name) == ref.atom_name
        )
        if len(hydrogens) > 1 or any(
            observation.topology.formal_charge(
                observation.constitution.atom_index(AtomRef(ref.residue_id, atom.name))
            )
            not in (None, 0)
            for atom in hydrogens
        ):
            raise ValueError("original H contradict the glycosidic endpoint inventory")

    def _bind_sugar(
        self,
        residue: ResidueSite,
        template: ResidueTemplate,
        links: tuple[_ExternalLink, ...],
        roles: PyranoseScaffold,
    ) -> tuple[ResidueTemplate, AtomRef | None]:
        semantics = template.hydrogen_semantics
        if not isinstance(semantics, IdealGeometryHydrogenSemantics):
            raise ValueError("glycosidic donor requires idealized pyranose chemistry")  # noqa: TRY004 - Invalid data values retain their ValueError contract.
        component = roles.component
        donor = next(
            (
                outside
                for _, inside, outside in links
                if inside.atom_name == roles.anomeric_carbon
            ),
            None,
        )
        projected = roles.project(tuple(inside.atom_name for _, inside, _ in links))
        heavy_semantics = template.heavy_atom_semantics
        if isinstance(heavy_semantics, HeavyAtomSemantics):
            raise ValueError(  # noqa: TRY004 - Invalid data values retain their ValueError contract.
                "glycosidic binding does not adapt static heavy-atom programs"
            )
        if isinstance(heavy_semantics, IdealGeometryHeavyAtomSemantics):
            heavy_semantics = replace(heavy_semantics, component=projected)
        projected_template = replace(
            template,
            definition=replace(
                template.definition,
                atom_names=projected.heavy_atom_names(),
                bonds=projected.heavy_bonds(),
                formal_charges={
                    atom.atom_name: atom.formal_charge
                    for atom in projected.heavy_atoms()
                },
            ),
            preferred_atom_order=projected.heavy_atom_names(),
            heavy_atom_semantics=heavy_semantics,
            hydrogen_semantics=IdealGeometryHydrogenSemantics(projected),
        )
        if not projected_template.has_complete_heavy_scaffold(residue):
            raise ValueError(
                "glycosidic chemistry requires a complete compatible heavy scaffold"
            )
        for atom in projected.heavy_atoms():
            index = self._structure.constitution.atom_index(
                AtomRef(residue.residue_id, atom.atom_name)
            )
            if self._structure.topology.formal_charge(index) not in (
                None,
                atom.formal_charge,
            ):
                raise ValueError(
                    "current charge disagrees with selected pyranose chemistry"
                )
        observation = self._structure.provenance.ingress.observation
        if observation is not None:
            original = observation.constitution.residue_or_ligand(residue.residue_id)
            excluded = set(component.heavy_atom_names()) - set(
                projected.heavy_atom_names()
            )
            if original is not None and excluded.intersection(
                original.atom_site_names()
            ):
                raise ValueError(
                    "original leaving atoms cannot be discarded by glycosidic binding"
                )
            for atom in projected.heavy_atoms():
                ref = AtomRef(residue.residue_id, atom.atom_name)
                original_index = observation.constitution.resolve_atom_index(ref)
                if original_index is not None and observation.topology.formal_charge(
                    original_index
                ) not in (None, atom.formal_charge):
                    raise ValueError(
                        "original charge disagrees with selected pyranose chemistry"
                    )
        return projected_template, donor

    def _require_asparagine_amide(
        self, residue: ResidueSite, template: ResidueTemplate
    ) -> None:
        amide_names = {"CG", "OD1", "ND2"}
        expected_bonds = {
            frozenset(("CB", "CG")): 1,
            frozenset(("CG", "OD1")): 2,
            frozenset(("CG", "ND2")): 1,
        }
        amide_bonds = tuple(
            bond
            for bond in template.definition.bonds
            if amide_names.intersection((bond.atom_name_1, bond.atom_name_2))
        )
        if {
            frozenset((bond.atom_name_1, bond.atom_name_2)) for bond in amide_bonds
        } != expected_bonds.keys() or any(
            bond.aromatic
            or bond.order
            != expected_bonds[frozenset((bond.atom_name_1, bond.atom_name_2))]
            for bond in amide_bonds
        ):
            raise ValueError("glycosylated ASN requires neutral carboxamide chemistry")

        constitution = self._structure.constitution
        topology = self._structure.topology
        bonds = list(
            topology.inter_residue_bonds_for_residue(
                constitution=constitution,
                residue_index=constitution.residue_index(residue.residue_id),
            )
        )
        for name in amide_names:
            if not residue.has_atom_site(name):
                raise ValueError("glycosylated ASN requires a complete amide group")
            first = constitution.atom_index(AtomRef(residue.residue_id, name))
            for atom in residue.atom_sites:
                if atom.is_hydrogen():
                    continue
                second = constitution.atom_index(AtomRef(residue.residue_id, atom.name))
                bond = topology.bond_between(first, second)
                if bond is not None:
                    bonds.append(bond)
        for bond in bonds:
            if bond.relationship_type in _NONCOVALENT:
                continue
            refs = tuple(constitution.atom_ref_at(i) for i in bond.endpoint_pair())
            if not any(
                ref.residue_id == residue.residue_id and ref.atom_name in amide_names
                for ref in refs
            ):
                continue
            if any(
                constitution.atom_site_at(i).is_hydrogen() for i in bond.endpoint_pair()
            ):
                continue
            if refs[0].residue_id != refs[1].residue_id:
                inside = next(
                    ref for ref in refs if ref.residue_id == residue.residue_id
                )
                if inside.atom_name != "ND2":
                    raise ValueError("unsupported external ASN carbonyl attachment")
                continue
            expected = expected_bonds.get(frozenset(ref.atom_name for ref in refs))
            if (
                expected is None
                or bond.relationship_type
                not in (BondRelationshipType.COVALENT, BondRelationshipType.UNKNOWN)
                or bond.order not in (None, expected)
                or bond.aromatic
            ):
                raise ValueError("current ASN graph contradicts carboxamide chemistry")
        for name, element in (("CG", "C"), ("OD1", "O"), ("ND2", "N")):
            atom = residue.atom_site(name)
            index = self._structure.constitution.atom_index(
                AtomRef(residue.residue_id, name)
            )
            if (
                atom.element != element
                or self._structure.topology.formal_charge(index) not in (None, 0)
                or template.definition.formal_charges.get(name, 0) != 0
            ):
                raise ValueError(
                    "source ASN amide disagrees with neutral glycosylation chemistry"
                )

    def _bind_asparagine(
        self, residue: ResidueSite, template: ResidueTemplate
    ) -> ResidueTemplate:
        if not set(template.expected_polymer_heavy_atom_names()).issubset(
            residue.atom_site_names()
        ):
            raise ValueError("glycosylated ASN requires a complete heavy scaffold")
        semantics = template.hydrogen_semantics
        if not isinstance(semantics, HydrogenSemantics):
            raise ValueError("glycosylated ASN requires supported fixed-H semantics")  # noqa: TRY004 - Invalid data values retain their ValueError contract.
        names = tuple(
            name
            for name, parent in semantics.template_hydrogen_anchor_by_name().items()
            if parent == "ND2"
        )
        if len(names) != 2:
            raise ValueError("isolated ASN amide must have two template H")
        excluded = names[1]

        def project_plan(
            plan: tuple[HydrogenOperation, ...] | None,
        ) -> tuple[HydrogenOperation, ...] | None:
            if plan is None:
                return None
            return tuple(
                (retained, method, arguments)
                for outputs, method, arguments in plan
                if (retained := tuple(name for name in outputs if name != excluded))
            )

        return replace(
            template,
            hydrogen_semantics=replace(
                semantics,
                plan_with_backbone=project_plan(semantics.plan_with_backbone),
                plan_without_backbone=project_plan(semantics.plan_without_backbone),
            ),
        )

    def _require_hydrogen_compatibility(
        self,
        residue: ResidueSite,
        isolated: ResidueTemplate,
        projected: ResidueTemplate,
    ) -> None:
        residue_index = self._structure.constitution.residue_index(residue.residue_id)
        named_anchors = PolymerMicrostateSite(
            isolated, PolymerChemicalSite.SIDECHAIN
        ).named_hydrogen_parents(residue)
        bonded_anchors = self._structure.topology.residue_hydrogen_anchor_by_name(
            constitution=self._structure.constitution,
            residue_index=residue_index,
        )
        incident = self._structure.topology.incident_bonds_by_atom()
        current_parents: Counter[str | None] = Counter()
        for atom in residue.atom_sites:
            if not atom.is_hydrogen():
                continue
            parent = bonded_anchors.get(atom.name, named_anchors.get(atom.name))
            if residue.component_id == "ASN" and parent != "ND2":
                continue
            index = self._structure.constitution.atom_index_in_residue(
                residue_index, atom.name
            )
            if self._structure.topology.formal_charge(index) not in (None, 0):
                raise ValueError("current glycosidic H carries a formal charge")
            # A name can supply a missing parent, but cannot override conflicting bonds.
            if atom.name not in bonded_anchors and any(
                bond.relationship_type not in _NONCOVALENT
                for bond in incident.get(index, ())
            ):
                parent = None
            current_parents[parent] += 1

        expected = Counter(
            projected.template_hydrogen_anchor_by_name(
                projected.expected_hydrogen_atom_names()
            ).values()
        )
        if residue.component_id != "ASN":
            object.__setattr__(
                self,
                "hydrogen_inventory_complete",
                not self._removable_hydrogens and current_parents == expected,
            )

        observation = self._structure.provenance.ingress.observation
        if observation is None:
            return
        original = observation.constitution.residue_or_ligand(residue.residue_id)
        if original is None:
            return
        isolated_parents = isolated.template_hydrogen_anchor_by_name(
            isolated.expected_hydrogen_atom_names()
        )
        anchors = dict(isolated_parents)
        if residue.component_id == "ASN":
            anchors.update(
                PolymerMicrostateSite(
                    isolated, PolymerChemicalSite.SIDECHAIN
                ).named_hydrogen_parents(original)
            )
        anchors.update(
            observation.topology.residue_hydrogen_anchor_by_name(
                constitution=observation.constitution,
                residue_index=observation.constitution.residue_index(
                    residue.residue_id
                ),
            )
        )
        observed: Counter[str] = Counter()
        for atom in original.atom_sites:
            if not atom.is_hydrogen():
                continue
            parent = anchors.get(atom.name)
            if parent is None:
                parent = isolated_parents.get(
                    PolymerMicrostateSite.hydrogen_slot_name(atom)
                )
            if parent is None:
                raise ValueError(
                    "original glycosidic H has no supported parent identity"
                )
            if residue.component_id == "ASN" and parent != "ND2":
                continue
            index = observation.constitution.atom_index(
                AtomRef(residue.residue_id, atom.name)
            )
            if observation.topology.formal_charge(index) not in (None, 0):
                raise ValueError("original glycosidic H carries a formal charge")
            observed[parent] += 1
        if any(count > expected[parent] for parent, count in observed.items()):
            raise ValueError("original H exceed the linked glycosidic inventory")

    def _require_sugar_stereo(
        self,
        residue_id: ResidueId,
        roles: PyranoseScaffold,
        donor: AtomRef | None,
        geometry: ResidueGeometry | None = None,
        hydrogen_anchor_by_name: Mapping[str, str] | None = None,
    ) -> None:
        structure = self._structure
        component = roles.component
        for atom in component.heavy_atoms():
            if atom.stereo_config is None:
                continue
            if atom.element != "C" or any(
                bond.order != 1 or bond.aromatic
                for bond in component.bonds
                if atom.atom_name in (bond.atom_name_1, bond.atom_name_2)
            ):
                raise ValueError("unsupported pyranose tetrahedral bond chemistry")
            if atom.ideal_position is None:
                raise ValueError("pyranose stereo requires ideal coordinates")
            names = sorted(component.bonded_atom_names(atom.atom_name))
            neighbors = tuple(component.atom(name) for name in names)
            heavy_names = [
                neighbor.atom_name
                for neighbor in neighbors
                if neighbor is not None and not neighbor.is_hydrogen()
            ]
            if len(heavy_names) not in (3, 4) or len(names) != 4:
                raise ValueError("unsupported pyranose tetrahedral center")
            center = structure.geometry.position(
                structure.constitution.atom_index(AtomRef(residue_id, atom.atom_name))
            ).to_array()
            ideal: list[PlacementVector] = []
            actual: list[PlacementVector] = []
            for name in heavy_names:
                neighbor = component.atom_with_ideal_position(name)
                if neighbor is None:
                    raise ValueError(
                        "pyranose stereo neighbor has no ideal coordinates"
                    )
                ideal.append(np.asarray(neighbor.ideal_position))
                ref = (
                    donor
                    if atom.atom_name == roles.anomeric_carbon
                    and name == roles.exocyclic_oxygen
                    and donor is not None
                    else AtomRef(residue_id, name)
                )
                position = structure.geometry.position(
                    structure.constitution.atom_index(ref)
                ).to_array()
                actual.append(position)
            if len(heavy_names) == 3:
                ideal.append(np.asarray(atom.ideal_position))
                actual.append(center)
            self._require_matching_orientation(ideal, actual, atom.atom_name)
            if geometry is None or hydrogen_anchor_by_name is None:
                continue
            h_names = tuple(
                name
                for name, parent in hydrogen_anchor_by_name.items()
                if parent == atom.atom_name and geometry.has_atom(name)
            )
            if not h_names:
                continue
            ideal_h_atoms = tuple(
                neighbor
                for neighbor in neighbors
                if neighbor is not None and neighbor.is_hydrogen()
            )
            if (
                len(h_names) != 1
                or len(ideal_h_atoms) != 1
                or ideal_h_atoms[0].ideal_position is None
            ):
                raise ValueError("unsupported pyranose stereocenter H inventory")
            self._require_matching_orientation(
                [*ideal[:3], np.asarray(ideal_h_atoms[0].ideal_position)],
                [*actual[:3], geometry.position(h_names[0]).to_array()],
                atom.atom_name,
            )

    @staticmethod
    def _require_matching_orientation(
        ideal: list[PlacementVector], actual: list[PlacementVector], center_name: str
    ) -> None:
        volumes = []
        for points in (ideal, actual):
            vertices = np.asarray(points)
            vectors = vertices[:3] - vertices[3]
            lengths = np.linalg.norm(vectors, axis=1)
            shortest = float(lengths.min())
            if (
                not np.isfinite(lengths).all()
                or shortest <= PLACEMENT_VECTOR_NORM_EPSILON
            ):
                raise ValueError("degenerate pyranose stereo geometry")
            units = vectors / lengths[:, None]
            volume = float(np.dot(units[0], np.cross(units[1], units[2])))
            # Subtraction inherits the precision of the stored coordinates; normalizing
            # short bonds amplifies that uncertainty in the dimensionless volume.
            scale = max(1.0, float(np.abs(vertices).max()) / shortest)
            if not isfinite(volume) or abs(volume) <= 16 * np.finfo(float).eps * scale:
                raise ValueError("degenerate pyranose stereo geometry")
            volumes.append(volume)
        if (volumes[0] > 0) != (volumes[1] > 0):
            raise ValueError(f"coordinate pyranose stereo disagrees at {center_name}")

    def excess_generated_hydrogen_names(self) -> tuple[str, ...]:
        """Identify non-source H on hydroxyl valences occupied by current links.

        Returns
        -------
        tuple[str, ...]
            H names a transformer may remove before regeneration. Original atom
            identities and charged H are never discarded by this projection.

        """
        return self._removable_hydrogens

    def require_hydrogen_stereochemistry(
        self, geometry: ResidueGeometry, hydrogen_anchor_by_name: Mapping[str, str]
    ) -> None:
        """Check a proposed H geometry before a transformer publishes it.

        Parameters
        ----------
        geometry : ResidueGeometry
            Candidate local H coordinates on the unchanged heavy scaffold.
        hydrogen_anchor_by_name : Mapping[str, str]
            Admitted candidate H/D/T identities and their actual heavy parents.

        Raises
        ------
        ValueError
            A present template stereocenter H reverses the mapped tetrahedron.
        """
        if self._pyranose is not None:
            self._require_sugar_stereo(
                self._residue_id,
                self._pyranose,
                self._donor_partner,
                geometry,
                hydrogen_anchor_by_name,
            )
