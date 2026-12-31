"""Place H from a selected site graph, without letting the backend select chemistry."""

from collections import Counter, defaultdict
from math import isfinite
from typing import TYPE_CHECKING

try:
    from rdkit import Chem
except ImportError:  # pragma: no cover - tested through the unavailable boundary
    Chem = None

from protrepair.chemistry.microstate.catalog import PeptideLinkage, PolymerChemicalSite
from protrepair.chemistry.microstate.context import (
    AminoAcidMicrostateContext,
)
from protrepair.chemistry.microstate.graph import MicrostateGraph
from protrepair.chemistry.microstate.polymer import PolymerMicrostateSite
from protrepair.chemistry.microstate.resolution import (
    AppliedMicrostateChoice,
    MicrostateConstraints,
    MicrostateSelectionBasis,
)
from protrepair.errors import RdkitUnavailableError
from protrepair.geometry import GeometryPlacementError, Vec3
from protrepair.structure.constitution import ResidueRole
from protrepair.structure.geometry import AtomGeometry
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.observation import StructureObservation
from protrepair.transformer.polymer_microstate import (
    AminoAcidMicrostatePatch,
    MicrostateHydrogenPlacement,
    PolymerMicrostatePatch,
)

if TYPE_CHECKING:
    from rdkit.Chem.rdchem import Conformer, Mol


def place_polymer_microstate_hydrogens(
    context: AminoAcidMicrostateContext,
    residue_id: ResidueId,
    site: PolymerMicrostateSite,
    *,
    override: MicrostateConstraints | None = None,
    preferences: tuple[MicrostateConstraints, ...] = (),
    rebuild_existing: bool = False,
    retain_applied_choice: bool = True,
) -> PolymerMicrostatePatch:
    """Construct a complete atomic patch with graph-constrained H coordinates.

    Parameters
    ----------
    context : AminoAcidMicrostateContext
        Immutable snapshot, original observations and applied chemical choices.
    residue_id : ResidueId
        Polymer residue to prepare.
    site : PolymerMicrostateSite
        Supported site with established linkage or a marked terminal assumption.
    override : MicrostateConstraints or None
        Explicit chemical request; otherwise a compatible applied choice survives.
    preferences : tuple[MicrostateConstraints, ...]
        Source-compatible preparation preferences, not coordinate instructions.
    rebuild_existing : bool
        Regenerate selected H coordinates, including original H whose heavy anchors
        have moved. False preserves current H coordinates and reuses absent
        H positions only while their attachment frame is unchanged. Explicit
        site requests retain their own input-coordinate checks.
    retain_applied_choice : bool
        Preserve a previous choice at its original authority. False
        reapplies original evidence and preparation preferences instead.

    Returns
    -------
    PolymerMicrostatePatch
        Snapshot-bound, complete H/charge/bond update. The caller applies it with
        other disjoint sites; no partly changed structure escapes this operation.

    Raises
    ------
    TypeError
        Coordinate rebuilding is not a boolean.
    ValueError
        Chemistry, identities or current boundaries are unresolved/unsupported.
    GeometryPlacementError
        Native placement fails or produces invalid H vectors.
    RdkitUnavailableError
        Required RDKit installation is unavailable for coordinate generation.

    Notes
    -----
    The native molecule is a coordinate stencil, not an FF molecule or a new
    chemical authority. Only selected site H coordinates are copied back. Other
    standard heavy atoms provide anchors with template valence, and an actual
    peptide partner supplies the carbonyl needed for planar amide N placement.
    No minimization, pKa prediction or clash-free pose is promised here.
    """
    constitution = context.source.constitution
    index = constitution.residue_index(residue_id)
    if constitution.role_at(index) is not ResidueRole.POLYMER:
        raise ValueError("polymer microstate placement requires a polymer residue")
    placements, applied, repositioned = _place_site_hydrogens(
        context,
        residue_id,
        site,
        override,
        preferences,
        rebuild_existing,
        retain_applied_choice,
    )
    return PolymerMicrostatePatch(
        context.source,
        residue_id,
        site,
        placements,
        reposition_hydrogens=repositioned,
        override=override,
        applied_choice=applied,
        preferences=preferences,
        context=context,
    )


def place_amino_acid_microstate_hydrogens(
    context: AminoAcidMicrostateContext,
    residue_id: ResidueId,
    site: PolymerMicrostateSite,
    *,
    override: MicrostateConstraints | None = None,
    preferences: tuple[MicrostateConstraints, ...] = (),
    rebuild_existing: bool = False,
    retain_applied_choice: bool = True,
) -> AminoAcidMicrostatePatch:
    """Place an admitted amino-acid site without changing its heavy atoms.

    Parameters
    ----------
    context : AminoAcidMicrostateContext
        Snapshot-bound source, current chemistry and admission rules.
    residue_id : ResidueId
        Occurrence admitted by the context.
    site : PolymerMicrostateSite
        Coupled chemistry and established linkage.
    override : MicrostateConstraints or None
        Explicit replacement constraints.
    preferences : tuple[MicrostateConstraints, ...]
        Ordered source-compatible choices shared with observation.
    rebuild_existing : bool
        Regenerate selected H coordinates while preserving identities and scalars.
    retain_applied_choice : bool
        Retain compatible prior selections at their original authority.

    Returns
    -------
    AminoAcidMicrostatePatch
        Complete snapshot-bound site update, not yet applied.

    Raises
    ------
    TypeError
        Coordinate rebuilding is not a boolean.
    ValueError
        Chemistry, H identities or current boundaries cannot be admitted.
    GeometryPlacementError
        Native placement fails or returns invalid coordinates.
    RdkitUnavailableError
        Required RDKit installation is unavailable.
    """
    placements, applied, repositioned = _place_site_hydrogens(
        context,
        residue_id,
        site,
        override,
        preferences,
        rebuild_existing,
        retain_applied_choice,
    )
    return AminoAcidMicrostatePatch(
        context.source,
        residue_id,
        site,
        placements,
        reposition_hydrogens=repositioned,
        override=override,
        applied_choice=applied,
        preferences=preferences,
        context=context,
    )


def _place_site_hydrogens(
    context: AminoAcidMicrostateContext,
    residue_id: ResidueId,
    site: PolymerMicrostateSite,
    override: MicrostateConstraints | None,
    preferences: tuple[MicrostateConstraints, ...],
    rebuild_existing: bool,
    retain_applied_choice: bool,
) -> tuple[
    tuple[MicrostateHydrogenPlacement, ...],
    AppliedMicrostateChoice | None,
    frozenset[str],
]:
    if type(rebuild_existing) is not bool:
        raise TypeError("microstate coordinate rebuilding must be a boolean")
    resolution = context.resolve(
        residue_id,
        site,
        override=override,
        preferences=preferences,
        retain_applied_choice=retain_applied_choice,
    )
    graph = resolution.graph
    if graph is None:
        raise ValueError(
            f"cannot place {resolution.status.value} polymer chemistry: "
            f"{'; '.join(resolution.details)}"
        )
    identities = context.hydrogen_atom_sites(residue_id, site, resolution)
    preserved = {
        atom.name: geometry
        for atom, _parent in identities
        if not rebuild_existing
        for geometry in (_existing_geometry(context, AtomRef(residue_id, atom.name)),)
        if geometry is not None
    }
    placements = tuple(
        MicrostateHydrogenPlacement(atom, parent, preserved[atom.name])
        for atom, parent in identities
        if atom.name in preserved
    )
    missing = [
        (atom, parent) for atom, parent in identities if atom.name not in preserved
    ]
    observed = {h.hydrogen.atom_name for h in resolution.observed_hydrogens}
    requested = resolution.basis is MicrostateSelectionBasis.REQUESTED
    if missing and observed and (requested or not rebuild_existing):
        observation = context.site_observation(residue_id, site)
        assert observation is not None
        # An absent isotope can retain its identity without retaining its XYZ.
        restorable = {
            atom.name
            for atom, parent in missing
            if atom.name in observed
            and (
                requested
                or _unchanged_attachment_frame(
                    context, observation, site, AtomRef(residue_id, parent)
                )
            )
        }
        placements += tuple(
            MicrostateHydrogenPlacement(
                atom,
                parent,
                observation.geometry.atom_geometry(
                    observation.constitution.atom_index(AtomRef(residue_id, atom.name))
                ),
            )
            for atom, parent in missing
            if atom.name in restorable
        )
        missing = [
            (atom, parent) for atom, parent in missing if atom.name not in restorable
        ]
    if missing:
        if Chem is None:
            raise RdkitUnavailableError(
                "polymer microstate placement requires an operational "
                "RDKit installation"
            )
        try:
            molecule, indices = _coordinate_stencil(
                context, residue_id, site, graph, placements
            )
            hydrogenated = Chem.AddHs(
                molecule,
                explicitOnly=True,
                addCoords=True,
                onlyOnAtoms=[indices[atom.name] for atom in graph.atoms],
            )
        except (ValueError, RuntimeError) as error:
            raise GeometryPlacementError(
                f"microstate H placement failed: {error}"
            ) from error
        coordinates = _new_hydrogen_coordinates(molecule, hydrogenated, indices, graph)
        generated = []
        for atom, parent in missing:
            position = coordinates[parent].pop(0)
            generated.append(
                MicrostateHydrogenPlacement(
                    atom,
                    parent,
                    AtomGeometry.unmeasured(position),
                    generated_position=True,
                )
            )
        placements += tuple(generated)

    applied = (
        AppliedMicrostateChoice(
            residue_id, site.template.component_id, graph, resolution.basis
        )
        if resolution.basis
        not in (MicrostateSelectionBasis.EVIDENCE, MicrostateSelectionBasis.REQUESTED)
        else None
    )
    repositioned = (
        frozenset(atom.name for atom, _ in identities)
        if rebuild_existing
        else frozenset(atom.name for atom, _ in missing if atom.name in observed)
    )
    return placements, applied, repositioned


def _unchanged_attachment_frame(
    context: AminoAcidMicrostateContext,
    observation: StructureObservation,
    site: PolymerMicrostateSite,
    parent: AtomRef,
) -> bool:
    """Compare the parent and its heavy neighbors, even on bond-free input."""
    source = context.source
    frame = {parent, *context.covalent_neighbors(parent)}
    frame.update(
        AtomRef(parent.residue_id, name)
        for name in site.template.definition.bonded_atom_names(parent.atom_name)
    )
    for ref in frame:
        current = source.constitution.resolve_atom_index(ref)
        original = observation.constitution.resolve_atom_index(ref)
        if current is None:
            if (
                original is not None
                and not observation.constitution.atom_site_at(original).is_hydrogen()
            ):
                return False
            continue
        atom = source.constitution.atom_site_at(current)
        if atom.is_hydrogen():
            continue
        if (
            original is None
            or observation.constitution.atom_site_at(original) != atom
            or observation.geometry.atom_geometry(original).position_basis
            != source.geometry.atom_geometry(current).position_basis
            or observation.geometry.position(original)
            != source.geometry.position(current)
        ):
            return False
    return True


def _existing_geometry(
    context: AminoAcidMicrostateContext, atom_ref: AtomRef
) -> AtomGeometry | None:
    source = context.source
    index = source.constitution.resolve_atom_index(atom_ref)
    return None if index is None else source.geometry.atom_geometry(index)


def _coordinate_stencil(
    context: AminoAcidMicrostateContext,
    residue_id: ResidueId,
    site: PolymerMicrostateSite,
    graph: MicrostateGraph,
    preserved: tuple[MicrostateHydrogenPlacement, ...],
) -> tuple["Mol", dict[str, int]]:
    assert Chem is not None
    source = context.source
    residue = source.constitution.residue_site_at(
        source.constitution.residue_index(residue_id)
    )
    selected = {atom.name: atom for atom in graph.atoms}
    counts = Counter(entry.parent_name for entry in preserved)
    molecule = Chem.RWMol()
    indices: dict[str, int] = {}
    positions: list[Vec3] = []
    for atom in sorted(residue.atom_sites, key=lambda entry: entry.name):
        if atom.is_hydrogen():
            continue
        native = Chem.Atom(atom.element.title())
        if atom.name in selected:
            target = selected[atom.name]
            native.SetFormalCharge(target.charge)
            native.SetNoImplicit(True)
            native.SetNumExplicitHs(target.hydrogens - counts[atom.name])
        indices[atom.name] = molecule.AddAtom(native)
        geometry = _existing_geometry(context, AtomRef(residue_id, atom.name))
        assert geometry is not None
        positions.append(geometry.position)

    bonds = {
        tuple(sorted((bond.atom_name_1, bond.atom_name_2))): bond.order
        for bond in site.template.definition.bonds
        if bond.atom_name_1 in indices and bond.atom_name_2 in indices
    }
    bonds.update(
        {
            tuple(sorted((bond.atom_name_1, bond.atom_name_2))): bond.order
            for bond in graph.bonds
        }
    )
    for (first, second), order in bonds.items():
        molecule.AddBond(
            indices[first],
            indices[second],
            Chem.BondType.SINGLE if order == 1 else Chem.BondType.DOUBLE,
        )

    if (
        site.kind is not PolymerChemicalSite.SIDECHAIN
        and site.linkage is PeptideLinkage.LINKED
    ):
        parent = "N" if site.kind is PolymerChemicalSite.BACKBONE_N else "C"
        external = [
            ref
            for ref in context.covalent_neighbors(AtomRef(residue_id, parent))
            if ref.residue_id != residue_id
        ]
        if len(external) != 1:
            raise ValueError(
                "linked microstate placement requires one actual peptide partner"
            )
        partner = external[0]
        partner_index = molecule.AddAtom(Chem.Atom(partner.atom_name))
        geometry = _existing_geometry(context, partner)
        assert geometry is not None
        positions.append(geometry.position)
        molecule.AddBond(indices[parent], partner_index, Chem.BondType.SINGLE)
        if parent == "N":
            oxygen = AtomRef(partner.residue_id, "O")
            oxygen_index = source.constitution.resolve_atom_index(oxygen)
            if (
                oxygen_index is None
                or source.constitution.atom_site_at(oxygen_index).element != "O"
                or oxygen not in context.covalent_neighbors(partner, order=2)
            ):
                raise ValueError(
                    "amide H placement requires the actual partner C=O anchor"
                )
            native_oxygen = molecule.AddAtom(Chem.Atom("O"))
            positions.append(source.geometry.position(oxygen_index))
            molecule.AddBond(partner_index, native_oxygen, Chem.BondType.DOUBLE)

    for entry in preserved:
        native = Chem.Atom("H")
        if entry.atom.element in {"D", "T"}:
            native.SetIsotope(2 if entry.atom.element == "D" else 3)
        index = molecule.AddAtom(native)
        positions.append(entry.geometry.position)
        molecule.AddBond(indices[entry.parent_name], index, Chem.BondType.SINGLE)
    conformer = Chem.Conformer(molecule.GetNumAtoms())
    conformer.Set3D(True)
    for index, position in enumerate(positions):
        conformer.SetAtomPosition(index, tuple(position))
    molecule.AddConformer(conformer, assignId=True)
    result = molecule.GetMol()
    Chem.SanitizeMol(result)
    for atom in graph.atoms:
        native = result.GetAtomWithIdx(indices[atom.name])
        if (
            native.GetTotalNumHs(includeNeighbors=True) != atom.hydrogens
            or native.GetFormalCharge() != atom.charge
            or native.GetNumRadicalElectrons()
        ):
            raise ValueError(
                "native placement stencil changed selected microstate chemistry"
            )
    return result, indices


def _conformer_position(conformer: "Conformer", index: int) -> Vec3:
    # Iterating over an RDKit Point3D is expensive for every fixed anchor.
    point = conformer.GetAtomPosition(index)
    return Vec3(point.x, point.y, point.z)


def _new_hydrogen_coordinates(
    original: "Mol",
    hydrogenated: "Mol",
    indices: dict[str, int],
    graph: MicrostateGraph,
) -> dict[str, list[Vec3]]:
    conformer = hydrogenated.GetConformer()
    original_conformer = original.GetConformer()
    if any(
        _conformer_position(conformer, index)
        != _conformer_position(original_conformer, index)
        for index in range(original.GetNumAtoms())
    ):
        raise GeometryPlacementError(
            "native H placement moved a fixed coordinate anchor"
        )
    coordinates: dict[str, list[Vec3]] = defaultdict(list)
    parents = {indices[atom.name]: atom for atom in graph.atoms}
    for index, atom in parents.items():
        native = hydrogenated.GetAtomWithIdx(index)
        neighbors = [
            neighbor
            for neighbor in native.GetNeighbors()
            if neighbor.GetAtomicNum() == 1
        ]
        if (
            len(neighbors) != atom.hydrogens
            or native.GetFormalCharge() != atom.charge
            or native.GetNumRadicalElectrons()
        ):
            raise GeometryPlacementError(
                "native H placement changed selected microstate chemistry"
            )
        parent_position = _conformer_position(conformer, index)
        for neighbor in neighbors:
            if neighbor.GetIdx() < original.GetNumAtoms():
                continue
            position = _conformer_position(conformer, neighbor.GetIdx())
            distance = position.distance_to(parent_position)
            if (
                not all(isfinite(value) for value in position)
                or not isfinite(distance)
                or distance <= 0
            ):
                raise GeometryPlacementError(
                    "native H placement produced an invalid bond vector"
                )
            coordinates[atom.name].append(position)
    return coordinates
