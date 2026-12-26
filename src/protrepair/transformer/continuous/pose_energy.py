"""Single-point comparisons on the current, chemically closed local model."""

from math import isfinite

from protrepair.errors import RefinementError
from protrepair.geometry import Vec3
from protrepair.scope import AtomSetScope
from protrepair.state.chemistry_observation import StructureChemistryObservation
from protrepair.structure.labels import AtomRef
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.transformer.atom_input import AtomInput, AtomInputBasis
from protrepair.transformer.continuous import rdkit
from protrepair.transformer.continuous.domain import ContinuousRelaxationProblem
from protrepair.transformer.continuous.peptide_boundary import PeptideBoundaryPlan
from protrepair.transformer.continuous.peptide_caps import PeptideCapTransformer
from protrepair.transformer.continuous.readiness import (
    derive_atom_scope_continuous_relaxation_facts,
    require_atom_scope_continuous_relaxation_execution,
)
from protrepair.transformer.continuous.settings import (
    ContinuousRelaxationProfile,
    ContinuousRelaxationSettings,
)


def local_mmff_energies(
    observation: StructureChemistryObservation,
    atoms: tuple[AtomRef, ...],
    poses: tuple[tuple[Vec3, ...], ...],
) -> tuple[float, ...]:
    """Evaluate alternatives without relaxing the structure or changing the model.

    Parameters
    ----------
    observation : StructureChemistryObservation
        Current assembly and chemistry defining the spatial shell and fixed coordinates.
    atoms : tuple of AtomRef
        Distinct atoms whose positions vary.
    poses : tuple of tuples of Vec3
        Coordinates in the order of atoms, in angstroms.

    Returns
    -------
    tuple of float
        MMFF94s energies in kcal/mol, comparable only within this call.

    Raises
    ------
    RefinementError
        The local model is unsupported or a score is unavailable.
    ValueError
        Atom identities are repeated or a pose has the wrong size.
    """
    if (
        not atoms
        or len(set(atoms)) != len(atoms)
        or any(len(p) != len(atoms) for p in poses)
    ):
        raise ValueError("each pose requires one position per distinct atom")
    if rdkit.Chem is None or rdkit.rdForceFieldHelpers is None:
        raise RefinementError("RDKit MMFF is unavailable")

    structure = observation.context_structure
    component_library = observation.component_library
    retained_selections = observation.retained_non_polymer_chemistry_evidence
    fallback = observation.allow_retained_non_polymer_rdkit_fallback
    snapshot = ProteinStructureSnapshot.from_structure(structure)
    scope = AtomSetScope(atoms)
    settings = ContinuousRelaxationSettings(
        profile=ContinuousRelaxationProfile.RDKIT_MMFF
    )
    facts = derive_atom_scope_continuous_relaxation_facts(
        snapshot,
        scope,
        component_library=component_library,
        context_radius_angstrom=settings.context_radius_angstrom,
        retained_non_polymer_chemistry_evidence=retained_selections,
        allow_retained_non_polymer_rdkit_fallback=fallback,
        chemistry_observation=observation,
    )
    require_atom_scope_continuous_relaxation_execution(facts)
    indices = tuple(structure.constitution.atom_index(ref) for ref in atoms)
    source = ContinuousRelaxationProblem.from_inputs(
        snapshot,
        AtomInput(indices, AtomInputBasis.ATOMWISE, scope),
        spec=settings,
        component_library=component_library,
        retained_non_polymer_chemistry_evidence=retained_selections,
        allow_retained_non_polymer_rdkit_fallback=fallback,
    )
    cuts = PeptideBoundaryPlan.from_region(
        source.region, source.bonds, component_library
    )
    capped = PeptideCapTransformer().transform(source, cuts)
    molecule, index = rdkit.build_rdkit_molecule(capped.problem)
    if any(
        atom.GetNumRadicalElectrons() or atom.GetNumImplicitHs()
        for atom in molecule.GetAtoms()
    ):
        raise RefinementError(
            "local energy comparison requires a closed, explicit-H graph"
        )

    field = rdkit.build_mmff_force_field(molecule)
    offsets = tuple(3 * index[i] for i in indices)
    coordinates = molecule.GetConformer().GetPositions().ravel().tolist()
    energies: list[float] = []
    try:
        field.Initialize()
        for pose in poses:
            for offset, xyz in zip(offsets, pose, strict=True):
                coordinates[offset : offset + 3] = tuple(xyz)
            energies.append(field.CalcEnergy(coordinates))
    except (RuntimeError, ValueError) as error:
        raise RefinementError(
            "RDKit could not score the complete comparison"
        ) from error

    if not all(map(isfinite, energies)):
        raise RefinementError("nonfinite local MMFF energy")
    return tuple(energies)
