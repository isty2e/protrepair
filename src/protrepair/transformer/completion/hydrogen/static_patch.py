"""Static hydrogen-patch construction over declarative residue semantics."""

from collections.abc import Mapping
from dataclasses import replace

from protrepair.chemistry import HydrogenSemantics, RotatableHydrogenKind
from protrepair.chemistry.hydrogen_plans import DISULFIDE_CYSTEINE_PLAN
from protrepair.geometry import (
    InternalCoordinateFrame,
    PlanarCenter,
    TetrahedralCenter,
    Vec3,
)
from protrepair.transformer.completion.hydrogen.domain import HydrogenResidueSite
from protrepair.transformer.completion.hydrogen.geometry import (
    cysteine_thiol,
    serine_hydroxyl,
    threonine_hydroxyl,
    tyrosine_hydroxyl,
)
from protrepair.transformer.completion.hydrogen.rotatable import (
    rotatable_hydrogen_placement_spec,
)
from protrepair.transformer.completion.hydrogen.scoring import (
    RotatableHydrogenSearch,
)
from protrepair.transformer.completion.shared.patch import OrderedAtomPatch

CoordinateBlock = list[Vec3]


def generate_hydrogen_patch(
    *,
    site: HydrogenResidueSite,
    patch: OrderedAtomPatch,
    semantics: HydrogenSemantics,
    selected_hydrogen_names: frozenset[str] | None = None,
) -> OrderedAtomPatch:
    """Place fixed-template H without selecting polymer microstates.

    Parameters
    ----------
    site : HydrogenResidueSite
        Residue and environment used by rotatable H placement.
    patch : OrderedAtomPatch
        Heavy coordinates to extend.
    semantics : HydrogenSemantics
        Static placement program or rotatable-group semantics.
    selected_hydrogen_names : frozenset[str] or None
        Static-program H names to evaluate; None evaluates the whole program.
        CYS omits thiol placement when HG is not selected. Other rotatable groups
        use their own fixed inventory.

    Returns
    -------
    OrderedAtomPatch
        Extended coordinates; chemistry and topology are applied by the caller.

    Raises
    ------
    ValueError
        Static semantics have no placement plan.
    KeyError
        A selected operation lacks a required anchor.
    GeometryPlacementError
        Required geometry is degenerate or non-finite.
    """

    seed, rotor = generate_hydrogen_seed(
        patch=patch,
        semantics=semantics,
        is_disulfide_bonded=site.is_disulfide_bonded(),
        selected_hydrogen_names=selected_hydrogen_names,
    )
    if rotor is None:
        return seed
    name, search = rotor
    position = search.optimized_coordinate(site.rotatable_environment)
    return OrderedAtomPatch(
        tuple(
            replace(atom, position=position) if atom.atom_name == name else atom
            for atom in seed.placements
        )
    )


def generate_hydrogen_seed(
    *,
    patch: OrderedAtomPatch,
    semantics: HydrogenSemantics,
    is_disulfide_bonded: bool,
    selected_hydrogen_names: frozenset[str] | None,
) -> tuple[OrderedAtomPatch, tuple[str, RotatableHydrogenSearch] | None]:
    """Build a patch and its optional torsion scan before selecting obstacles.

    Parameters
    ----------
    patch : OrderedAtomPatch
        Heavy coordinates to extend.
    semantics : HydrogenSemantics
        Component placement program.
    is_disulfide_bonded : bool
        Suppress the cysteine thiol at a disulfide.
    selected_hydrogen_names : frozenset[str] or None
        Static program selection, or the whole program.

    Returns
    -------
    tuple
        The seed patch and, for a rotatable H, its template name and scan.

    Raises
    ------
    KeyError
        A selected operation lacks a required anchor.
    ValueError
        The placement plan or torsion is invalid.
    GeometryPlacementError
        Required geometry is degenerate or non-finite.
    """
    sidechain_atom_names: list[str]
    sidechain_coordinates: CoordinateBlock

    if semantics.rotatable_kind is RotatableHydrogenKind.CYS:
        sidechain_atom_names, sidechain_coordinates = cysteine_sidechain_hydrogens(
            patch=patch,
            is_disulfide_bonded=is_disulfide_bonded,
            selected_hydrogen_names=selected_hydrogen_names,
        )
    elif semantics.rotatable_kind is RotatableHydrogenKind.SER:
        sidechain_atom_names, sidechain_coordinates = serine_sidechain_hydrogens(
            patch=patch
        )
    elif semantics.rotatable_kind is RotatableHydrogenKind.THR:
        sidechain_atom_names, sidechain_coordinates = threonine_sidechain_hydrogens(
            patch=patch
        )
    elif semantics.rotatable_kind is RotatableHydrogenKind.TYR:
        sidechain_atom_names, sidechain_coordinates = tyrosine_sidechain_hydrogens(
            patch=patch
        )
    else:
        sidechain_atom_names, sidechain_coordinates = standard_sidechain_hydrogens(
            patch=patch,
            semantics=semantics,
            selected_hydrogen_names=selected_hydrogen_names,
        )

    seed = patch.append_atoms(sidechain_atom_names, sidechain_coordinates)
    spec = rotatable_hydrogen_placement_spec(semantics)
    if spec is None or spec.hydrogen_atom_name not in sidechain_atom_names:
        return seed, None
    search = spec.search(
        outer_anchor=patch.position(spec.outer_anchor_atom_name),
        inner_anchor=patch.position(spec.inner_anchor_atom_name),
        donor=patch.position(spec.donor_atom_name),
        hydrogen=sidechain_coordinates[
            sidechain_atom_names.index(spec.hydrogen_atom_name)
        ],
    )
    return seed, (spec.hydrogen_atom_name, search)


def standard_sidechain_hydrogens(
    *,
    patch: OrderedAtomPatch,
    semantics: HydrogenSemantics,
    selected_hydrogen_names: frozenset[str] | None = None,
) -> tuple[list[str], CoordinateBlock]:
    """Evaluate selected operations in a static H placement program.

    Parameters
    ----------
    patch : OrderedAtomPatch
        Heavy coordinates used as anchors.
    semantics : HydrogenSemantics
        Component placement program.
    selected_hydrogen_names : frozenset[str] or None
        Evaluate operations producing at least one selected name. None selects all;
        a selected multi-output operation still returns all its outputs.

    Returns
    -------
    tuple[list[str], CoordinateBlock]
        Generated names and matching coordinates in program order.

    Raises
    ------
    ValueError
        No static program is available.
    KeyError
        A selected operation lacks an anchor.
    GeometryPlacementError
        Selected anchor geometry is invalid.
    """

    # Polymer backbone H belongs to microstate preparation.
    plan = semantics.static_plan(include_backbone_hydrogen=False)
    if plan is None:
        raise ValueError("static hydrogen semantics require a plan")

    atom_coordinates = patch.position_map()
    sidechain_atom_names: list[str] = []
    sidechain_coordinates: CoordinateBlock = []
    for output_names, method_name, arguments in plan:
        if (
            selected_hydrogen_names is not None
            and not selected_hydrogen_names.intersection(output_names)
        ):
            continue
        coordinates = HydrogenSemantics.evaluate_operation(
            method_name,
            arguments,
            atom_coordinates=atom_coordinates,
        )
        sidechain_atom_names.extend(output_names)
        sidechain_coordinates.extend(coordinates)

    return sidechain_atom_names, sidechain_coordinates


def cysteine_sidechain_hydrogens(
    *,
    patch: OrderedAtomPatch,
    is_disulfide_bonded: bool,
    selected_hydrogen_names: frozenset[str] | None = None,
) -> tuple[list[str], CoordinateBlock]:
    """Return ordered sidechain hydrogens for a cysteine residue."""

    atom_coordinates = patch.position_map()
    if is_disulfide_bonded or (
        selected_hydrogen_names is not None and "HG" not in selected_hydrogen_names
    ):
        return evaluate_plan(DISULFIDE_CYSTEINE_PLAN, atom_coordinates)

    hydrogen = cysteine_thiol(
        atom_coordinates["SG"],
        atom_coordinates["CB"],
        atom_coordinates["CA"],
    )
    return ["HA", "HB1", "HB2", "HG"], [
        TetrahedralCenter(
            atom_coordinates["CB"],
            atom_coordinates["N"],
            atom_coordinates["CA"],
        ).remaining(),
        *TetrahedralCenter(
            atom_coordinates["CA"],
            atom_coordinates["SG"],
            atom_coordinates["CB"],
        ).pair(),
        hydrogen,
    ]


def serine_sidechain_hydrogens(
    *,
    patch: OrderedAtomPatch,
) -> tuple[list[str], CoordinateBlock]:
    """Return ordered sidechain hydrogens for serine."""

    atom_coordinates = patch.position_map()
    initial_hydrogen = serine_hydroxyl(
        atom_coordinates["OG"],
        atom_coordinates["CB"],
        atom_coordinates["CA"],
    )
    hb1, hb2 = TetrahedralCenter(
        atom_coordinates["CA"],
        atom_coordinates["OG"],
        atom_coordinates["CB"],
    ).pair()
    return ["HA", "HB1", "HB2", "HG"], [
        TetrahedralCenter(
            atom_coordinates["CB"],
            atom_coordinates["N"],
            atom_coordinates["CA"],
        ).remaining(),
        hb1,
        hb2,
        initial_hydrogen,
    ]


def threonine_sidechain_hydrogens(
    *,
    patch: OrderedAtomPatch,
) -> tuple[list[str], CoordinateBlock]:
    """Return ordered sidechain hydrogens for threonine."""

    atom_coordinates = patch.position_map()
    initial_hydrogen = threonine_hydroxyl(
        atom_coordinates["OG1"],
        atom_coordinates["CB"],
        atom_coordinates["CG2"],
    )
    return ["HG1", "HA", "HB", "1HG2", "2HG2", "3HG2"], [
        initial_hydrogen,
        TetrahedralCenter(
            atom_coordinates["CB"],
            atom_coordinates["N"],
            atom_coordinates["CA"],
        ).remaining(),
        TetrahedralCenter(
            atom_coordinates["CA"],
            atom_coordinates["OG1"],
            atom_coordinates["CB"],
        ).remaining(),
        InternalCoordinateFrame(
            atom_coordinates["OG1"],
            atom_coordinates["CB"],
            atom_coordinates["CG2"],
        ).place(
            bond_length=1.09,
            bond_angle_degrees=109.4,
            dihedral_degrees=60.5,
        ),
        InternalCoordinateFrame(
            atom_coordinates["OG1"],
            atom_coordinates["CB"],
            atom_coordinates["CG2"],
        ).place(
            bond_length=1.09,
            bond_angle_degrees=109.5,
            dihedral_degrees=-179.5,
        ),
        InternalCoordinateFrame(
            atom_coordinates["OG1"],
            atom_coordinates["CB"],
            atom_coordinates["CG2"],
        ).place(
            bond_length=1.09,
            bond_angle_degrees=109.5,
            dihedral_degrees=-59.5,
        ),
    ]


def tyrosine_sidechain_hydrogens(
    *,
    patch: OrderedAtomPatch,
) -> tuple[list[str], CoordinateBlock]:
    """Return ordered sidechain hydrogens for tyrosine."""

    atom_coordinates = patch.position_map()
    initial_hydrogen = tyrosine_hydroxyl(
        atom_coordinates["OH"],
        atom_coordinates["CZ"],
        atom_coordinates["CE2"],
    )
    hb1, hb2 = TetrahedralCenter(
        atom_coordinates["CA"],
        atom_coordinates["CG"],
        atom_coordinates["CB"],
    ).pair()
    return ["HA", "HB1", "HB2", "HD1", "HD2", "HE1", "HE2", "HH"], [
        TetrahedralCenter(
            atom_coordinates["CB"],
            atom_coordinates["N"],
            atom_coordinates["CA"],
        ).remaining(),
        hb1,
        hb2,
        PlanarCenter(
            atom_coordinates["CG"],
            atom_coordinates["CD1"],
            atom_coordinates["CE1"],
        ).projected(
            bond_length=1.08,
        ),
        PlanarCenter(
            atom_coordinates["CE2"],
            atom_coordinates["CD2"],
            atom_coordinates["CG"],
        ).projected(
            bond_length=1.08,
        ),
        PlanarCenter(
            atom_coordinates["CZ"],
            atom_coordinates["CE1"],
            atom_coordinates["CD1"],
        ).projected(
            bond_length=1.08,
        ),
        PlanarCenter(
            atom_coordinates["CZ"],
            atom_coordinates["CE2"],
            atom_coordinates["CD2"],
        ).projected(
            bond_length=1.08,
        ),
        initial_hydrogen,
    ]


def evaluate_plan(
    plan: tuple[tuple[tuple[str, ...], str, tuple[str | float, ...]], ...],
    atom_coordinates: Mapping[str, Vec3],
) -> tuple[list[str], CoordinateBlock]:
    """Evaluate a declarative hydrogen plan against one residue."""

    atom_names: list[str] = []
    coordinates: CoordinateBlock = []
    for output_names, method_name, arguments in plan:
        coordinate_values = HydrogenSemantics.evaluate_operation(
            method_name,
            arguments,
            atom_coordinates=atom_coordinates,
        )
        atom_names.extend(output_names)
        coordinates.extend(list(coordinate_values))

    return atom_names, coordinates
