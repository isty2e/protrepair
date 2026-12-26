"""Hydrogen-aware steric clash diagnostics over canonical structures."""

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import InitVar, dataclass, field
from itertools import groupby
from math import floor, isfinite, sqrt
from types import MappingProxyType
from typing import cast

from typing_extensions import Self

from protrepair.chemistry import (
    ComponentLibrary,
    RadiusKind,
    ResidueTemplate,
    prepare_radius_lookup,
)
from protrepair.chemistry.peptide_caps import observe_linked_peptide_cap
from protrepair.chemistry.polar_contacts import PolarContactChemistry
from protrepair.diagnostics import clash_topology_rules
from protrepair.diagnostics.clash_pair_generation import (
    ClashPairAtomSite,
    ContactDomain,
    ContactPairPolicy,
    PreparedAtomSitePairIndex,
    SpatialPairPolicy,
    iter_candidate_atom_site_pairs,
    pair_can_be_rejected_before_distance,
)
from protrepair.diagnostics.events import EventScope, ValidationIssue
from protrepair.diagnostics.kinds import IssueSeverity, ValidationIssueKind
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.backbone_availability import unresolved_atom_names
from protrepair.structure.bound_peptide_ports import active_peptide_ports
from protrepair.structure.constitution import ResidueSite, StructureConstitution
from protrepair.structure.disulfide import (
    disulfide_atom_ref_pairs_from_topology,
)
from protrepair.structure.element import ElementIdentity
from protrepair.structure.geometry import (
    AtomGeometry,
    ResidueGeometry,
    StructureGeometry,
)
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.peptide import PEPTIDE_CAP_COMPONENT_IDS, are_peptide_adjacent
from protrepair.structure.slots import ResidueIndex
from protrepair.structure.topology import BondProvenance, StructureTopology

MINIMUM_CLASH_GRID_CELL_SIZE_ANGSTROM = 1.0
NEIGHBOR_CELL_OFFSETS: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
)


class _PreparedClashArtifactToken:
    """Authorize construction of internally consistent prepared clash artifacts."""

    __slots__ = ()


_PREPARED_CLASH_ARTIFACT_TOKEN = _PreparedClashArtifactToken()


@dataclass(frozen=True, slots=True, init=False)
class ClashPolicy(ContactPairPolicy):
    """Policy controlling steric clash detection sensitivity and scope."""

    heavy_overlap_tolerance_angstrom: float = 0.60
    hydrogen_overlap_tolerance_angstrom: float = 0.90

    def __init__(
        self,
        heavy_overlap_tolerance_angstrom: float = 0.60,
        hydrogen_overlap_tolerance_angstrom: float = 0.90,
        include_hydrogens: bool = True,
        include_hydrogen_hydrogen: bool = False,
        include_ligands: bool = False,
        ignore_same_residue_bond_hops: int = 2,
        ignore_adjacent_polymer_bond_hops: int = 3,
    ) -> None:
        """Initialize clash thresholds followed by the historical pair scope."""

        object.__setattr__(
            self,
            "heavy_overlap_tolerance_angstrom",
            heavy_overlap_tolerance_angstrom,
        )
        object.__setattr__(
            self,
            "hydrogen_overlap_tolerance_angstrom",
            hydrogen_overlap_tolerance_angstrom,
        )
        object.__setattr__(self, "include_hydrogens", include_hydrogens)
        object.__setattr__(
            self,
            "include_hydrogen_hydrogen",
            include_hydrogen_hydrogen,
        )
        object.__setattr__(self, "include_ligands", include_ligands)
        object.__setattr__(
            self,
            "ignore_same_residue_bond_hops",
            ignore_same_residue_bond_hops,
        )
        object.__setattr__(
            self,
            "ignore_adjacent_polymer_bond_hops",
            ignore_adjacent_polymer_bond_hops,
        )
        self.__post_init__()

    def __post_init__(self) -> None:
        ContactPairPolicy.__post_init__(self)

        if not isfinite(self.heavy_overlap_tolerance_angstrom):
            raise ValueError("heavy overlap tolerance must be finite")
        if self.heavy_overlap_tolerance_angstrom < 0:
            raise ValueError("heavy overlap tolerance must be non-negative")

        if not isfinite(self.hydrogen_overlap_tolerance_angstrom):
            raise ValueError("hydrogen overlap tolerance must be finite")
        if self.hydrogen_overlap_tolerance_angstrom < 0:
            raise ValueError("hydrogen overlap tolerance must be non-negative")

    def _required_overlap_for_hydrogen_pair(
        self,
        left_is_hydrogen: bool,
        right_is_hydrogen: bool,
    ) -> float:
        """Return the overlap threshold for cached hydrogen classifications."""

        if left_is_hydrogen or right_is_hydrogen:
            return self.hydrogen_overlap_tolerance_angstrom

        return self.heavy_overlap_tolerance_angstrom

    def allowed_distance_angstrom(
        self,
        *,
        left_van_der_waals_radius_angstrom: float,
        right_van_der_waals_radius_angstrom: float,
        left_is_hydrogen: bool,
        right_is_hydrogen: bool,
    ) -> float:
        """Return the nonnegative distance below which a pair may clash."""

        return max(
            0.0,
            left_van_der_waals_radius_angstrom
            + right_van_der_waals_radius_angstrom
            - self._required_overlap_for_hydrogen_pair(
                left_is_hydrogen,
                right_is_hydrogen,
            ),
        )


@dataclass(frozen=True, slots=True)
class ResidueContext:
    """Runtime residue context used by clash diagnostics.

    Parameters
    ----------
    residue_site : ResidueSite
        Canonical residue and atom identities.
    residue_geometry : ResidueGeometry
        Coordinates aligned with those identities.
    template : ResidueTemplate or None
        Supported component chemistry, when available.
    domain : ContactDomain
        Contact-pair selection category.
    chain_index, residue_index : int or None
        Polymer traversal positions; None outside polymer chains.
    polar_chemistry : PolarContactChemistry
        Shared observation of the structure's current bonds and formal charges.
    peptide_neighbor_residue_ids : frozenset[ResidueId], default=frozenset()
        Residues connected by supported peptide adjacency.
    cap_junction : tuple[AtomRef, AtomRef] or None
        Verified cap and peptide endpoints for local bonded-pair exclusions.
    unusable_atoms : frozenset of str
        Atom names without usable coordinates in this binding.

    Raises
    ------
    TypeError or ValueError
        If the supplied contact domain cannot be normalized.
    """

    residue_site: ResidueSite
    residue_geometry: ResidueGeometry
    template: ResidueTemplate | None
    domain: ContactDomain
    chain_index: int | None
    residue_index: int | None
    polar_chemistry: PolarContactChemistry = field(repr=False, compare=False)
    peptide_neighbor_residue_ids: frozenset[ResidueId] = frozenset()
    cap_junction: tuple[AtomRef, AtomRef] | None = None
    unusable_atoms: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain", ContactDomain.normalize(self.domain))

    @property
    def hydrogen_anchor_by_name(self) -> Mapping[str, str]:
        """Return chemically supported H anchors, independent of coordinates."""

        return self.polar_chemistry.hydrogen_anchors(self.residue_id)

    @property
    def residue_id(self) -> ResidueId:
        """Return the canonical residue identifier."""

        return self.residue_site.residue_id

    @property
    def component_id(self) -> str:
        """Return the residue component identifier."""

        return self.residue_site.component_id

    def is_adjacent_polymer_residue(self, other: Self) -> bool:
        """Return whether two polymer residues are immediate chain neighbors."""

        return (
            self.domain is ContactDomain.POLYMER
            and other.domain is ContactDomain.POLYMER
            and other.residue_id in self.peptide_neighbor_residue_ids
        )

    def _same_binding(self, other: Self) -> bool:
        # A stationary contact endpoint can depend on a moved donor in its residue.
        return (
            self.polar_chemistry is other.polar_chemistry
            and all(
                other.residue_geometry.atoms_by_name.get(name) is geometry
                for name, geometry in self.residue_geometry.atoms_by_name.items()
            )
            and self == other
        )


@dataclass(frozen=True, slots=True)
class _ResidueContextBasis:
    """Coordinate-independent residue facts used to bind clash contexts."""

    residue_site: ResidueSite
    template: ResidueTemplate | None
    domain: ContactDomain
    chain_index: int | None
    residue_index: int | None
    residue_slot_index: int
    polar_chemistry: PolarContactChemistry = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain", ContactDomain.normalize(self.domain))

    @property
    def residue_id(self) -> ResidueId:
        """Return the canonical residue identifier."""

        return self.residue_site.residue_id

    @property
    def component_id(self) -> str:
        """Return the residue component identifier."""

        return self.residue_site.component_id


@dataclass(frozen=True, slots=True)
class _AtomSiteBasis:
    """Coordinate-independent atom-site facts used to bind clash contexts."""

    residue_context_index: int
    atom_name: str
    element: str


@dataclass(frozen=True, slots=True)
class AtomSite:
    """One atom paired with its residue-local diagnostic context."""

    atom_name: str
    element: str
    geometry: AtomGeometry
    context: ResidueContext
    grid_cell_size_angstrom: float
    residue_id: ResidueId = field(init=False, compare=False)
    component_id: str = field(init=False, compare=False)
    domain: ContactDomain = field(init=False, compare=False)
    grid_cell: tuple[int, int, int] = field(init=False, compare=False)
    is_hydrogen_atom: bool = field(init=False, compare=False)

    def __post_init__(self) -> None:
        if self.grid_cell_size_angstrom <= 0.0:
            raise ValueError("grid_cell_size_angstrom must be positive")

        object.__setattr__(self, "residue_id", self.context.residue_id)
        object.__setattr__(self, "component_id", self.context.component_id)
        object.__setattr__(self, "domain", self.context.domain)
        object.__setattr__(
            self,
            "grid_cell",
            _cell_id_from_geometry(
                self.geometry,
                cell_size_angstrom=self.grid_cell_size_angstrom,
            ),
        )
        object.__setattr__(
            self,
            "is_hydrogen_atom",
            ElementIdentity(self.element).is_hydrogen(),
        )

    def is_hydrogen(self) -> bool:
        """Return whether the atom site is a hydrogen."""

        return self.is_hydrogen_atom

    def atom_ref(self) -> AtomRef:
        """Return the constitution-native identity of this diagnostic atom."""

        return AtomRef(self.residue_id, self.atom_name)


@dataclass(frozen=True, slots=True)
class _ClashTopologyFacts:
    """Immutable topology identity and its derived clash exclusions."""

    constitution: StructureConstitution = field(repr=False, compare=False)
    topology: StructureTopology = field(repr=False, compare=False)
    disulfide_atom_ref_pairs: frozenset[tuple[AtomRef, AtomRef]] = field(
        init=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "disulfide_atom_ref_pairs",
            disulfide_atom_ref_pairs_from_topology(
                constitution=self.constitution,
                topology=self.topology,
            ),
        )

    def is_compatible_with(self, structure: ProteinStructure) -> bool:
        """Return whether a structure carries semantically equal topology facts."""

        return (
            structure.constitution is self.constitution
            or structure.constitution == self.constitution
        ) and (
            structure.topology is self.topology or structure.topology == self.topology
        )


@dataclass(frozen=True, slots=True)
class ClashDetectionContext:
    """Prepared computational context for repeated clash diagnostics.

    This context caches representation, scalar lookups, and derived topology
    projections for one immutable structure view plus one clash policy. It does
    not construct chemistry truth: canonical inter-residue relationships come
    from ``StructureTopology``, while residue-local exclusions come from
    component templates and inferred hydrogen anchors.
    """

    atom_sites: tuple[AtomSite, ...]
    unavailable: frozenset[AtomRef]
    policy: ClashPolicy
    geometry: StructureGeometry = field(repr=False, compare=False)
    _topology_facts: _ClashTopologyFacts = field(repr=False, compare=False)
    van_der_waals_radius_by_element: Mapping[str, float]
    candidate_cell_size_angstrom: float
    _construction_token: InitVar[_PreparedClashArtifactToken | None] = None
    allowed_distance_by_element_pair: Mapping[tuple[str, str], float] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(
        self,
        _construction_token: _PreparedClashArtifactToken | None,
    ) -> None:
        if _construction_token is not _PREPARED_CLASH_ARTIFACT_TOKEN:
            raise ValueError(
                "clash detection contexts must be created by a preparation factory"
            )

        radius_by_element = dict(self.van_der_waals_radius_by_element)
        if any(
            not isfinite(radius) or radius <= 0.0
            for radius in radius_by_element.values()
        ):
            raise ValueError("van der Waals radii must be finite and positive")
        if (
            not isfinite(self.candidate_cell_size_angstrom)
            or self.candidate_cell_size_angstrom <= 0.0
        ):
            raise ValueError("candidate_cell_size_angstrom must be finite and positive")
        allowed_distance_by_element_pair = _allowed_distance_by_element_pair(
            radius_by_element,
            policy=self.policy,
        )
        required_cell_size_angstrom = max(
            MINIMUM_CLASH_GRID_CELL_SIZE_ANGSTROM,
            max(allowed_distance_by_element_pair.values(), default=0.0),
        )
        if self.candidate_cell_size_angstrom < required_cell_size_angstrom:
            raise ValueError("candidate_cell_size_angstrom must cover the clash cutoff")

        if not self.geometry.is_aligned_to(self.constitution):
            raise ValueError(
                "clash detection context geometry must align with its constitution"
            )
        object.__setattr__(self, "atom_sites", tuple(self.atom_sites))
        object.__setattr__(
            self, "van_der_waals_radius_by_element", MappingProxyType(radius_by_element)
        )
        object.__setattr__(
            self,
            "allowed_distance_by_element_pair",
            MappingProxyType(allowed_distance_by_element_pair),
        )

    @property
    def constitution(self) -> StructureConstitution:
        """Return the immutable constitution owned by this context."""

        return self._topology_facts.constitution

    @property
    def topology(self) -> StructureTopology:
        """Return the immutable topology owned by this context."""

        return self._topology_facts.topology

    @property
    def disulfide_atom_ref_pairs(self) -> frozenset[tuple[AtomRef, AtomRef]]:
        """Return topology-derived disulfide clash exclusions."""

        return self._topology_facts.disulfide_atom_ref_pairs

    def require_compatible_structure(self, structure: ProteinStructure) -> None:
        """Reject structures with incompatible immutable or geometry facts."""

        if not self._topology_facts.is_compatible_with(structure):
            raise ValueError(
                "clash detection context requires compatible immutable constitution "
                "and topology"
            )
        if (
            structure.geometry is not self.geometry
            and structure.geometry != self.geometry
        ):
            raise ValueError(
                "clash detection context requires its original immutable geometry"
            )

    def van_der_waals_radius(self, element: str) -> float:
        """Return the cached van der Waals radius for one atom element."""

        return self.van_der_waals_radius_by_element[element]

    def candidate_atom_site_pairs(
        self,
        *,
        focus_residue_ids: frozenset[ResidueId] | None = None,
        prepared_pair_index: PreparedAtomSitePairIndex | None = None,
    ) -> Iterator[tuple[AtomSite, AtomSite]]:
        """Yield policy-filtered candidate atom pairs before distance checks."""

        if prepared_pair_index is not None:
            prepared_pair_index.require_compatible(
                cast(tuple[ClashPairAtomSite, ...], self.atom_sites),
                focus_residue_ids=focus_residue_ids,
            )
            for left_site, right_site in prepared_pair_index.candidate_pairs(
                policy=cast(SpatialPairPolicy, self.policy),
            ):
                yield cast(AtomSite, left_site), cast(AtomSite, right_site)
            return

        yield from _iter_candidate_atom_site_pairs(
            self.atom_sites,
            focus_residue_ids=focus_residue_ids,
            policy=self.policy,
        )

    def topology_expects_disulfide(
        self,
        left_site: AtomSite,
        right_site: AtomSite,
    ) -> bool:
        """Return whether canonical topology bonds this CYS SG atom pair."""

        left_ref = left_site.atom_ref()
        right_ref = right_site.atom_ref()
        endpoint_pair = (
            (right_ref, left_ref) if right_ref < left_ref else (left_ref, right_ref)
        )
        return endpoint_pair in self.disulfide_atom_ref_pairs

    def detect_clashes(
        self,
        *,
        focus_residue_ids: frozenset[ResidueId] | None = None,
        prepared_pair_index: PreparedAtomSitePairIndex | None = None,
    ) -> "ClashReport":
        """Return clashes from this prepared context."""

        clashes: list[StericClash] = []
        for left_site, right_site in self.candidate_atom_site_pairs(
            focus_residue_ids=focus_residue_ids,
            prepared_pair_index=prepared_pair_index,
        ):
            clash = clash_for_candidate_pair(left_site, right_site, context=self)
            if clash is not None:
                clashes.append(clash)

        clashes.sort(
            key=lambda clash: (
                residue_sort_key(clash.left_residue_id),
                residue_sort_key(clash.right_residue_id),
                clash.left_atom_name,
                clash.right_atom_name,
            )
        )
        return ClashReport(clashes=tuple(clashes))

    def has_clashes(
        self,
        *,
        focus_residue_ids: frozenset[ResidueId] | None = None,
    ) -> bool:
        """Return whether this prepared context contains at least one clash."""

        for left_site, right_site in self.candidate_atom_site_pairs(
            focus_residue_ids=focus_residue_ids,
        ):
            if clash_for_candidate_pair(left_site, right_site, context=self):
                return True

        return False


@dataclass(frozen=True, slots=True)
class ClashDetectionBasis:
    """Coordinate-independent clash facts for one constitution and topology.

    The basis owns constitution, topology exclusions, polar chemistry, component,
    and policy facts. Only coordinates are rebound for candidate geometry.
    """

    _residue_context_bases: tuple[_ResidueContextBasis, ...]
    _atom_site_bases: tuple[_AtomSiteBasis, ...]
    component_library: ComponentLibrary = field(repr=False, compare=False)
    policy: ClashPolicy
    constitution: StructureConstitution = field(repr=False, compare=False)
    topology: StructureTopology = field(repr=False, compare=False)
    van_der_waals_radius_by_element: Mapping[str, float]
    candidate_cell_size_angstrom: float
    _construction_token: InitVar[_PreparedClashArtifactToken | None] = None
    _topology_facts: _ClashTopologyFacts = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(
        self,
        _construction_token: _PreparedClashArtifactToken | None,
    ) -> None:
        if _construction_token is not _PREPARED_CLASH_ARTIFACT_TOKEN:
            raise ValueError(
                "clash detection bases must be created by a preparation factory"
            )

        radius_by_element = dict(self.van_der_waals_radius_by_element)
        if any(
            not isfinite(radius) or radius <= 0.0
            for radius in radius_by_element.values()
        ):
            raise ValueError("van der Waals radii must be finite and positive")
        if (
            not isfinite(self.candidate_cell_size_angstrom)
            or self.candidate_cell_size_angstrom <= 0.0
        ):
            raise ValueError("candidate_cell_size_angstrom must be finite and positive")
        required_cell_size_angstrom = _clash_candidate_cell_size_angstrom(
            radius_by_element,
            policy=self.policy,
        )
        if self.candidate_cell_size_angstrom < required_cell_size_angstrom:
            raise ValueError("candidate_cell_size_angstrom must cover the clash cutoff")

        object.__setattr__(
            self,
            "_residue_context_bases",
            tuple(self._residue_context_bases),
        )
        object.__setattr__(self, "_atom_site_bases", tuple(self._atom_site_bases))
        object.__setattr__(
            self,
            "_topology_facts",
            _ClashTopologyFacts(
                constitution=self.constitution,
                topology=self.topology,
            ),
        )
        object.__setattr__(
            self,
            "van_der_waals_radius_by_element",
            MappingProxyType(radius_by_element),
        )

    @property
    def disulfide_atom_ref_pairs(self) -> frozenset[tuple[AtomRef, AtomRef]]:
        """Return topology-derived disulfide clash exclusions."""

        return self._topology_facts.disulfide_atom_ref_pairs

    def is_compatible_with(self, structure: ProteinStructure) -> bool:
        """Return whether this basis owns the structure's immutable facts."""

        return self._topology_facts.is_compatible_with(structure)

    def bind_context(
        self,
        structure: ProteinStructure,
        *,
        component_library: ComponentLibrary | None = None,
        candidate_cell_size_angstrom: float | None = None,
    ) -> ClashDetectionContext:
        """Bind the current pose and available sites to the prepared chemistry.

        Parameters
        ----------
        structure : ProteinStructure
            A pose with the original constitution and topology.
        component_library : ComponentLibrary or None
            When supplied, the caller's definitions must match the prepared ones.
        candidate_cell_size_angstrom : float or None
            Optional larger cell size for a shared spatial search.

        Returns
        -------
        ClashDetectionContext
            Positioned sites and the in-profile atoms omitted from this search.

        Raises
        ------
        ValueError
            The graph or library changed, or the cell size cannot cover the cutoff.
        """

        return self._bind_context(
            structure, component_library, candidate_cell_size_angstrom, None
        )

    def _bind_context(
        self,
        structure: ProteinStructure,
        component_library: ComponentLibrary | None,
        candidate_cell_size_angstrom: float | None,
        reference: "_ReferenceSites | None",
    ) -> ClashDetectionContext:
        if not self.is_compatible_with(structure):
            raise ValueError(
                "clash detection basis requires its compatible immutable constitution "
                "and topology"
            )
        if (
            component_library is not None
            and component_library is not self.component_library
            and component_library != self.component_library
        ):
            raise ValueError(
                "clash detection basis requires a matching component library"
            )

        if candidate_cell_size_angstrom is None:
            candidate_cell_size_angstrom = self.candidate_cell_size_angstrom
        if (
            not isfinite(candidate_cell_size_angstrom)
            or candidate_cell_size_angstrom < self.candidate_cell_size_angstrom
        ):
            raise ValueError(
                "bound clash contexts require a finite candidate cell size at least "
                "as large as the clash basis requirement"
            )

        residue_contexts = bind_residue_contexts(
            structure,
            self._residue_context_bases,
        )
        if reference is None or reference.cell_size != candidate_cell_size_angstrom:
            atom_sites = _position_sites(
                self._atom_site_bases, residue_contexts, candidate_cell_size_angstrom
            )
        else:
            atom_sites = reference.rebind(residue_contexts)

        return ClashDetectionContext(
            atom_sites=atom_sites,
            unavailable=(
                frozenset()
                if len(atom_sites) == len(self._atom_site_bases)
                else _unavailable_atoms(residue_contexts, self.policy)
            ),
            policy=self.policy,
            geometry=structure.geometry,
            _topology_facts=self._topology_facts,
            van_der_waals_radius_by_element=self.van_der_waals_radius_by_element,
            candidate_cell_size_angstrom=candidate_cell_size_angstrom,
            _construction_token=_PREPARED_CLASH_ARTIFACT_TOKEN,
        )


def _position_sites(
    bases: tuple[_AtomSiteBasis, ...],
    contexts: tuple[ResidueContext, ...],
    cell_size: float,
) -> tuple[AtomSite, ...]:
    sites = []
    for base in bases:
        context = contexts[base.residue_context_index]
        if base.atom_name in context.unusable_atoms:
            continue
        sites.append(
            AtomSite(
                atom_name=base.atom_name,
                element=base.element,
                geometry=context.residue_geometry.atom_geometry(base.atom_name),
                context=context,
                grid_cell_size_angstrom=cell_size,
            )
        )
    return tuple(sites)


class _ReferenceSites:
    def __init__(
        self, basis: ClashDetectionBasis, context: ClashDetectionContext
    ) -> None:
        self.cell_size = context.candidate_cell_size_angstrom
        sites = {
            rid: tuple(group)
            for rid, group in groupby(context.atom_sites, lambda site: site.residue_id)
        }
        # Group the complete inventory: the first pose can omit an entire residue.
        self._groups = tuple(
            (i, tuple(group), sites.get(basis._residue_context_bases[i].residue_id, ()))
            for i, group in groupby(
                basis._atom_site_bases, lambda b: b.residue_context_index
            )
        )

    def rebind(self, contexts: tuple[ResidueContext, ...]) -> tuple[AtomSite, ...]:
        result: list[AtomSite] = []
        for i, bases, sites in self._groups:
            if sites and contexts[i]._same_binding(sites[0].context):
                result.extend(sites)
            else:
                result.extend(_position_sites(bases, contexts, self.cell_size))
        return tuple(result)


@dataclass(frozen=True, slots=True)
class ClashPoseSeries:
    """Reuse positioned sites from the first pose of one candidate scan.

    Create a series per scan. It retains the first pose's sites and residue
    contexts until the series is released. The basis can outlive the scan.

    Parameters
    ----------
    basis : ClashDetectionBasis
        Graph and policy shared by all poses in this scan.
    """

    basis: ClashDetectionBasis
    _reference: _ReferenceSites | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def candidate_cell_size_angstrom(self) -> float:
        """Return the smallest grid cell width the basis accepts, in angstroms."""
        return self.basis.candidate_cell_size_angstrom

    def bind_context(
        self,
        structure: ProteinStructure,
        *,
        component_library: ComponentLibrary,
        candidate_cell_size_angstrom: float,
    ) -> ClashDetectionContext:
        """Bind a pose with the same checks as the underlying basis.

        Parameters
        ----------
        structure : ProteinStructure
            Current coordinates on the prepared graph.
        component_library : ComponentLibrary
            Definitions used to prepare the basis.
        candidate_cell_size_angstrom : float
            Grid spacing for this search.

        Returns
        -------
        ClashDetectionContext
            Current sites in canonical order, including any availability changes.

        Raises
        ------
        ValueError
            The graph, library or grid spacing is incompatible with the basis.
        """
        context = self.basis._bind_context(
            structure, component_library, candidate_cell_size_angstrom, self._reference
        )
        if self._reference is None:
            object.__setattr__(self, "_reference", _ReferenceSites(self.basis, context))
        return context


@dataclass(frozen=True, slots=True)
class StericClash:
    """One steric clash between two atom sites."""

    left_residue_id: ResidueId
    left_component_id: str
    left_atom_name: str
    left_domain: ContactDomain
    right_residue_id: ResidueId
    right_component_id: str
    right_atom_name: str
    right_domain: ContactDomain
    distance_angstrom: float
    allowed_distance_angstrom: float
    overlap_angstrom: float

    def __post_init__(self) -> None:
        if self.overlap_angstrom <= 0:
            raise ValueError("steric clashes must have positive overlap")

    def is_heavy_pair(self, constitution: StructureConstitution) -> bool:
        """Check both elements, treating D and T as hydrogen.

        Parameters
        ----------
        constitution : StructureConstitution
            The graph whose atoms produced this hit.

        Returns
        -------
        bool
            True when neither endpoint is a hydrogen isotope.
        """
        for rid, name in (
            (self.left_residue_id, self.left_atom_name),
            (self.right_residue_id, self.right_atom_name),
        ):
            index = constitution.atom_index_in_residue(
                constitution.residue_index(rid), name
            )
            if constitution.atom_site_at(index).is_hydrogen():
                return False
        return True


@dataclass(frozen=True, slots=True)
class ClashReport:
    """Structured clash report for a processed structure."""

    clashes: tuple[StericClash, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "clashes", tuple(self.clashes))

    def is_empty(self) -> bool:
        """Return whether the report contains no clashes."""

        return not self.clashes

    def to_issues(self) -> tuple[ValidationIssue, ...]:
        """Project atom-pair clashes into aggregated validation issues."""

        grouped_clashes: dict[tuple[ResidueId, ResidueId], list[StericClash]] = (
            defaultdict(list)
        )
        for clash in self.clashes:
            grouped_clashes[(clash.left_residue_id, clash.right_residue_id)].append(
                clash
            )

        issues: list[ValidationIssue] = []
        for (left_residue_id, right_residue_id), clashes in sorted(
            grouped_clashes.items(),
            key=lambda item: (
                residue_sort_key(item[0][0]),
                residue_sort_key(item[0][1]),
            ),
        ):
            worst_clash = max(clashes, key=lambda clash: clash.overlap_angstrom)
            pair_count = len(clashes)
            if left_residue_id == right_residue_id:
                message = (
                    f"{left_residue_id.display_token()} contains {pair_count} steric "
                    f"clash pair(s); worst overlap is "
                    f"{worst_clash.left_atom_name}-{worst_clash.right_atom_name} "
                    f"({worst_clash.overlap_angstrom:.2f} A)"
                )
            else:
                message = (
                    f"{left_residue_id.display_token()} clashes with "
                    f"{right_residue_id.display_token()} in {pair_count} atom pair(s); "
                    f"worst overlap is {worst_clash.left_atom_name}-"
                    f"{worst_clash.right_atom_name} "
                    f"({worst_clash.overlap_angstrom:.2f} A)"
                )

            issues.append(
                ValidationIssue(
                    kind=ValidationIssueKind.STERIC_CLASH,
                    severity=IssueSeverity.WARNING,
                    scope=(
                        EventScope.for_residue(left_residue_id)
                        if left_residue_id == right_residue_id
                        else EventScope.for_residue_pair(
                            left_residue_id,
                            right_residue_id,
                        )
                    ),
                    message=message,
                )
            )

        return tuple(issues)


def detect_clashes(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
    policy: ClashPolicy | None = None,
) -> ClashReport:
    """Return structured steric clashes for a canonical structure."""

    return detect_clashes_from_context(
        prepare_clash_detection_context(
            structure,
            component_library=component_library,
            policy=policy,
        ),
    )


def detect_clashes_involving_residues(
    structure: ProteinStructure,
    *,
    residue_ids: frozenset[ResidueId],
    component_library: ComponentLibrary,
    policy: ClashPolicy | None = None,
) -> ClashReport:
    """Return only clashes involving at least one focused residue."""

    if not residue_ids:
        return ClashReport(clashes=())

    return detect_clashes_from_context(
        prepare_clash_detection_context(
            structure,
            component_library=component_library,
            policy=policy,
        ),
        focus_residue_ids=residue_ids,
    )


def prepare_clash_detection_context(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
    policy: ClashPolicy | None = None,
    basis: ClashDetectionBasis | None = None,
) -> ClashDetectionContext:
    """Prepare reusable computational state for steric-clash diagnostics."""

    if basis is not None:
        if policy is not None and policy != basis.policy:
            raise ValueError("clash detection basis policy must match policy")

        return bind_clash_detection_context(structure, basis=basis)

    return bind_clash_detection_context(
        structure,
        basis=prepare_clash_detection_basis(
            structure,
            component_library=component_library,
            policy=policy,
        ),
    )


def prepare_clash_detection_basis(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
    policy: ClashPolicy | None = None,
    polar_chemistry: PolarContactChemistry | None = None,
) -> ClashDetectionBasis:
    """Prepare coordinate-independent clash facts for the current graph.

    Parameters
    ----------
    structure : ProteinStructure
        Canonical atom identities and topology.
    component_library : ComponentLibrary
        Active definitions for missing supported chemistry.
    policy : ClashPolicy or None
        Pair inclusion and overlap policy, or defaults.
    polar_chemistry : PolarContactChemistry or None
        Optional interpretation of these exact graph and library inputs.

    Returns
    -------
    ClashDetectionBasis
        Graph-bound preparation; coordinates are supplied when binding.

    Raises
    ------
    ValueError
        Supplied polar chemistry belongs to different inputs.
    UnknownElementRadiusError
        An included element has no supported radius.
    """

    normalized_policy = ClashPolicy() if policy is None else policy
    residue_context_bases = build_residue_context_bases(
        structure,
        component_library=component_library,
        include_ligands=normalized_policy.include_ligands,
        polar_chemistry=polar_chemistry,
    )
    atom_site_bases = build_atom_site_bases(
        residue_context_bases,
        policy=normalized_policy,
    )
    elements = frozenset(atom_site_basis.element for atom_site_basis in atom_site_bases)
    radius_lookup = prepare_radius_lookup(elements, RadiusKind.VAN_DER_WAALS)
    radius_lookup.require_complete("clash detection basis")
    radius_by_element = {
        element: radius_lookup.radius_angstrom(element) for element in elements
    }
    return ClashDetectionBasis(
        _residue_context_bases=residue_context_bases,
        _atom_site_bases=atom_site_bases,
        component_library=component_library,
        policy=normalized_policy,
        constitution=structure.constitution,
        topology=structure.topology,
        van_der_waals_radius_by_element=radius_by_element,
        candidate_cell_size_angstrom=_clash_candidate_cell_size_angstrom(
            radius_by_element,
            policy=normalized_policy,
        ),
        _construction_token=_PREPARED_CLASH_ARTIFACT_TOKEN,
    )


def bind_clash_detection_context(
    structure: ProteinStructure,
    *,
    basis: ClashDetectionBasis,
    candidate_cell_size_angstrom: float | None = None,
) -> ClashDetectionContext:
    """Bind one reusable clash basis to the current coordinate frame."""

    return basis.bind_context(
        structure,
        candidate_cell_size_angstrom=candidate_cell_size_angstrom,
    )


def prepare_projected_clash_detection_context(
    structure: ProteinStructure,
    *,
    residue_ids: tuple[ResidueId, ...],
    component_library: ComponentLibrary,
    policy: ClashPolicy | None = None,
    polar_chemistry: PolarContactChemistry | None = None,
) -> ClashDetectionContext:
    """Prepare a coordinate-bound clash context for selected residues.

    Parameters
    ----------
    structure : ProteinStructure
        Complete canonical graph and current coordinates.
    residue_ids : tuple[ResidueId, ...]
        Residues to include in the projection.
    component_library : ComponentLibrary
        Active component definitions.
    policy : ClashPolicy or None
        Pair inclusion and overlap policy, or defaults.
    polar_chemistry : PolarContactChemistry or None
        Optional interpretation of these exact graph and library inputs.

    Returns
    -------
    ClashDetectionContext
        Selected sites with fresh coordinates and shared chemical interpretation.

    Raises
    ------
    ValueError
        Supplied polar chemistry belongs to different inputs.
    UnknownElementRadiusError
        An included element has no supported radius.
    """

    normalized_policy = ClashPolicy() if policy is None else policy
    residue_contexts = build_projected_residue_contexts(
        structure,
        residue_ids=residue_ids,
        component_library=component_library,
        include_ligands=normalized_policy.include_ligands,
        polar_chemistry=polar_chemistry,
    )
    return _context_for_residues(structure, residue_contexts, normalized_policy)


def hydrogen_placement_context(
    structure: ProteinStructure, component_library: ComponentLibrary
) -> ClashDetectionContext:
    """Include stationary waters and H-H pairs when trying new H positions.

    Parameters
    ----------
    structure : ProteinStructure
        Fully assembled trial, including the generated H.
    component_library : ComponentLibrary
        Active definitions for the trial.

    Returns
    -------
    ClashDetectionContext
        Sites for local contact checks. The final water comparison still
        checks custody and both baselines.

    Raises
    ------
    UnknownElementRadiusError
        A trial atom lacks a van der Waals radius.
    """
    contexts = build_residue_contexts(
        structure, component_library=component_library, include_ligands=True
    )
    if structure.constitution.waters:
        polar = (
            contexts[0].polar_chemistry
            if contexts
            else PolarContactChemistry(
                structure.constitution, structure.topology, component_library
            )
        )
        contexts += tuple(
            ResidueContext(
                water,
                structure.residue_geometry(
                    structure.constitution.residue_index(water.residue_id)
                ),
                None,
                ContactDomain.WATER,
                None,
                None,
                polar,
            )
            for water in structure.constitution.waters
        )
    return _context_for_residues(
        structure,
        contexts,
        ClashPolicy(include_hydrogen_hydrogen=True, include_ligands=True),
    )


def _context_for_residues(
    structure: ProteinStructure,
    residue_contexts: tuple[ResidueContext, ...],
    normalized_policy: ClashPolicy,
) -> ClashDetectionContext:
    elements = _atom_site_elements_from_residue_contexts(
        residue_contexts,
        policy=normalized_policy,
    )
    radius_lookup = prepare_radius_lookup(elements, RadiusKind.VAN_DER_WAALS)
    radius_lookup.require_complete("clash detection context")
    radius_by_element = {
        element: radius_lookup.radius_angstrom(element) for element in elements
    }
    candidate_cell_size_angstrom = _clash_candidate_cell_size_angstrom(
        radius_by_element,
        policy=normalized_policy,
    )
    atom_sites = tuple(
        build_atom_sites(
            residue_contexts,
            policy=normalized_policy,
            candidate_cell_size_angstrom=candidate_cell_size_angstrom,
        )
    )
    return _clash_detection_context_from_atom_sites(
        atom_sites,
        unavailable=_unavailable_atoms(residue_contexts, normalized_policy),
        policy=normalized_policy,
        constitution=structure.constitution,
        geometry=structure.geometry,
        topology=structure.topology,
        van_der_waals_radius_by_element=radius_by_element,
        candidate_cell_size_angstrom=candidate_cell_size_angstrom,
    )


def detect_clashes_from_context(
    context: ClashDetectionContext,
    *,
    focus_residue_ids: frozenset[ResidueId] | None = None,
    prepared_pair_index: PreparedAtomSitePairIndex | None = None,
) -> ClashReport:
    """Return clashes from one prepared context."""

    return context.detect_clashes(
        focus_residue_ids=focus_residue_ids,
        prepared_pair_index=prepared_pair_index,
    )


def _clash_detection_context_from_atom_sites(
    atom_sites: tuple[AtomSite, ...],
    *,
    unavailable: frozenset[AtomRef],
    policy: ClashPolicy,
    constitution: StructureConstitution,
    geometry: StructureGeometry,
    topology: StructureTopology,
    van_der_waals_radius_by_element: Mapping[str, float],
    candidate_cell_size_angstrom: float,
) -> ClashDetectionContext:
    """Build one prepared clash context from precomputed atom sites."""

    return ClashDetectionContext(
        atom_sites=atom_sites,
        unavailable=unavailable,
        policy=policy,
        geometry=geometry,
        _topology_facts=_ClashTopologyFacts(
            constitution=constitution,
            topology=topology,
        ),
        van_der_waals_radius_by_element=van_der_waals_radius_by_element,
        candidate_cell_size_angstrom=candidate_cell_size_angstrom,
        _construction_token=_PREPARED_CLASH_ARTIFACT_TOKEN,
    )


def clash_for_candidate_pair(
    left_site: AtomSite,
    right_site: AtomSite,
    *,
    context: ClashDetectionContext,
) -> StericClash | None:
    """Evaluate a pair already admitted by the spatial search policy.

    Parameters
    ----------
    left_site, right_site : AtomSite
        Distinct sites from the bound pose. A trial may reposition a hydrogen
        while keeping its donor and the rest of the pocket fixed.
    context : ClashDetectionContext
        Chemistry, exclusions and distance cutoffs for this search.

    Returns
    -------
    StericClash or None
        The raw hit, or None for an exempt or sufficiently separated pair.
    """

    if context.topology_expects_disulfide(left_site, right_site):
        return None

    allowed_distance = context.allowed_distance_by_element_pair[
        (left_site.element, right_site.element)
    ]
    if allowed_distance <= 0.0:
        return None

    pair_distance_squared = _atom_site_distance_squared(left_site, right_site)
    if pair_distance_squared >= allowed_distance * allowed_distance:
        return None

    pair_distance = sqrt(pair_distance_squared)
    if should_ignore_pair(left_site, right_site, policy=context.policy):
        return None

    if probable_hydrogen_bond(left_site, right_site, pair_distance):
        return None

    required_overlap = context.policy._required_overlap_for_hydrogen_pair(
        left_site.is_hydrogen(),
        right_site.is_hydrogen(),
    )
    return StericClash(
        left_residue_id=left_site.residue_id,
        left_component_id=left_site.component_id,
        left_atom_name=left_site.atom_name,
        left_domain=left_site.domain,
        right_residue_id=right_site.residue_id,
        right_component_id=right_site.component_id,
        right_atom_name=right_site.atom_name,
        right_domain=right_site.domain,
        distance_angstrom=pair_distance,
        allowed_distance_angstrom=allowed_distance,
        overlap_angstrom=allowed_distance - pair_distance + required_overlap,
    )


def _allowed_distance_by_element_pair(
    radius_by_element: Mapping[str, float],
    *,
    policy: ClashPolicy,
) -> dict[tuple[str, str], float]:
    """Return cached clash distance thresholds by ordered element pair."""

    is_hydrogen_by_element = {
        element: ElementIdentity(element).is_hydrogen() for element in radius_by_element
    }
    return {
        (left_element, right_element): policy.allowed_distance_angstrom(
            left_van_der_waals_radius_angstrom=left_radius,
            right_van_der_waals_radius_angstrom=right_radius,
            left_is_hydrogen=is_hydrogen_by_element[left_element],
            right_is_hydrogen=is_hydrogen_by_element[right_element],
        )
        for left_element, left_radius in radius_by_element.items()
        for right_element, right_radius in radius_by_element.items()
    }


def _clash_candidate_cell_size_angstrom(
    radius_by_element: Mapping[str, float],
    *,
    policy: ClashPolicy,
) -> float:
    """Return a grid cell width that cannot miss any distance-admissible pair."""

    allowed_distances = _allowed_distance_by_element_pair(
        radius_by_element,
        policy=policy,
    ).values()
    return max(
        MINIMUM_CLASH_GRID_CELL_SIZE_ANGSTROM,
        max(allowed_distances, default=0.0),
    )


def _atom_site_distance_squared(left_site: AtomSite, right_site: AtomSite) -> float:
    """Return squared Cartesian distance between two atom sites."""

    left_position = left_site.geometry.position
    right_position = right_site.geometry.position
    dx = left_position.x - right_position.x
    dy = left_position.y - right_position.y
    dz = left_position.z - right_position.z
    return dx * dx + dy * dy + dz * dz


def has_clashes_in_context(
    context: ClashDetectionContext,
    *,
    focus_residue_ids: frozenset[ResidueId] | None = None,
) -> bool:
    """Return whether a prepared clash context contains at least one clash."""

    return context.has_clashes(focus_residue_ids=focus_residue_ids)


def has_clashes(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
    policy: ClashPolicy | None = None,
) -> bool:
    """Return whether a canonical structure contains at least one steric clash."""

    return has_clashes_in_context(
        prepare_clash_detection_context(
            structure,
            component_library=component_library,
            policy=policy,
        ),
    )


def has_clashes_in_residue_projection(
    structure: ProteinStructure,
    *,
    residue_ids: tuple[ResidueId, ...],
    component_library: ComponentLibrary,
    policy: ClashPolicy | None = None,
    polar_chemistry: PolarContactChemistry | None = None,
) -> bool:
    """Test a residue projection using current coordinates.

    Parameters
    ----------
    structure : ProteinStructure
        Complete structure supplying chemistry and current geometry.
    residue_ids : tuple[ResidueId, ...]
        Residues to inspect for clashes.
    component_library : ComponentLibrary
        Active component definitions.
    policy : ClashPolicy or None
        Contact policy, or defaults.
    polar_chemistry : PolarContactChemistry or None
        Optional interpretation bound to the same graph and library. Geometric
        contacts are always recomputed, including when chemistry is reused.

    Returns
    -------
    bool
        Whether the projection contains a clash under the selected policy.

    Raises
    ------
    ValueError
        Supplied polar chemistry belongs to another graph or library.
    UnknownElementRadiusError
        An included atom in the selected projection lacks a supported radius.
    """

    return has_clashes_in_context(
        prepare_projected_clash_detection_context(
            structure,
            residue_ids=residue_ids,
            component_library=component_library,
            policy=policy,
            polar_chemistry=polar_chemistry,
        ),
    )


def residue_sort_key(residue_id: ResidueId) -> tuple[str, int, str]:
    """Return a stable ordering key for residue identifiers."""

    return (
        residue_id.chain_id,
        residue_id.seq_num,
        residue_id.insertion_code or "",
    )


def candidate_atom_site_pairs(
    atom_sites: tuple[AtomSite, ...],
    *,
    focus_residue_ids: frozenset[ResidueId] | None = None,
) -> Iterator[tuple[AtomSite, AtomSite]]:
    """Return locality-pruned candidate atom pairs using a Cartesian cell grid."""

    return _iter_candidate_atom_site_pairs(
        atom_sites,
        focus_residue_ids=focus_residue_ids,
        policy=None,
    )


def _iter_candidate_atom_site_pairs(
    atom_sites: tuple[AtomSite, ...],
    *,
    focus_residue_ids: frozenset[ResidueId] | None,
    policy: ContactPairPolicy | None,
) -> Iterator[tuple[AtomSite, AtomSite]]:
    """Yield locality-pruned candidate pairs, optionally restricted to one focus."""

    for left_site, right_site in iter_candidate_atom_site_pairs(
        cast(tuple[ClashPairAtomSite, ...], atom_sites),
        focus_residue_ids=focus_residue_ids,
        policy=cast(SpatialPairPolicy | None, policy),
    ):
        yield cast(AtomSite, left_site), cast(AtomSite, right_site)


def _iter_focused_candidate_atom_site_pairs(
    atom_sites: tuple[AtomSite, ...],
    *,
    focus_residue_ids: frozenset[ResidueId],
    policy: ContactPairPolicy | None,
) -> Iterator[tuple[AtomSite, AtomSite]]:
    """Yield candidate pairs touching focus atoms without streaming all pairs."""

    cell_to_indexed_atom_sites: dict[
        tuple[int, int, int],
        list[tuple[int, AtomSite]],
    ] = defaultdict(list)
    focused_indexed_atom_sites: list[tuple[int, AtomSite]] = []
    for atom_index, atom_site in enumerate(atom_sites):
        cell_to_indexed_atom_sites[atom_site.grid_cell].append((atom_index, atom_site))
        if atom_site.residue_id in focus_residue_ids:
            focused_indexed_atom_sites.append((atom_index, atom_site))

    for focus_atom_index, focus_atom_site in focused_indexed_atom_sites:
        current_cell = focus_atom_site.grid_cell
        cell_x, cell_y, cell_z = current_cell
        for offset_x, offset_y, offset_z in NEIGHBOR_CELL_OFFSETS:
            neighboring_atom_sites = cell_to_indexed_atom_sites.get(
                (
                    cell_x + offset_x,
                    cell_y + offset_y,
                    cell_z + offset_z,
                )
            )
            if neighboring_atom_sites is None:
                continue

            for other_atom_index, other_atom_site in neighboring_atom_sites:
                if other_atom_index == focus_atom_index:
                    continue
                if (
                    other_atom_site.residue_id in focus_residue_ids
                    and other_atom_index < focus_atom_index
                ):
                    continue

                if other_atom_index < focus_atom_index:
                    left_site = other_atom_site
                    right_site = focus_atom_site
                else:
                    left_site = focus_atom_site
                    right_site = other_atom_site

                if _pair_can_be_rejected_before_distance(
                    left_site,
                    right_site,
                    policy=policy,
                ):
                    continue

                yield left_site, right_site


def _pair_can_be_rejected_before_distance(
    left_site: AtomSite,
    right_site: AtomSite,
    *,
    policy: ContactPairPolicy | None,
) -> bool:
    """Return whether one pair can be rejected without distance/topology work."""

    return pair_can_be_rejected_before_distance(
        cast(ClashPairAtomSite, left_site),
        cast(ClashPairAtomSite, right_site),
        policy=cast(SpatialPairPolicy | None, policy),
    )


def cell_id(atom_site: AtomSite) -> tuple[int, int, int]:
    """Return one atom site's spatial hash cell identifier."""

    return atom_site.grid_cell


def _cell_id_from_geometry(
    geometry: AtomGeometry,
    *,
    cell_size_angstrom: float,
) -> tuple[int, int, int]:
    """Return one geometry site's spatial hash cell identifier."""

    return (
        floor(geometry.position.x / cell_size_angstrom),
        floor(geometry.position.y / cell_size_angstrom),
        floor(geometry.position.z / cell_size_angstrom),
    )


def neighboring_cells(cell: tuple[int, int, int]) -> tuple[tuple[int, int, int], ...]:
    """Return the local 3x3x3 cell neighborhood for one cell."""

    cell_x, cell_y, cell_z = cell
    return tuple(
        (cell_x + dx, cell_y + dy, cell_z + dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    )


def build_residue_contexts(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
    include_ligands: bool,
) -> tuple[ResidueContext, ...]:
    """Return diagnostic residue contexts for the structure."""

    return bind_residue_contexts(
        structure,
        build_residue_context_bases(
            structure,
            component_library=component_library,
            include_ligands=include_ligands,
        ),
    )


def build_residue_context_bases(
    structure: ProteinStructure,
    *,
    component_library: ComponentLibrary,
    include_ligands: bool,
    polar_chemistry: PolarContactChemistry | None = None,
) -> tuple[_ResidueContextBasis, ...]:
    """Interpret residue chemistry before binding candidate coordinates.

    Parameters
    ----------
    structure : ProteinStructure
        Complete canonical graph.
    component_library : ComponentLibrary
        Active component definitions.
    include_ligands : bool
        Whether retained non-polymer residues are included.
    polar_chemistry : PolarContactChemistry or None
        Optional interpretation of these exact graph and library inputs.

    Returns
    -------
    tuple
        Residue bases sharing one validated chemical interpretation.

    Raises
    ------
    ValueError
        Supplied polar chemistry belongs to different inputs.
    """

    if polar_chemistry is None:
        polar_chemistry = PolarContactChemistry(
            structure.constitution, structure.topology, component_library
        )
    elif not polar_chemistry.matches_inputs(
        structure.constitution, structure.topology, component_library
    ):
        raise ValueError("polar chemistry must match the graph and component library")

    bases: list[_ResidueContextBasis] = []
    for chain_index, chain_site in enumerate(structure.constitution.chains):
        for residue_index, residue_site in enumerate(chain_site.residues):
            residue_slot_index = structure.constitution.residue_index(
                residue_site.residue_id
            )
            bases.append(
                _ResidueContextBasis(
                    residue_site=residue_site,
                    template=component_library.get(residue_site.component_id),
                    domain=ContactDomain.POLYMER,
                    chain_index=chain_index,
                    residue_index=residue_index,
                    residue_slot_index=residue_slot_index.value,
                    polar_chemistry=polar_chemistry,
                )
            )

    if include_ligands:
        for ligand_site in structure.constitution.ligands:
            residue_slot_index = structure.constitution.residue_index(
                ligand_site.residue_id
            )
            bases.append(
                _ResidueContextBasis(
                    residue_site=ligand_site,
                    template=component_library.get(ligand_site.component_id),
                    domain=ContactDomain.RETAINED_NON_POLYMER,
                    chain_index=None,
                    residue_index=None,
                    residue_slot_index=residue_slot_index.value,
                    polar_chemistry=polar_chemistry,
                )
            )

    return tuple(bases)


def build_atom_site_bases(
    residue_context_bases: tuple[_ResidueContextBasis, ...],
    *,
    policy: ClashPolicy,
) -> tuple[_AtomSiteBasis, ...]:
    """Return coordinate-independent atom-site metadata for one clash basis."""

    atom_site_bases: list[_AtomSiteBasis] = []
    for residue_context_index, residue_context_basis in enumerate(
        residue_context_bases
    ):
        for atom_site in residue_context_basis.residue_site.atom_sites:
            if not policy.include_hydrogens and atom_site.is_hydrogen():
                continue

            atom_site_bases.append(
                _AtomSiteBasis(
                    residue_context_index=residue_context_index,
                    atom_name=atom_site.name,
                    element=atom_site.element,
                )
            )

    return tuple(atom_site_bases)


def bind_residue_contexts(
    structure: ProteinStructure,
    residue_context_bases: tuple[_ResidueContextBasis, ...],
) -> tuple[ResidueContext, ...]:
    """Bind coordinate-independent residue context bases to current geometry."""

    peptide_neighbor_ids_by_basis_index = _peptide_neighbor_ids_by_basis_index(
        structure,
        residue_context_bases,
    )
    contexts: list[ResidueContext] = []
    cap_run = active_peptide_ports()
    for basis_index, basis in enumerate(residue_context_bases):
        junction = None
        if (
            basis.domain is ContactDomain.RETAINED_NON_POLYMER
            and basis.residue_site.component_id in PEPTIDE_CAP_COMPONENT_IDS
        ):
            cap = observe_linked_peptide_cap(structure, basis.residue_site)
            if cap is not None and cap.partner is not None and cap.link_is_realized():
                local = AtomRef(
                    cap.residue_id, "C" if cap.component_id == "ACE" else "N"
                )
                bond = structure.topology.bond_between(
                    structure.constitution.atom_index(local),
                    structure.constitution.atom_index(cap.partner),
                )
                if bond is not None and (
                    bond.provenance is BondProvenance.REPAIR_INFERRED
                    or (
                        cap_run is not None and cap_run.reserves(structure, cap.partner)
                    )
                ):
                    junction = (local, cap.partner)
        residue_geometry = structure.geometry.residue_geometry(
            constitution=structure.constitution,
            residue_index=ResidueIndex(basis.residue_slot_index),
        )
        contexts.append(
            ResidueContext(
                residue_site=basis.residue_site,
                residue_geometry=residue_geometry,
                template=basis.template,
                domain=basis.domain,
                chain_index=basis.chain_index,
                residue_index=basis.residue_index,
                polar_chemistry=basis.polar_chemistry,
                cap_junction=junction,
                unusable_atoms=unresolved_atom_names(
                    structure, basis.residue_site.residue_id
                ),
                peptide_neighbor_residue_ids=peptide_neighbor_ids_by_basis_index[
                    basis_index
                ],
            )
        )

    return tuple(contexts)


def _peptide_neighbor_ids_by_basis_index(
    structure: ProteinStructure,
    residue_context_bases: tuple[_ResidueContextBasis, ...],
) -> tuple[frozenset[ResidueId], ...]:
    """Return canonical peptide-neighbor ids for each residue context basis."""

    neighbor_ids_by_basis_index: list[set[ResidueId]] = [
        set() for _basis in residue_context_bases
    ]
    basis_index_by_chain_residue: dict[tuple[int, int], int] = {}
    for basis_index, basis in enumerate(residue_context_bases):
        if basis.domain is not ContactDomain.POLYMER:
            continue
        if basis.chain_index is None or basis.residue_index is None:
            continue

        basis_index_by_chain_residue[(basis.chain_index, basis.residue_index)] = (
            basis_index
        )

    for (
        chain_index,
        left_residue_index,
    ), left_basis_index in basis_index_by_chain_residue.items():
        right_basis_index = basis_index_by_chain_residue.get(
            (chain_index, left_residue_index + 1)
        )
        if right_basis_index is None:
            continue

        left_basis = residue_context_bases[left_basis_index]
        right_basis = residue_context_bases[right_basis_index]
        if not are_peptide_adjacent(
            left_basis.residue_site,
            right_basis.residue_site,
            structure=structure,
        ):
            continue

        neighbor_ids_by_basis_index[left_basis_index].add(right_basis.residue_id)
        neighbor_ids_by_basis_index[right_basis_index].add(left_basis.residue_id)

    return tuple(
        frozenset(neighbor_ids) for neighbor_ids in neighbor_ids_by_basis_index
    )


def build_projected_residue_contexts(
    structure: ProteinStructure,
    *,
    residue_ids: tuple[ResidueId, ...],
    component_library: ComponentLibrary,
    include_ligands: bool,
    polar_chemistry: PolarContactChemistry | None = None,
) -> tuple[ResidueContext, ...]:
    """Bind current coordinates for a residue-id projection.

    Parameters
    ----------
    structure : ProteinStructure
        Complete canonical graph and current coordinates.
    residue_ids : tuple[ResidueId, ...]
        Residues to include.
    component_library : ComponentLibrary
        Active component definitions.
    include_ligands : bool
        Whether retained non-polymer residues are included.
    polar_chemistry : PolarContactChemistry or None
        Optional interpretation of these exact graph and library inputs.

    Returns
    -------
    tuple[ResidueContext, ...]
        Selected residue contexts in structure order.

    Raises
    ------
    ValueError
        Supplied polar chemistry belongs to different inputs.
    """

    selected_residue_ids = frozenset(residue_ids)
    return bind_residue_contexts(
        structure,
        tuple(
            basis
            for basis in build_residue_context_bases(
                structure,
                component_library=component_library,
                include_ligands=include_ligands,
                polar_chemistry=polar_chemistry,
            )
            if basis.residue_id in selected_residue_ids
        ),
    )


def _unavailable_atoms(
    contexts: tuple[ResidueContext, ...], policy: ClashPolicy
) -> frozenset[AtomRef]:
    return frozenset(
        AtomRef(context.residue_id, atom.name)
        for context in contexts
        if context.unusable_atoms
        for atom in context.residue_site.atom_sites
        if atom.name in context.unusable_atoms
        and (policy.include_hydrogens or not atom.is_hydrogen())
    )


def build_atom_sites(
    residue_contexts: tuple[ResidueContext, ...],
    *,
    policy: ContactPairPolicy,
    candidate_cell_size_angstrom: float,
) -> tuple[AtomSite, ...]:
    """Return atom sites considered by the clash detector."""

    atom_sites: list[AtomSite] = []
    for context in residue_contexts:
        residue_site = context.residue_site
        residue_geometry = context.residue_geometry
        for atom_site in residue_site.atom_sites:
            if atom_site.name in context.unusable_atoms:
                continue
            if not policy.include_hydrogens and atom_site.is_hydrogen():
                continue

            atom_sites.append(
                AtomSite(
                    atom_name=atom_site.name,
                    element=atom_site.element,
                    geometry=residue_geometry.atom_geometry(atom_site.name),
                    context=context,
                    grid_cell_size_angstrom=candidate_cell_size_angstrom,
                )
            )

    return tuple(atom_sites)


def _atom_site_elements_from_residue_contexts(
    residue_contexts: tuple[ResidueContext, ...],
    *,
    policy: ContactPairPolicy,
) -> frozenset[str]:
    """Return atom elements considered by the clash detector."""

    return frozenset(
        atom_site.element
        for context in residue_contexts
        for atom_site in context.residue_site.atom_sites
        if policy.include_hydrogens or not atom_site.is_hydrogen()
    )


def should_consider_pair(
    left_site: AtomSite,
    right_site: AtomSite,
    *,
    policy: ContactPairPolicy,
) -> bool:
    """Return whether one atom pair should enter clash evaluation."""

    if not policy.include_ligands and (
        left_site.domain.excluded_when_ligands_are_disabled()
        or right_site.domain.excluded_when_ligands_are_disabled()
    ):
        return False

    return not (
        not policy.include_hydrogen_hydrogen
        and (left_site.is_hydrogen() and right_site.is_hydrogen())
    )


def cap_junction_bond_hops(
    cap: AtomSite, flank: AtomSite, junction: tuple[AtomRef, AtomRef]
) -> int | None:
    """Count bonds through a verified cap junction, using only residue-local paths."""
    if (
        cap.residue_id != junction[0].residue_id
        or flank.residue_id != junction[1].residue_id
    ):
        return None
    chemistry = cap.context.polar_chemistry
    p = chemistry.bond_hop_distance(cap.atom_ref(), junction[0])
    q = chemistry.bond_hop_distance(flank.atom_ref(), junction[1])
    return None if p is None or q is None else p + 1 + q


def should_ignore_pair(
    left_site: AtomSite,
    right_site: AtomSite,
    *,
    policy: ContactPairPolicy,
) -> bool:
    """Return whether one atom pair should be ignored as bonded or near-bonded."""

    cap, flank = (
        (left_site, right_site)
        if left_site.context.cap_junction is not None
        else (right_site, left_site)
    )
    junction = cap.context.cap_junction
    if junction is not None:
        hops = cap_junction_bond_hops(cap, flank, junction)
        if hops is not None and hops <= policy.ignore_adjacent_polymer_bond_hops:
            return True

    return clash_topology_rules.should_ignore_pair(
        cast(clash_topology_rules.ClashTopologyAtomSite, left_site),
        cast(clash_topology_rules.ClashTopologyAtomSite, right_site),
        policy=cast(clash_topology_rules.ClashTopologyPolicy, policy),
    )


def same_residue_bond_hops(
    left_site: AtomSite,
    right_site: AtomSite,
) -> int | None:
    """Return residue-local hops from canonical and supported projected bonds."""

    return clash_topology_rules.same_residue_bond_hops(
        cast(clash_topology_rules.ClashTopologyAtomSite, left_site),
        cast(clash_topology_rules.ClashTopologyAtomSite, right_site),
    )


def adjacent_polymer_bond_hops(
    left_site: AtomSite,
    right_site: AtomSite,
) -> int | None:
    """Return bond hops for atom sites across one peptide bond if available."""

    return clash_topology_rules.adjacent_polymer_bond_hops(
        cast(clash_topology_rules.ClashTopologyAtomSite, left_site),
        cast(clash_topology_rules.ClashTopologyAtomSite, right_site),
    )


def atom_to_named_backbone_hops(
    site: AtomSite,
    *,
    target_atom_name: str,
) -> int | None:
    """Return bond hops from one atom site to a named backbone heavy atom."""

    return clash_topology_rules.atom_to_named_backbone_hops(
        cast(clash_topology_rules.ClashTopologyAtomSite, site),
        target_atom_name=target_atom_name,
    )


def probable_hydrogen_bond(
    left_site: AtomSite,
    right_site: AtomSite,
    pair_distance: float,
) -> bool:
    """Return whether one H-involving pair is plausibly a hydrogen bond."""

    return clash_topology_rules.probable_hydrogen_bond(
        cast(clash_topology_rules.ClashTopologyAtomSite, left_site),
        cast(clash_topology_rules.ClashTopologyAtomSite, right_site),
        pair_distance,
    )
