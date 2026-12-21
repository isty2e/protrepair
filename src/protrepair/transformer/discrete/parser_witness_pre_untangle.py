"""Topology-preserving pre-untangle for parser-witness local refinement."""

from dataclasses import dataclass, field, replace

from protrepair.chemistry.component.library import ComponentLibrary
from protrepair.diagnostics.clashes import (
    ClashDetectionBasis,
    prepare_clash_detection_basis,
)
from protrepair.diagnostics.near_covalent import (
    NearCovalentContactBasis,
    prepare_near_covalent_contact_basis,
)
from protrepair.diagnostics.parser_readability import (
    RDKitKnownBondLookup,
    RDKitProximityBondCluster,
    prepare_rdkit_no_conect_known_bond_lookup,
    rdkit_no_conect_extra_proximity_bond_clusters,
)
from protrepair.io.pdb_projection import (
    RDKitNoConectPDBBlockProjector,
    prepare_rdkit_no_conect_pdb_block_projector,
)
from protrepair.scope import ResidueSetScope
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.snapshot import ProteinStructureSnapshot
from protrepair.transformer.atom_input import AtomInput
from protrepair.transformer.base import DeterministicContextOperation
from protrepair.transformer.context import ProteinTransformationContext
from protrepair.transformer.discrete import (
    parser_witness_pre_untangle_materialization as parser_materialization,
)
from protrepair.transformer.discrete.parser_witness_pre_untangle_scoring import (
    ParserWitnessContactAssessmentBasis,
    parser_extra_heavy_proximity_bond_count_for_structure,
    parser_witness_pre_untangle_candidate_rank,
    parser_witness_pre_untangle_score_from_context,
    parser_witness_scoring_context,
)
from protrepair.transformer.discrete.parser_witness_pre_untangle_types import (
    MeasuredRotatedSidechainCandidate,
    ParserWitnessPreUntangleCandidate,
    ParserWitnessPreUntangleCandidateRank,
    ParserWitnessPreUntangleScore,
    ParserWitnessScoringContext,
    RankedRotatedSidechainCandidate,
    RotatedSidechainPayload,
    SidechainRootRotationPlan,
)

PARSER_WITNESS_PRE_UNTANGLE_PRIMARY_ANGLE_DEGREES = (-30, 30, -20, 20, -10, 10)
PARSER_WITNESS_PRE_UNTANGLE_EXTENDED_ANGLE_DEGREES = (
    -90,
    90,
    -75,
    75,
    -60,
    60,
    -45,
    45,
)
PARSER_WITNESS_PRE_UNTANGLE_MAX_PASSES = 3


@dataclass(slots=True)
class _ParserWitnessContactBasisCache:
    """Lazily share structure-wide contact facts across cluster searches."""

    component_library: ComponentLibrary
    initial_clash_basis: ClashDetectionBasis | None = None
    _prepared_bases: tuple[ClashDetectionBasis, NearCovalentContactBasis] | None = (
        field(default=None, init=False, repr=False)
    )

    def basis_for(
        self,
        structure: ProteinStructure,
        cluster: RDKitProximityBondCluster,
    ) -> ParserWitnessContactAssessmentBasis:
        """Return one cluster view, preparing shared facts on first demand."""

        prepared_bases = self._prepared_bases
        if prepared_bases is None:
            clash_basis = self.initial_clash_basis
            clash_basis = (
                prepare_clash_detection_basis(
                    structure,
                    component_library=self.component_library,
                )
                if clash_basis is None
                else clash_basis
            )
            if not clash_basis.is_compatible_with(structure):
                raise ValueError(
                    "parser-witness contact cache requires a matching clash basis"
                )
            near_covalent_basis = prepare_near_covalent_contact_basis(
                structure,
                pair_policy=clash_basis.policy,
            )
            prepared_bases = (clash_basis, near_covalent_basis)
            self._prepared_bases = prepared_bases
        else:
            clash_basis, near_covalent_basis = prepared_bases
            near_covalent_basis.require_compatible_structure(structure)

        return ParserWitnessContactAssessmentBasis.from_bases(
            cluster,
            clash_basis=clash_basis,
            near_covalent_basis=near_covalent_basis,
        )


@dataclass(frozen=True, slots=True)
class _ParserWitnessPreUntangleSearchSession:
    """Private search session for one parser-witness cluster and baseline."""

    snapshot: ProteinStructureSnapshot
    atom_input: AtomInput
    cluster: RDKitProximityBondCluster
    component_library: ComponentLibrary
    clash_basis: ClashDetectionBasis | None = None
    baseline_extra_heavy_proximity_bond_count: int | None = None
    baseline_rank: ParserWitnessPreUntangleCandidateRank | None = None
    known_bond_lookup: RDKitKnownBondLookup | None = None
    pdb_block_projector: RDKitNoConectPDBBlockProjector | None = None
    contact_basis_cache: _ParserWitnessContactBasisCache | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    contact_assessment_basis: ParserWitnessContactAssessmentBasis | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    def resolved_contact_assessment_basis(
        self,
    ) -> ParserWitnessContactAssessmentBasis:
        """Return contact facts cached for this cluster search session."""

        contact_assessment_basis = self.contact_assessment_basis
        if contact_assessment_basis is None:
            contact_assessment_basis = (
                ParserWitnessContactAssessmentBasis.prepare(
                    self.snapshot.structure,
                    self.cluster,
                    component_library=self.component_library,
                    clash_basis=self.clash_basis,
                )
                if self.contact_basis_cache is None
                else self.contact_basis_cache.basis_for(
                    self.snapshot.structure,
                    self.cluster,
                )
            )
            object.__setattr__(
                self,
                "contact_assessment_basis",
                contact_assessment_basis,
            )

        return contact_assessment_basis

    def build_ranked_candidate(self) -> RankedRotatedSidechainCandidate | None:
        """Return the best ranked torsion move for this search session."""

        atom_input = self.atom_input
        if not _context_can_pre_untangle_parser_witness(atom_input):
            return None

        selected_residue_ids = frozenset(atom_input.referenced_residue_ids())
        if not set(self.cluster.residue_ids) <= selected_residue_ids:
            return None

        scoring_context = parser_witness_scoring_context(
            self.snapshot.structure,
            self.cluster,
        )
        baseline_score = parser_witness_pre_untangle_score_from_context(scoring_context)
        plans = parser_materialization.deduplicated_sidechain_root_rotation_plans(
            self.snapshot.structure,
            self.cluster,
            component_library=self.component_library,
        )
        if not plans:
            return None

        baseline_rank = self.normalized_baseline_rank(
            baseline_score=baseline_score,
        )
        for angle_degrees_group, exhaustive in (
            (
                PARSER_WITNESS_PRE_UNTANGLE_PRIMARY_ANGLE_DEGREES,
                False,
            ),
            (
                PARSER_WITNESS_PRE_UNTANGLE_EXTENDED_ANGLE_DEGREES,
                True,
            ),
        ):
            candidates = self.ranked_candidates_for_angle_group(
                plans=plans,
                angle_degrees_group=angle_degrees_group,
                exhaustive=exhaustive,
                scoring_context=scoring_context,
                baseline_score=baseline_score,
                baseline_rank=baseline_rank,
            )
            if candidates:
                return min(
                    candidates,
                    key=lambda candidate: (
                        candidate.rank,
                        candidate.payload.plan.residue_site.residue_id.display_token(),
                        candidate.payload.moved_atom_names,
                    ),
                )

        return None

    def normalized_baseline_rank(
        self,
        *,
        baseline_score: ParserWitnessPreUntangleScore,
    ) -> ParserWitnessPreUntangleCandidateRank:
        """Return the baseline rank for this pass and target score."""

        if (
            self.baseline_rank is not None
            and self.baseline_rank.target_score == baseline_score
        ):
            return self.baseline_rank

        return self.rank_structure(
            self.snapshot.structure,
            target_score=baseline_score,
            angle_degrees=0,
            parser_extra_heavy_proximity_bond_count=(
                self.baseline_extra_heavy_proximity_bond_count
            ),
        )

    def ranked_candidates_for_angle_group(
        self,
        *,
        plans: tuple[SidechainRootRotationPlan, ...],
        angle_degrees_group: tuple[int, ...],
        exhaustive: bool,
        scoring_context: ParserWitnessScoringContext,
        baseline_score: ParserWitnessPreUntangleScore,
        baseline_rank: ParserWitnessPreUntangleCandidateRank,
    ) -> tuple[RankedRotatedSidechainCandidate, ...]:
        """Return safe ranked pre-untangle candidates for one angle group."""

        payloads = self.improved_payloads_for_angle_group(
            plans=plans,
            angle_degrees_group=angle_degrees_group,
            scoring_context=scoring_context,
            baseline_score=baseline_score,
        )
        if not payloads:
            return ()

        if not exhaustive:
            payloads = (
                min(
                    payloads,
                    key=lambda payload: (
                        payload.score,
                        abs(payload.angle_degrees),
                        payload.angle_degrees,
                        payload.plan.residue_site.residue_id.display_token(),
                        payload.moved_atom_names,
                    ),
                ),
            )

        measured_candidates = self.measured_candidates_not_worse_than_baseline(
            payloads,
            baseline_rank=baseline_rank,
        )
        if not measured_candidates:
            return ()

        minimum_burden = min(
            measured.parser_extra_heavy_proximity_bond_count
            for measured in measured_candidates
        )
        candidates: list[RankedRotatedSidechainCandidate] = []
        for measured_candidate in measured_candidates:
            if (
                measured_candidate.parser_extra_heavy_proximity_bond_count
                != minimum_burden
            ):
                continue

            candidate = measured_candidate.candidate
            payload = measured_candidate.payload
            candidate_rank = self.rank_structure(
                candidate.structure,
                target_score=payload.score,
                angle_degrees=payload.angle_degrees,
                parser_extra_heavy_proximity_bond_count=(
                    measured_candidate.parser_extra_heavy_proximity_bond_count
                ),
            )
            if candidate_rank >= baseline_rank:
                continue

            candidates.append(
                RankedRotatedSidechainCandidate(
                    candidate=replace(
                        candidate,
                        parser_extra_heavy_proximity_bond_count=(
                            candidate_rank.parser_extra_heavy_proximity_bond_count
                        ),
                    ),
                    payload=payload,
                    rank=candidate_rank,
                )
            )

        return tuple(candidates)

    def improved_payloads_for_angle_group(
        self,
        *,
        plans: tuple[SidechainRootRotationPlan, ...],
        angle_degrees_group: tuple[int, ...],
        scoring_context: ParserWitnessScoringContext,
        baseline_score: ParserWitnessPreUntangleScore,
    ) -> tuple[RotatedSidechainPayload, ...]:
        """Return rotated payloads that improve the target witness score."""

        payloads: list[RotatedSidechainPayload] = []
        for plan in plans:
            for angle_degrees in angle_degrees_group:
                payload = parser_materialization.build_rotated_sidechain_payload(
                    scoring_context,
                    plan,
                    angle_degrees=angle_degrees,
                )
                if payload.score >= baseline_score:
                    continue

                payloads.append(payload)

        return tuple(payloads)

    def measured_candidates_not_worse_than_baseline(
        self,
        payloads: tuple[RotatedSidechainPayload, ...],
        *,
        baseline_rank: ParserWitnessPreUntangleCandidateRank,
    ) -> tuple[MeasuredRotatedSidechainCandidate, ...]:
        """Materialize payloads and keep those not worsening parser burden."""

        measured_candidates: list[MeasuredRotatedSidechainCandidate] = []
        for payload in payloads:
            candidate = parser_materialization.materialize_rotated_sidechain_candidate(
                self.snapshot.structure,
                payload,
            )
            parser_extra_heavy_proximity_bond_count = self.parser_burden(
                candidate.structure
            )
            if (
                parser_extra_heavy_proximity_bond_count
                > baseline_rank.parser_extra_heavy_proximity_bond_count
            ):
                continue

            measured_candidates.append(
                MeasuredRotatedSidechainCandidate(
                    candidate=candidate,
                    payload=payload,
                    parser_extra_heavy_proximity_bond_count=(
                        parser_extra_heavy_proximity_bond_count
                    ),
                )
            )

        return tuple(measured_candidates)

    def rank_structure(
        self,
        structure: ProteinStructure,
        *,
        target_score: ParserWitnessPreUntangleScore,
        angle_degrees: int,
        parser_extra_heavy_proximity_bond_count: int | None = None,
    ) -> ParserWitnessPreUntangleCandidateRank:
        """Return whole-candidate rank for one materialized structure."""

        return parser_witness_pre_untangle_candidate_rank(
            structure,
            self.cluster,
            target_score=target_score,
            angle_degrees=angle_degrees,
            component_library=self.component_library,
            clash_basis=self.clash_basis,
            contact_assessment_basis=self.resolved_contact_assessment_basis(),
            parser_extra_heavy_proximity_bond_count=(
                parser_extra_heavy_proximity_bond_count
            ),
            known_bond_lookup=self.known_bond_lookup,
            pdb_block_projector=self.pdb_block_projector,
        )

    def parser_burden(self, structure: ProteinStructure) -> int:
        """Return whole-structure parser proximity burden for one candidate."""

        return parser_extra_heavy_proximity_bond_count_for_structure(
            structure,
            component_library=self.component_library,
            known_bond_lookup=self.known_bond_lookup,
            pdb_block_projector=self.pdb_block_projector,
        )


class ParserWitnessPreUntangleTransformer(
    DeterministicContextOperation[ProteinStructureSnapshot]
):
    """Deterministically reduce parser-witness contacts before FF refinement."""

    def __init__(
        self,
        component_library: ComponentLibrary,
        *,
        clash_basis: ClashDetectionBasis | None = None,
        pdb_block_projector: RDKitNoConectPDBBlockProjector | None = None,
    ) -> None:
        self._component_library = component_library
        self._clash_basis = clash_basis
        self._pdb_block_projector = pdb_block_projector

    def is_applicable(
        self,
        context: ProteinTransformationContext,
    ) -> bool:
        """Return whether the current local domain can be pre-untangled."""

        if not _context_can_pre_untangle_parser_witness(context.atom_input):
            return False

        clusters = rdkit_no_conect_extra_proximity_bond_clusters(
            context.source_snapshot.structure.without_waters(),
            component_library=self._component_library,
        )
        return bool(_eligible_parser_witness_clusters(clusters, context.atom_input))

    def transform(
        self,
        context: ProteinTransformationContext,
    ) -> ProteinStructureSnapshot:
        """Return one snapshot after bounded parser-witness pre-untangling."""

        if not _context_can_pre_untangle_parser_witness(context.atom_input):
            return context.source_snapshot

        pdb_block_projector = self._pdb_block_projector
        if pdb_block_projector is None or not pdb_block_projector.can_render(
            context.source_snapshot.structure
        ):
            pdb_block_projector = prepare_rdkit_no_conect_pdb_block_projector(
                context.source_snapshot.structure.without_waters(),
            )
        parser_witness_clusters = rdkit_no_conect_extra_proximity_bond_clusters(
            context.source_snapshot.structure.without_waters(),
            component_library=self._component_library,
            pdb_block_projector=pdb_block_projector,
        )
        clusters = _eligible_parser_witness_clusters(
            parser_witness_clusters,
            context.atom_input,
        )
        if not clusters:
            return context.source_snapshot

        baseline_extra_heavy_proximity_bond_count = sum(
            len(cluster.bonds) for cluster in parser_witness_clusters
        )
        known_bond_lookup = prepare_rdkit_no_conect_known_bond_lookup(
            context.source_snapshot.structure.without_waters(),
            component_library=self._component_library,
        )
        contact_basis_cache = _ParserWitnessContactBasisCache(
            component_library=self._component_library,
            initial_clash_basis=self._clash_basis,
        )
        working_snapshot = context.source_snapshot
        for cluster in clusters:
            baseline_rank: ParserWitnessPreUntangleCandidateRank | None = None
            for _ in range(PARSER_WITNESS_PRE_UNTANGLE_MAX_PASSES):
                ranked_candidate = _ParserWitnessPreUntangleSearchSession(
                    snapshot=working_snapshot,
                    atom_input=context.atom_input,
                    cluster=cluster,
                    component_library=self._component_library,
                    clash_basis=self._clash_basis,
                    contact_basis_cache=contact_basis_cache,
                    baseline_extra_heavy_proximity_bond_count=(
                        baseline_extra_heavy_proximity_bond_count
                    ),
                    baseline_rank=baseline_rank,
                    known_bond_lookup=known_bond_lookup,
                    pdb_block_projector=pdb_block_projector,
                ).build_ranked_candidate()
                if ranked_candidate is None:
                    break

                working_snapshot = working_snapshot.with_structure(
                    ranked_candidate.candidate.structure
                )
                # The accepted pose is the zero-angle baseline for the next pass.
                baseline_rank = replace(
                    ranked_candidate.rank, absolute_angle_degrees=0, angle_degrees=0
                )
                baseline_extra_heavy_proximity_bond_count = (
                    baseline_rank.parser_extra_heavy_proximity_bond_count
                )

        return working_snapshot


def build_parser_witness_pre_untangle_candidate(
    snapshot: ProteinStructureSnapshot,
    atom_input: AtomInput,
    cluster: RDKitProximityBondCluster,
    *,
    component_library: ComponentLibrary,
    clash_basis: ClashDetectionBasis | None = None,
    baseline_extra_heavy_proximity_bond_count: int | None = None,
) -> ParserWitnessPreUntangleCandidate | None:
    """Return the best single torsion move for one parser-witness cluster."""

    ranked_candidate = _ParserWitnessPreUntangleSearchSession(
        snapshot=snapshot,
        atom_input=atom_input,
        cluster=cluster,
        component_library=component_library,
        clash_basis=clash_basis,
        baseline_extra_heavy_proximity_bond_count=(
            baseline_extra_heavy_proximity_bond_count
        ),
    ).build_ranked_candidate()
    if ranked_candidate is None:
        return None

    return ranked_candidate.candidate


def _context_can_pre_untangle_parser_witness(atom_input: AtomInput) -> bool:
    """Return whether one atom input is a safe parser-witness preconditioner scope."""

    selected_scope = atom_input.as_scope()
    return (
        atom_input.is_residuewise()
        and isinstance(selected_scope, ResidueSetScope)
        and len(selected_scope.residue_ids) > 1
    )


def _eligible_parser_witness_clusters(
    clusters: tuple[RDKitProximityBondCluster, ...],
    atom_input: AtomInput,
) -> tuple[RDKitProximityBondCluster, ...]:
    """Return candidate parser-witness clusters covered by selected residues."""

    selected_residue_ids = frozenset(atom_input.referenced_residue_ids())
    return tuple(
        cluster
        for cluster in clusters
        if set(cluster.residue_ids) <= selected_residue_ids
    )
