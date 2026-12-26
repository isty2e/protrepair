"""Assessment, selection, and materialization for local refinement."""

from dataclasses import replace
from time import perf_counter

from protrepair.diagnostics.clashes import ClashPolicy, prepare_clash_detection_basis
from protrepair.diagnostics.junction_geometry import assess_focused_contacts
from protrepair.errors import RefinementError
from protrepair.transformer.artifacts import RegionTransformationResult
from protrepair.transformer.dependent_hydrogen import (
    revalidate_dependent_hydrogens_after_refinement,
)
from protrepair.transformer.refinement.acceptance import (
    AssessedRefinementResult,
    assess_refinement_result,
    refinement_acceptance_metrics,
    refinement_metrics_order_key,
)
from protrepair.transformer.refinement.candidate_selection import (
    assessed_refinement_candidate_order_key,
    materialize_assessed_refinement_candidate,
)
from protrepair.transformer.refinement.local_pipeline.candidates import (
    AssessedRefinementBatch,
    AssessedRefinementCandidate,
    BeforeMetricsCache,
    ExecutedRefinementBatch,
    ExecutedRefinementCandidate,
    ExecutedRelaxation,
    RefinementExecutionBatch,
    SelectedRefinementCandidate,
)
from protrepair.transformer.refinement.local_pipeline.request import (
    LocalRefinementRequest,
)
from protrepair.transformer.refinement.observations import RefinementObservationQuery
from protrepair.transformer.refinement.result import LocalRefinementResult
from protrepair.transformer.refinement.speculative_planning import (
    EvaluatedSpeculativeProposal,
    SpeculativeAdoptionDecision,
)


def execute_refinement_candidate_batch(
    batch: RefinementExecutionBatch,
    *,
    request: LocalRefinementRequest,
) -> ExecutedRefinementBatch:
    """Execute primary candidates without the assessment-gated rescue."""

    return batch.execute(request=request)


def execute_and_assess_refinement_candidate_batch(
    batch: RefinementExecutionBatch,
    *,
    request: LocalRefinementRequest,
) -> tuple[AssessedRefinementBatch, float, float]:
    """Assess prepared starts, rescuing stalled preparation from the input."""

    before_metrics_cache: BeforeMetricsCache = {}
    assessed_batch, backend_runtime_ms, assessment_runtime_ms, shortcut_taken = (
        _execute_and_assess_primary_candidates(
            batch, request=request, before_metrics_cache=before_metrics_cache
        )
    )
    if (
        not shortcut_taken
        and batch.original_start is not None
        and (
            request.context.source_snapshot.structure.constitution.waters
            or not _has_parent_improvement(assessed_batch)
        )
    ):
        rescue_batch, rescue_backend_ms, rescue_assessment_ms, _ = (
            _execute_and_assess_primary_candidates(
                RefinementExecutionBatch(candidates=(batch.original_start,)),
                request=request,
                before_metrics_cache=before_metrics_cache,
            )
        )
        assessed_batch = assessed_batch.followed_by(rescue_batch)
        backend_runtime_ms += rescue_backend_ms
        assessment_runtime_ms += rescue_assessment_ms

    return assessed_batch, backend_runtime_ms, assessment_runtime_ms


def _execute_and_assess_primary_candidates(
    batch: RefinementExecutionBatch,
    *,
    request: LocalRefinementRequest,
    before_metrics_cache: BeforeMetricsCache,
) -> tuple[AssessedRefinementBatch, float, float, bool]:
    """Run a primary stage and report whether its parser shortcut was taken."""

    backend_execution_runtime_ms = 0.0
    assessment_runtime_ms = 0.0
    discrete_candidate = batch.discrete_parser_preconditioning_candidate()
    if discrete_candidate is None:
        start = perf_counter()
        executed_batch = execute_refinement_candidate_batch(
            batch,
            request=request,
        )
        backend_execution_runtime_ms = (perf_counter() - start) * 1000.0

        start = perf_counter()
        assessed_batch = assess_refinement_candidate_batch(
            executed_batch,
            request=request,
            before_metrics_cache=before_metrics_cache,
        )
        assessment_runtime_ms = (perf_counter() - start) * 1000.0
        return (
            assessed_batch,
            backend_execution_runtime_ms,
            assessment_runtime_ms,
            False,
        )

    start = perf_counter()
    discrete_execution = discrete_candidate.execute_discrete_only()
    backend_execution_runtime_ms += (perf_counter() - start) * 1000.0

    start = perf_counter()
    discrete_assessment = assess_refinement_candidate(
        discrete_execution,
        request=request,
        before_metrics_cache=before_metrics_cache,
    )
    assessment_runtime_ms += (perf_counter() - start) * 1000.0
    if (
        not request.context.source_snapshot.structure.constitution.waters
        and discrete_parser_preconditioning_short_circuits(discrete_assessment)
    ):
        return (
            AssessedRefinementBatch(
                evaluated_proposals=(discrete_assessment,),
            ),
            backend_execution_runtime_ms,
            assessment_runtime_ms,
            True,
        )

    remaining_batch = batch.without_candidate(discrete_candidate)
    start = perf_counter()
    remaining_executed_batch = execute_refinement_candidate_batch(
        remaining_batch,
        request=request,
    )
    backend_execution_runtime_ms += (perf_counter() - start) * 1000.0

    start = perf_counter()
    remaining_assessed_batch = assess_refinement_candidate_batch(
        remaining_executed_batch,
        request=request,
        before_metrics_cache=before_metrics_cache,
    )
    assessment_runtime_ms += (perf_counter() - start) * 1000.0
    return (
        AssessedRefinementBatch(
            evaluated_proposals=(discrete_assessment,),
        ).followed_by(remaining_assessed_batch),
        backend_execution_runtime_ms,
        assessment_runtime_ms,
        False,
    )


def discrete_parser_preconditioning_short_circuits(
    assessment: AssessedRefinementCandidate,
) -> bool:
    """Return whether a discrete parser repair makes FF execution unnecessary."""

    if not assessment.evaluation.is_accepted():
        return False

    before_metrics = assessment.evaluation.before_metrics
    after_metrics = assessment.evaluation.after_metrics
    before_parser_compatibility = before_metrics.parser_compatibility
    after_parser_compatibility = after_metrics.parser_compatibility
    return before_parser_compatibility.rdkit_sanitize_readable is False and (
        after_parser_compatibility.rdkit_sanitize_readable is not False
        or after_parser_compatibility.extra_heavy_proximity_bond_count == 0
    )


def assess_refinement_candidate(
    candidate: ExecutedRefinementCandidate,
    *,
    request: LocalRefinementRequest,
    before_metrics_cache: BeforeMetricsCache,
) -> AssessedRefinementCandidate:
    """Compare one executed pose with its own fallback.

    Parameters
    ----------
    candidate : ExecutedRefinementCandidate
        Trial, proposal scope and fallback structure.
    request : LocalRefinementRequest
        Libraries and prepared diagnostics for the batch.
    before_metrics_cache : BeforeMetricsCache
        Fallback metrics shared only within this request and assessment run.

    Returns
    -------
    AssessedRefinementCandidate
        Execution and adoption verdict before materialization.
    """
    selected_scope = candidate.proposal.context.atom_input.as_scope()
    query = request.observation_query(selected_scope)
    fallback = candidate.proposal.fallback_structure
    cache_key = (id(fallback), selected_scope)
    before_metrics = before_metrics_cache.get(cache_key)
    if before_metrics is None:
        before_metrics = refinement_acceptance_metrics(query.observe(fallback))
        before_metrics_cache[cache_key] = before_metrics

    after_metrics = refinement_acceptance_metrics(
        query.observe(candidate.outcome.refined_structure)
    )
    evaluation = assess_refinement_result(
        selected_scope,
        candidate.outcome,
        before_metrics=before_metrics,
        after_metrics=after_metrics,
    )
    if not evaluation.is_accepted() and isinstance(candidate, ExecutedRelaxation):
        evaluation = _try_shorter_steps(candidate, query, evaluation)
    return EvaluatedSpeculativeProposal(execution=candidate, evaluation=evaluation)


def _try_shorter_steps(
    candidate: ExecutedRelaxation,
    query: RefinementObservationQuery,
    rejection: AssessedRefinementResult,
) -> AssessedRefinementResult:
    before = rejection.before_metrics
    fallback = candidate.proposal.fallback_structure
    baseline = None
    for step, projected in candidate.shorter_steps():
        after = refinement_acceptance_metrics(
            query.observe(projected.refined_structure)
        )
        if (
            after.whole_structure_rdkit_sanitize_readable is False
            or after.focus_geometry_outlier_count > before.focus_geometry_outlier_count
        ):
            continue
        assessed = assess_refinement_result(
            candidate.proposal.context.atom_input.as_scope(),
            projected,
            before_metrics=before,
            after_metrics=after,
        )
        if not assessed.is_accepted():
            continue

        # Aggregate ranking must not trade one colliding pair for another.
        if baseline is None:
            all_atoms = prepare_clash_detection_basis(
                fallback,
                component_library=query.component_library,
                policy=ClashPolicy(
                    include_hydrogen_hydrogen=True, include_ligands=True
                ),
            )
            original = assess_focused_contacts(
                fallback,
                component_library=query.component_library,
                focus_residue_ids=query.focus_residue_ids,
                clash_basis=all_atoms,
            ).steric
            baseline = all_atoms, original.unavailable, original.overlaps_by_pair()
        basis, unavailable, depths = baseline
        final = assess_focused_contacts(
            projected.refined_structure,
            component_library=query.component_library,
            focus_residue_ids=query.focus_residue_ids,
            clash_basis=basis,
        ).steric
        if final.unavailable - unavailable or any(
            depth > depths.get(pair, 0.0)
            for pair, depth in final.overlaps_by_pair().items()
        ):
            continue
        return replace(assessed, shortened_step=step)
    return rejection


def assess_refinement_candidate_batch(
    batch: ExecutedRefinementBatch,
    *,
    request: LocalRefinementRequest,
    before_metrics_cache: BeforeMetricsCache | None = None,
) -> AssessedRefinementBatch:
    """Assess all successfully executed candidates as one batch."""

    active_before_metrics_cache = (
        {} if before_metrics_cache is None else before_metrics_cache
    )

    return AssessedRefinementBatch(
        evaluated_proposals=tuple(
            assess_refinement_candidate(
                candidate,
                request=request,
                before_metrics_cache=active_before_metrics_cache,
            )
            for candidate in batch.executions
        ),
        execution_errors=batch.errors,
        relaxation_executions=tuple(
            execution
            for candidate in batch.executions
            for execution in LocalRefinementResult.observed_executions(
                candidate.outcome
            )
        ),
    )


def _has_parent_improvement(batch: AssessedRefinementBatch) -> bool:
    """Return whether a retained endpoint strictly improves its request parent."""

    return any(
        assessed_refinement_candidate_order_key(candidate.evaluation)
        < refinement_metrics_order_key(candidate.evaluation.before_metrics)
        for candidate in batch.evaluated_proposals
    )


def select_refinement_candidate(
    batch: AssessedRefinementBatch,
) -> SelectedRefinementCandidate:
    """Return the best assessed candidate or raise the first execution error."""

    if not batch.evaluated_proposals:
        if batch.execution_errors:
            raise batch.execution_errors[0]

        raise RefinementError("local refinement produced no executable candidates")

    best_candidate = min(
        batch.evaluated_proposals,
        key=lambda candidate: assessed_refinement_candidate_order_key(
            candidate.evaluation
        ),
    )
    return SpeculativeAdoptionDecision.adopt(best_candidate)


def materialize_selected_refinement_candidate(
    selected_candidate: SelectedRefinementCandidate,
    *,
    request: LocalRefinementRequest,
) -> RegionTransformationResult:
    """Materialize the selected assessed candidate into one final result."""

    candidate = selected_candidate.require_candidate()
    materialized_result = materialize_assessed_refinement_candidate(
        candidate.evaluation,
        original_structure=candidate.execution.proposal.fallback_structure,
        pre_backend_moved_atom_indices=(
            candidate.execution.proposal.lineage.moved_atom_indices()
        ),
    )
    if not candidate.evaluation.is_accepted():
        return materialized_result

    return revalidate_dependent_hydrogens_after_refinement(
        materialized_result,
        query=request.observation_query(
            candidate.execution.proposal.context.atom_input.as_scope()
        ),
        current_metrics=candidate.evaluation.after_metrics,
        retained_non_polymer_chemistry_evidence=(
            request.retained_non_polymer_chemistry_evidence
        ),
    )
