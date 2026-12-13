"""Assessment, selection, and materialization for local refinement."""

from dataclasses import replace
from time import perf_counter

from protrepair.diagnostics.water_contacts import stationary_water_refusal
from protrepair.errors import RefinementError
from protrepair.transformer.artifacts import RegionTransformationResult
from protrepair.transformer.continuous.result import ContinuousRelaxationResult
from protrepair.transformer.dependent_hydrogen import (
    revalidate_dependent_hydrogens_after_refinement,
)
from protrepair.transformer.refinement.acceptance import (
    AssessedRefinementResult,
    RefinementAcceptanceVerdict,
    assess_refinement_result,
    coordinate_trial_refusal,
    frame_refusal,
    product_regression,
    product_rejection,
    refinement_acceptance_metrics,
    refinement_metrics_order_key,
)
from protrepair.transformer.refinement.candidate_selection import (
    include_preparation_moves,
    materialize_assessed_refinement_candidate,
    parser_repair_suffices,
    prefer_hydrogen_update,
    retry_from_parent,
    shorter_step_fractions,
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
from protrepair.transformer.refinement.observations import ProductEvidence
from protrepair.transformer.refinement.result import (
    LocalRefinementResult,
    ShortenedStep,
)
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
        and retry_from_parent(p.evaluation for p in assessed_batch.evaluated_proposals)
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
    if parser_repair_suffices(discrete_assessment.evaluation):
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
    if cache_key not in before_metrics_cache:
        before_metrics_cache[cache_key] = refinement_acceptance_metrics(
            query.observe(fallback)
        )
    before = before_metrics_cache[cache_key]
    native = candidate.outcome
    refusal = (
        native.native_refusal
        if isinstance(native, ContinuousRelaxationResult)
        else None
    ) or coordinate_trial_refusal(fallback, native)
    if refusal is not None:
        return EvaluatedSpeculativeProposal(
            execution=candidate,
            evaluation=AssessedRefinementResult(
                native,
                before,
                before,
                RefinementAcceptanceVerdict.REJECTED,
                rejection_issue=refusal,
            ),
        )

    def evaluate(trial: RegionTransformationResult) -> AssessedRefinementResult:
        pose = trial.refined_structure
        evaluation = assess_refinement_result(
            selected_scope,
            trial,
            before_metrics=before,
            after_metrics=refinement_acceptance_metrics(query.observe(pose)),
        )
        if not evaluation.is_accepted() or pose is fallback:
            return evaluation

        issue = stationary_water_refusal(
            fallback, pose, component_library=query.component_library
        ) or frame_refusal(pose, request.hydrogen_frames)
        if issue is None:
            baseline, observed = ProductEvidence.for_coordinate_trial(
                fallback, pose, query=query
            )
            reason = product_regression(baseline, observed)
            if reason is None:
                return evaluation
            issue = product_rejection(reason)
        return replace(
            evaluation,
            verdict=RefinementAcceptanceVerdict.REJECTED,
            rejection_issue=issue,
        )

    moves = candidate.proposal.lineage.moved_atom_indices()

    def with_hydrogen_alternative(
        trial: RegionTransformationResult,
        step: ShortenedStep | None = None,
    ) -> AssessedRefinementResult:
        pose = include_preparation_moves(trial, moves)
        original = evaluate(pose)
        if step is not None:
            original = replace(original, shortened_step=step)
        updated = revalidate_dependent_hydrogens_after_refinement(
            pose,
            query=query,
            current_metrics=original.after_metrics,
            retained_non_polymer_chemistry_evidence=request.retained_non_polymer_chemistry_evidence,
        )
        if updated is pose:
            return original
        # The step energy belongs only to the unmodified coordinates.
        return prefer_hydrogen_update(original, evaluate(updated))

    evaluation = with_hydrogen_alternative(candidate.outcome)
    if isinstance(candidate, ExecutedRelaxation):
        errors = []
        for sample in candidate.shorter_steps(shorter_step_fractions(evaluation)):
            if isinstance(sample, RefinementError):
                errors.append(sample)
                continue
            step, projected = sample
            alternate = with_hydrogen_alternative(projected, step)
            if alternate.is_accepted():
                evaluation = alternate
                break
        if errors:
            evaluation = replace(evaluation, scoring_errors=tuple(errors))
    return EvaluatedSpeculativeProposal(execution=candidate, evaluation=evaluation)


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


def select_refinement_candidate(
    batch: AssessedRefinementBatch,
) -> SelectedRefinementCandidate:
    """Return the best assessed candidate or raise the first execution error."""

    if not batch.evaluated_proposals:
        if batch.execution_errors:
            raise batch.execution_errors[0]

        raise RefinementError("local refinement produced no executable candidates")

    proposals = batch.evaluated_proposals
    # Only if every trial failed do we need a refusal to explain the fallback.
    best_candidate = min(
        (p for p in proposals if p.evaluation.is_accepted()),
        key=lambda p: refinement_metrics_order_key(p.evaluation.after_metrics),
        default=proposals[0],
    )
    return SpeculativeAdoptionDecision.adopt(best_candidate)


def materialize_selected_refinement_candidate(
    selected_candidate: SelectedRefinementCandidate,
) -> RegionTransformationResult:
    """Materialize the selected assessed candidate into one final result."""

    candidate = selected_candidate.require_candidate()
    return materialize_assessed_refinement_candidate(
        candidate.evaluation,
        original_structure=candidate.execution.proposal.fallback_structure,
    )
