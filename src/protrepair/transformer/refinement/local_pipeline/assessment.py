"""Assessment, selection, and materialization for local refinement."""

from dataclasses import dataclass, field, replace
from time import perf_counter

from protrepair.diagnostics.water_contacts import stationary_water_refusal
from protrepair.errors import RefinementError
from protrepair.scope import Scope
from protrepair.transformer.artifacts import RegionTransformationResult
from protrepair.transformer.continuous.result import ContinuousRelaxationResult
from protrepair.transformer.dependent_hydrogen import (
    revalidate_dependent_hydrogens_after_refinement,
)
from protrepair.transformer.refinement.acceptance import (
    AssessedRefinementResult,
    RefinementAcceptanceMetrics,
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
    ExecutedRefinementBatch,
    ExecutedRefinementCandidate,
    ExecutedRelaxation,
    RefinementExecutionBatch,
    SelectedRefinementCandidate,
)
from protrepair.transformer.refinement.local_pipeline.request import (
    LocalRefinementRequest,
)
from protrepair.transformer.refinement.observations import CoordinateTrialSeries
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


@dataclass(slots=True)
class _Baseline:
    trials: CoordinateTrialSeries
    focused: dict[Scope, RefinementAcceptanceMetrics] = field(default_factory=dict)


class _BatchAssessment:
    """Share fallback observations across primary candidates and their rescue."""

    def __init__(self, request: LocalRefinementRequest) -> None:
        self._request = request
        self._baselines: dict[int, _Baseline] = {}

    def assess(
        self, candidate: ExecutedRefinementCandidate
    ) -> AssessedRefinementCandidate:
        request = self._request
        selected_scope = candidate.proposal.context.atom_input.as_scope()
        query = request.observation_query(selected_scope)
        fallback = candidate.proposal.fallback_structure
        baseline = self._baselines.get(id(fallback))
        if baseline is None or not baseline.trials.matches(fallback):
            baseline = _Baseline(CoordinateTrialSeries(fallback, query))
            self._baselines[id(fallback)] = baseline
        before = baseline.focused.get(selected_scope)
        if before is None:
            before = refinement_acceptance_metrics(query.observe(fallback))
            baseline.focused[selected_scope] = before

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
                reason = product_regression(*baseline.trials.compare(pose))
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

    def assess_batch(self, batch: ExecutedRefinementBatch) -> AssessedRefinementBatch:
        return AssessedRefinementBatch(
            evaluated_proposals=tuple(
                self.assess(candidate) for candidate in batch.executions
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

    def run_stage(
        self, batch: RefinementExecutionBatch
    ) -> tuple[AssessedRefinementBatch, float, float, bool]:
        """Run one stage and report whether the parser shortcut was taken."""
        backend_ms = assessment_ms = 0.0
        prefix = None
        discrete = batch.discrete_parser_preconditioning_candidate()
        if discrete is not None:
            start = perf_counter()
            execution = discrete.execute_discrete_only()
            backend_ms = (perf_counter() - start) * 1000.0

            start = perf_counter()
            first = self.assess(execution)
            assessment_ms = (perf_counter() - start) * 1000.0
            prefix = AssessedRefinementBatch(evaluated_proposals=(first,))
            if parser_repair_suffices(first.evaluation):
                return prefix, backend_ms, assessment_ms, True
            batch = batch.without_candidate(discrete)

        start = perf_counter()
        executed = execute_refinement_candidate_batch(batch, request=self._request)
        backend_ms += (perf_counter() - start) * 1000.0

        start = perf_counter()
        assessed = self.assess_batch(executed)
        assessment_ms += (perf_counter() - start) * 1000.0
        if prefix is not None:
            assessed = prefix.followed_by(assessed)
        return assessed, backend_ms, assessment_ms, False


def assess_refinement_candidate_batch(
    batch: ExecutedRefinementBatch, *, request: LocalRefinementRequest
) -> AssessedRefinementBatch:
    """Assess successfully executed candidates without running the backend.

    Parameters
    ----------
    batch : ExecutedRefinementBatch
        Executions and any errors in this batch.
    request : LocalRefinementRequest
        Chemistry and checks shared by these candidates.

    Returns
    -------
    AssessedRefinementBatch
        Evaluations, execution errors and native returns in their original order.
    """
    return _BatchAssessment(request).assess_batch(batch)


def execute_and_assess_refinement_candidate_batch(
    batch: RefinementExecutionBatch,
    *,
    request: LocalRefinementRequest,
) -> tuple[AssessedRefinementBatch, float, float]:
    """Assess prepared starts, rescuing stalled preparation from the input."""

    assessment = _BatchAssessment(request)
    assessed_batch, backend_runtime_ms, assessment_runtime_ms, shortcut_taken = (
        assessment.run_stage(batch)
    )
    if (
        not shortcut_taken
        and batch.original_start is not None
        and retry_from_parent(p.evaluation for p in assessed_batch.evaluated_proposals)
    ):
        rescue_batch, rescue_backend_ms, rescue_assessment_ms, _ = assessment.run_stage(
            RefinementExecutionBatch(candidates=(batch.original_start,)),
        )
        assessed_batch = assessed_batch.followed_by(rescue_batch)
        backend_runtime_ms += rescue_backend_ms
        assessment_runtime_ms += rescue_assessment_ms

    return assessed_batch, backend_runtime_ms, assessment_runtime_ms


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
