# When does a transformer need a fresh observation?

The planner checks the current structure before it decides whether to
evaluate hypothetical side-chain rotations. A plan can use those checks
without ever needing the rotations. The same distinction matters for two
proposed changes: sharing parser results between callers and updating
measurements after a move.

Consider a local force-field optimization. The solver can move a single
atom, yet the next decision can depend on a contact with another chain.
Conversely, the planner and the branch evaluator can ask the same question
twice without moving anything. Counting edited residues misses both cases.

## What the transformer knows

Bind the action to the current structure and request. The transformer owns
the following parts of its contract. These are questions for its existing
methods to answer, not six new fields on every action.

| Question | Example: a continuous coordinate update |
| --- | --- |
| What must hold before execution? | The selected atoms and their chemical environment admit the requested calculation. A refusal retains its reason. |
| What does execution read? | The movable atoms, fixed partners, boundary chemistry, restraints and solver settings. Selecting that region also reads the surrounding structure. |
| What may it write? | Positions of the bound movable atoms in the source structure. |
| What must it preserve? | Fixed atoms, atom identities, metadata, graph and source evidence. |
| What does successful publication establish? | The candidate passed the applicable checks and its updates refer to the correct source atoms. |
| What does it try to improve? | The requested geometry or contacts. Measure the result. Convergence alone cannot establish improvement. |

The [transformer interface](../../src/protrepair/transformer/base.py)
already separates projection, applicability, execution and lifting the result
back into the workflow. Let each action describe its dependencies as a
function of the input and request. For local refinement, the
[region builder](../../src/protrepair/transformer/continuous/domain.py)
resolves the movable atoms and fixed context after preparation. Use that
selection rather than repeating the radius and boundary rules in the
planner. Keep the input available to the executor: a
[summary sufficient to choose an action](structure-validation.md#can-we-update-the-summary)
need not predict its result.

The action's read domain helps decide whether the action still applies.
It does **not** list all observations affected by its writes. For example,
an H placement need not know which parser profiles exist. Each observation
owns the conditions under which its answer remains valid.

## The reuse rule

For a question `q`, write `fresh(q, s, b)` for the answer on structure
`s` under interpretation `b`. The question includes scope, requested
evidence and profile. The interpretation includes the libraries, selected
chemistry, run bindings and policies that affect that question.

Whether the owner reuses, updates or recomputes a value, require

```text
answer(q, s, b) = fresh(q, s, b)
```

Equality includes subject identity, coverage, witnesses, ordering and
reasons for missing evidence. A cached count cannot supply
the identities of the pairs it counted. A cached refusal cannot decide
whether a different branch should retry.

Use the following order **when a caller asks**:

1. Check the caller's binding and the availability of required capabilities.
   Preserve errors for incompatible explicit inputs. A bad caller-supplied
   binding is different from an internal cache miss.
2. On the exact binding, return a completed answer to the same question.
   Otherwise, let the owner reuse any independently valid inputs, such as
   a graph index. Recompute the answer on the current structure.
3. Publish the answer only after evaluation returns. An exception leaves
   the slot empty. A returned `NOT_OBSERVED` is an answer, distinct from
   an empty slot, a negative verdict and an unsupported request.

Keep the timing of the questions with the caller. A planner that never
needs a parser check need not trigger one. A candidate check required
before acceptance still runs at that point. Deferring it until after
selection could change the winner.

### Orientation checks in the planner

When planning an explicit refinement, the planner checks clashes and
stereochemistry on the actual structure up front. An invalid radius, for
example, still raises even if no action asks about rotations.

The planner's [deficit observation](../../src/protrepair/workflow/planning/assessment/deficits.py)
answers two different questions:

- **Is there anything to correct?** A self-clash or a residue eligible for
  stereochemistry correction is enough to say yes. If neither exists,
  the planner must check whether a rotation would help before it can
  answer no.
- **Would a rotation help?** Requesting the full geometry facts or the
  complete `state_deficit` runs the [orientation search](../../src/protrepair/workflow/planning/intrinsic_geometry.py)
  even when the planner already knows about a clash.

The observation owns the pending search. A registry callback that reads
`state_deficit` gets an immutable value it can compare or use as a cache
key. Comparing two plans also reads the complete deficits if the comparison
reaches that field. Ranking a proposal only needs the disposition of its
own family.

Both reads share the first successful search for that plan. A late read
uses the original structure, component library, protonation choices,
peptide ports and backbone availability. A failed search raises to its
caller and leaves the answer open for a retry. If nobody asks, the
planner never builds the hypothetical poses, so errors unique to those
poses cannot interrupt the run. An unevaluated search says nothing about
eligibility.

The [phase report](../../src/protrepair/workflow/engine/reporting.py)
evaluates its own structure. It cannot borrow the answer from a plan
that ran before preparation or refinement.

### Invalidation without a global registry

Give each new snapshot its own observations. Do not mark the parent's
answers stale when exploring a child. If a transformer supplies no change
information, compute the child's answers on demand from its own inputs.

[StructureChemistryObservation](../../src/protrepair/state/chemistry_observation.py)
already follows this pattern. Its bound observations expire when the
active backbone, peptide-port or protonation binding changes, even on the
same structure. Its `for_structure` method can carry forward polar chemistry
and H expectations subject to their own checks. It does not copy residue
facts. Keep these checks with their owners:

| Evidence | What a coordinate change permits |
| --- | --- |
| [Clash search basis](../../src/protrepair/diagnostics/clashes.py) | Keep compatible graph and policy facts. Bind the new coordinates and available atoms before searching. |
| [H expectations](../../src/protrepair/state/hydrogen_expectation.py) | Check the actual derivation inputs. A retained ligand can depend on a moved polymer partner even if no ligand atom moved. |
| Bonded terms and contacts | Recheck eligibility and coverage as well as distances. A moved donor can change an exemption without moving either contact endpoint. |
| No-CONECT parser result | Run the specified whole-input projection and parser on the new pose. A local distance test cannot stand in for it. |
| Branch preference | Use the current goals, issues, attempts, depth and ordering policy. A structure alone cannot identify a branch decision. |

The [planning session and branch evaluator](../../src/protrepair/workflow/engine/runtime.py)
already retain live plans and evaluations separately. Release derived
values with their owner. A process-wide cache or a chain of references
to parent observations would keep discarded branches alive.

## Which change did the caller receive?

The [repair stage](../../src/protrepair/transformer/refinement/repair_stage.py)
can complete heavy atoms, topology and H before invoking the solver.
Distinguish these snapshots:

```text
input -> prepared -> trial candidates -> selected result
```

Compare each candidate with the baseline required by its check. Include
pre-solver moves. If the calculation used [temporary caps](../../src/protrepair/transformer/continuous/peptide_caps.py),
project only the allowed source-atom updates back onto the protein.
A rejected optimization can leave the **prepared** structure in place.
An empty delta against that structure says nothing about the change
from input to prepared. A rejected action can also leave
the original structure untouched but record an attempt or consume budget.
Keep execution evidence even when there is no coordinate update.

For any future reuse across snapshots, let the writer supply evidence
about one particular pair of inputs and outputs:

- **Same structure:** reuse only under the binding checks above.
- **Positions only:** the writer can account for every possible position
  change and establish that the other structure facts were preserved.
  A conservative superset of touched atoms suffices. For example, the
  [position updater](../../src/protrepair/transformer/continuous/shared.py)
  knows all the positions it writes.
- **Otherwise:** derive fresh facts. Independent checks such as graph
  compatibility still apply.

These cases govern reuse, not permission to edit. An unauthorized write
still fails its own check. A [slot delta](../../src/protrepair/transformer/artifacts/patch.py)
can identify recorded edits, but it does not certify unchanged occupancy,
provenance or run bindings. Do not infer completeness from an empty event
list. Combine position sets only along a continuous sequence of verified
steps with the same atom occurrences. A missing step, a substitution or
removal and recreation under the same name breaks that argument.

For a fixed interpretation, let `W` cover all changes between two snapshots
and `R(q)` cover all inputs capable of changing the evidence for `q`.
If both bounds are sound and disjoint, the owner can rebind that evidence
to the child. If they overlap, the answer *might* change. Recompute on
demand unless the owner has an exact update rule. An unknown bound gives
no shortcut. These are proof conditions, not sets to materialize for
every query.

In particular, the previous contact list is not `R(q)`. An atom outside
the original radius can move inside it. A local update would need
the old and new neighborhoods, affected bonded paths, polar geometry and
changes to coordinate availability. A lost site can make a clash disappear
without resolving it. Keep [full comparison](structure-validation.md#a-repair-is-a-transition)
until the query owner can show equality with a fresh scan. Do not build a
full structure diff just to decide whether to avoid a cheaper check.

## Proposal: share a parser measurement within a branch

Run `process_structure` on the [1UBQ fragment](../../tests/fixtures/pdb/span-reconstruction/1ubq.pdb)
with a whole-structure `HydrogenCoverageState.COMPLETE` goal, then repeat
on the returned structure. Compare the dry fragment with a copy that
retains a water oxygen at (90, 90, 90) angstrom. In both runs the current
workflow makes three no-CONECT parser calls:

| Caller | Input and use |
| --- | --- |
| [Planner](../../src/protrepair/workflow/planning/planner.py) | Once H coverage is complete, derive parser facts without waters for action selection. |
| [Branch scorer](../../src/protrepair/workflow/engine/reporting.py) | Ask for the same facts without waters to score the current result. The scorer has its own reasons to ask even if the planner skipped the check. |
| [Final diagnostics](../../src/protrepair/workflow/engine/finalization.py) | Probe the returned structure, including retained water, after any terminal H-length repair. Use witnesses to report problems. |

With no H goal on the original dry input, the planner skips the question.
The scorer asks it and gets `NOT_OBSERVED` without a native parse. Never
fill the slot just because a new branch exists.

Add one lazy `parser_compatibility` query to the existing chemistry
observation. Store the completed [StructureParserCompatibilityFacts](../../src/protrepair/state/structure_parser.py)
in its current `_BoundObservations`. Use the existing constructor with the
original carrier and library. Keying on the temporary water-free copy
would miss the shared input. Keep the parser's availability check ahead
of reuse. If parser behavior or settings can vary within the run, bypass
the slot. Keep `None` for an empty slot and all parser outcomes in the
typed facts.

Route the first two callers through that query where they already have
the same observation. If scoring comes first on a speculative child, do
not plan the child just to fill a cache. Separate observations may both
compute. Leave final diagnostics, phase reports and the local optimizer's
candidate assessments on their own paths. Even without waters, the score
does not contain the witnesses needed for final reporting.

## How to evaluate further reuse

Compare with fresh evaluation at the actual consumers. Count parser work
separately from solver calls and candidate assessments.

- On the fragment above, check that the planner and scorer share one
  measurement when bound together. The final probe must still see any
  water and terminal H edits. Repeat in a new run with no inherited cache.
- Exercise an input without H, a sanitization failure, a missing backend
  and a raised probe followed by a retry. Compare states, witnesses,
  exceptions and issue order. A failed call must not leave a usable entry.
- Vary library, evidence, active bindings and query order. Fork two poses,
  reject one after preparation, and revisit the parent. Check both the
  structure and the attempt history. Compare a stock and a custom action
  with no trusted edit record.
- For later incremental updates, compare every requested answer after
  each step against a fresh observation. Include a pair entering the
  search radius, a fixed-endpoint donor rotation, a lost backbone site
  and a same-name atom replacement.

Use paired runs in both orders on varied whole structures, with cold
and repeated calls measured separately. Compare peak memory and elapsed
time, including binding and invalidation costs. Require identical action
order, candidates, native solves and iterations, scores, outcomes, issues
and returned structures. Fewer parser calls alone do not establish a
workflow speedup. Keep the existing path if the bookkeeping costs more
than the work saved.
