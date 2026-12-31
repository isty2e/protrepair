# Structure validation: what did each check cover?

**Design proposal.** Each validator should say what it set out to check,
what it found and what it could not assess. Start by comparing two ways to
report contacts across covalent junctions. Judge a processing change by the
chemical and structural quality of the result. Reproducing the previous
branch choice or its coordinates is not a goal.

The [consumer audit](validation-consumers.md) traces the current workflow.
It shows where a missing measurement can change a goal, a repair attempt
or a phase report, and which decisions need more than a count.

Consider a protein bonded to a sugar. Translate the sugar along the bond without
changing the graph. A contact search can stop seeing the pair just when its
length most needs checking. The polymer's internal angles can still be fine,
and a PDB reader can accept the coordinates by dropping the bond.

Four answers can therefore coexist:

```text
polymer-local reference terms      within tolerance
junction length                    measured, no applicable reference
PDB without CONECT                 sanitization succeeded
specified attachment on readback   missing
```

A clash count answers none of those questions. Measuring a distance does
not tell us which chemical limits apply to it. The
[first two assessments](#bonded-geometry-and-contact-assessments) keep
the junction geometry even when the contact search finds no hits.

## What belongs to each question?

Start with the question a caller needs to answer. A structure is a model,
a measurement is evidence about a subject, a policy is a rule, and a state
value answers one question. These are different roles, not successive
versions of one object.

| Role | What it supplies | Example at a protein–sugar junction |
| --- | --- | --- |
| [Canonical structure](../concepts.md#from-source-to-canonical-structure) | The current atoms, coordinates, recorded relationships, sequence context and provenance | The model still records ND2–C1 after the sugar moves. |
| Chemistry and references | Expected roles under the selected chemistry, applicable targets and their sources, or reasons they cannot be bound | A known attachment can lack an applicable length restraint. |
| Observation | Evidence for a specified subject and query, with its coverage and gaps. A measurement is a quantitative observation. | The endpoints are 4.453 Å apart. The file reader's mapped graph lacks the pair. These observations have different subjects. |
| Diagnostics | Identify the affected terms, explain findings and retain the supporting observations and gaps | A bonded path explains a close pair. Its length remains measurable even when the pair leaves the search radius. |
| Observed state | The answer on **one axis at one scope**, under the axis's stated criteria | Polymer-local terms can be within tolerance while the junction is ungraded. |
| Workflow | Establish authority from the request, supply evidence to policy and carry out its decisions | A request to complete H does not authorize moving the sugar. |
| Execution | Report proposals, screening evidence and why execution stopped | A solver can offer a pose before a later step fails. |
| Reporting | Present selected evidence, attempts and decisions | The report can explain the rejection without returning the candidate's coordinates. |

### Who decides?

**Decision rules and their defaults belong to policy.** The workflow
binds the applicable policy. Callers supply the evidence and act on
the decision. They must not repeat the rule, add a veto or invent a
fallback for missing evidence. Separate the policies by what changes
when a rule changes:

- A **query** defines the population, usable evidence and observable. A
  radius convention changes overlap, not the two coordinates or their
  distance. A different search bound can change which pairs are found.
- An **assessment rule** interprets evidence. A reference might supply a
  target and standard deviation; choosing a tolerance or severity band is
  a further decision. Record the rule with the comparison. No universal
  severity scale belongs to the structure or to a distance.
- A **decision rule** tells a consumer what to do with those answers. The
  same finding might warrant a warning in a report and prevent a proposed
  edit. Neither response changes the finding.

This applies before selection too. Search policy chooses targets and
alternatives and decides when to retry or stop. Edit policy determines
whether to grant a [scope](atom-completion-transitions.md#operation-and-scope)
for those targets. A blocked request can guide search without starting a trial.
[Checkpoint policy](#checks-on-a-candidate) determines whether a trial
can proceed to its next step. Admission policy decides which finished
results can compete. Preference policy orders those results and settles
ties. Admitting a candidate need not end the search. Each caller needs
only the rules for its decisions.

Execution enforces the authorized edits and reports what it could
compute. A solver that cannot evaluate a step reports that limitation.
Policy decides whether to try another step within the request. No
preference can authorize an edit or supply a missing measurement.
An implementation may skip work without consulting policy again only
when the shortcut preserves the promised outcomes under the active
rules. The [shorter-step example](validation-consumers.md#which-refinement-moves-can-compete)
shows why checking only the final selector is insufficient.

An observed state can depend on a particular assessment rule. Changing
that rule can change the state on an unchanged structure. Changing only
the desired state or a tie-break cannot change the answer to the same
observation question. A goal names the desired answer and scope; a goal
outcome also depends on the request, support and course of the run.

An issue list can omit evidence a state needs, just as a state can omit
evidence a decision needs. For instance, [ligand interactions](../../src/protrepair/state/structure_interactions.py)
use H coverage to select which contact count represents the structure.
Clash presence is another state derived from that count. A repair still
needs the affected pairs to tell whether a clash moved to a new partner.

### When is a summary sufficient?

Let `X` contain the detailed inputs a consumer can encounter, `p` the
summary it receives, and `q` the answer it needs. Fix any other inputs
the consumer can use, including the policy. Equality of answers includes
the distinctions that question promises, such as the affected atoms,
coverage or the cause of a missing verdict. We can answer from the
summary alone exactly when **q factors through p**:

```text
for all x, y in X:  p(x) = p(y)  implies  q(x) = q(y)
equivalently:       q = answer_from_summary ∘ p   on X
```

For each summary that occurs, take the answer of any record producing it.
The implication makes that answer independent of the choice. Conversely,
one pair of records with the same summary and different answers rules out
the shortcut. If consumers can choose among several policies, the test
must hold for each policy the summary is to support.

For a family of questions `Q`, define `x ~Q y` when every answer agrees.
The equivalence classes give the coarsest sufficient summary for reading
those answers. A new question can split a class. For example, a list of
outliers at one tolerance cannot reveal which passing terms would fail
under a tighter tolerance.

Use the question's equality here. "Within epsilon of each other" is
generally not transitive. Even very close values can straddle a cutoff:
2.7999 and 2.8001 Å differ by only 0.0002 Å but produce different hit
decisions at 2.8 Å. Rounding for display cannot justify reusing a verdict.

For example, [scoped bonded geometry](../../src/protrepair/state/bonded_geometry.py)
projects the same evidence in two directions. Consider three records with
no excesses:

| Assessed terms | Gaps | Observed state | Preference (gap count, total excess) |
| --- | --- | --- | --- |
| None | None | `None` | `(0, 0.0)` |
| One within tolerance | None | `WITHIN_TOLERANCE` | `(0, 0.0)` |
| One within tolerance | One missing chain | `None` | `(1, 0.0)` |

The first two rows rule out deriving the state from the preference. The
first and third rule out the reverse. Keep the evidence both projections
need. Likewise, the [same raw contacts](#same-contacts-different-evidence)
can have different bonded explanations. Even the complete hit list cannot
replace the path evidence.

### Can we update the summary?

Three claims need different evidence:

1. **Read now.** Every requested answer factors through the summary.
2. **Predict one result.** The answer after a particular edit also
   factors through it. This may hold for one question but not another.
3. **Keep stepping.** From the summary alone, each supported step can
   produce its observable outcome and the same kind of summary for the
   next step.

For the third claim, let `R` include the starting inputs and every state
reachable by the full operations, including alternative branches. Using
only states an optimization visits would let it skip its own counterexamples.
For each deterministic operation `a` with fixed arguments, write
`step_a(x) = (event_a(x), next_a(x))`. The event includes whether the
step is enabled and any promised result or failure details. The successor
can be a state or `Stop`, which stays distinct under projection. A refusal
can leave the same pose with a new attempt in its history.

```text
For every x, y in R with p(x) = p(y):
    q(x) = q(y)                          for every question q in Q
    event_a(x) = event_a(y)              for every operation a
    p(next_a(x)) = p(next_a(y))          for every operation a
```

The first equality must hold at every reachable state. The other two
make equality of summaries a **congruence** for the steps. Each step
returns the same event and either stops both runs or leaves equal summaries
again. By induction the answers and events agree throughout any common
finite sequence of operations.

For example, take an atom at the origin and a bonded partner on the z
axis at either -1.5 or +1.5 Å. Put the other atoms in the xy plane. The two
poses have identical distances and unsigned angles. Add 0.25 Å to the
partner's z coordinate. The lengths are now 1.25 and 1.75 Å. Even an
exhaustive distance table omits the direction this edit needs.

Apply the law only to operations we intend to perform **from the summary
alone**. A planner can choose a proposal from observations and its memory
while the transformer reads the full structure. If an update also reads
changed coordinates or a spatial index, those are additional inputs.

An implementation can keep different indexes for the same pose. It must
answer the promised questions as a fresh evaluation would, both when it
builds the index and after each update. If it cannot establish that an
update covers all affected terms, rebuild the affected observation.

## What supplies the questions?

A **check** asks a question about a subject in a given context. Its profile
specifies the atoms or roles, evidence requirements, references and selection rule.
A key identifies one instance, such as an angle with a particular center.
Only the close-contact search can start from pairs within a distance cutoff.

| Question | Enumerate from | Compare or report |
| --- | --- | --- |
| Are the required atoms and attachments present? | Roles in the selected component, product or microstate, including roles with no current atom | Expected versus actual inventory, missing and conflicting assignments |
| Is the current chemistry consistent with its evidence? | Current sites and typed relationships, plus applicable original declarations and assignments | Charge, order, H/D/T parent, conflicting or omitted partner evidence |
| What is the bonded geometry? | Expected reference terms and realized chemical paths, independently of distance | Bond lengths, centered angles, specified planes and torsions; measure even without a grading reference |
| Is the configuration as specified? | Declared stereocenters with ordered roles | [Orientation](../../src/protrepair/state/structure_observation_rules.py), degeneracy or insufficient coordinates |
| Are there close contacts? | Eligible pairs of the current pose, searched with a complete distance bound per metric | [Steric overlap](../../src/protrepair/diagnostics/clashes.py) and [unexplained near-covalent proximity](../../src/protrepair/diagnostics/near_covalent.py) separately |
| Is a conformation unusual? | Sites with a defined conformational context | Angles or a distribution-specific assessment. A [Ramachandran region](../../src/protrepair/analysis/ramachandran.py) alone is descriptive |
| Did a repair respect its authority? | Protected input and parent facts, authorized edits and candidate facts | Corresponding additions, losses, moves and regressions |
| Can a consumer read this representation? | A specified projection or writer/reader profile | Projection, parsing and sanitization outcomes |
| Which chemistry survived the trip? | Expected output facts and observed readback facts under an atom correspondence | Missing, additional, changed and unmappable facts |
| Can an operation run? | Selected atoms and the context required by the operation | For [continuous relaxation](../../src/protrepair/transformer/continuous/readiness.py), check component support, atom coverage and realized chemistry before binding a force field |

[Inventory](../../src/protrepair/state/chemistry_observation.py) comes from
the **selected** chemistry. For example, substitution
can remove the requirement for a hydroxyl H. Neither a missing H in the
candidate nor a convenient isolated precursor defines the product. If the
assignment is unresolved, keep facts common to the supported alternatives and
identify what depends on the choice. Never intersect an empty set of alternatives
to infer that no atoms are required.

## A small algebra for the results

Define the values for one check before combining its results with others.
For a check `v` on a given subject and profile:

| Field | Allowed values |
| --- | --- |
| Domain | The population selected by the profile, including items the check cannot measure |
| Keys | A finite set of distinct identities in that domain, possibly empty. The question determines whether a key denotes a term or an occurrence. |
| Enumeration | `Closed` if the keys exhaust that population, otherwise `Open` with at least one identified gap |
| Items | Exactly one outcome per enumerated key. Evidence has the units and range specified by that check. |
| Grade | The interpretation under the requested rule, kept distinct from the evidence. For a tolerance check, a supported comparison yields `Within` or `Outside`. |

Reasons belong to the [individual check](#field-domains). A missing
reader prevents a readback. An unusable endpoint blocks each incident
distance. A missing reference leaves a requested comparison ungraded
but preserves the measurement.

In the notation below, a product (`*`) keeps simultaneous facts and a sum
(`|`) names exclusive alternatives. These are logical types. A sparse
implementation need not store a row for every atom pair.

```text
Snapshot   = { atoms: Constitution, bonds: Topology[atoms], pose: Geometry[atoms],
               atomEvidence: AtomEvidence[atoms], provenance: Provenance,
               blueprint: Optional Blueprint }
Transition = { scope: EditScope, candidate: Snapshot,
               edits: EditAccount[scope, candidate] }
Readback   = { source: Snapshot, profile: FileProfile, observed: Graph, mapping: Correspondence }

Binding[v]     = Subject[v] * Context[v] * Profile[v]
Result[v]      = Unavailable(MissingPrerequisite[v])
               | Examined(Binding[v], Domain[v], Enumeration[v], keys: Set Key[v],
                          items: (k in keys) -> Item[v,k])
Enumeration[v] = Closed | Open(nonempty set of Gap[v])
Item[v,k]      = Inapplicable(Exclusion[v,k]) | Blocked(Obstacle[v,k])
               | Observed(Evidence[v,k], Grade[v,k])
Grade[v,k]     = Descriptive | Ungraded(ComparisonGap[v,k]) | Graded(Verdict[v,k])
Verdict[tolerance,k] = Within | Outside

Slot[v]        = Pending | Result[v]
Assessment     = product of Result[v] once every requested check has a result
```

The constitution fixes the address space for topology, coordinates and
[current atom evidence](atom-completion-transitions.md#python-representation).
The transition is the assembled candidate for one trial. Its
[scope](atom-completion-transitions.md#operation-and-scope) identifies
the operation, so `input`, `parent` and their correspondence have one
owner. Its [account](atom-completion-transitions.md#the-edit-account)
binds the selected writes to that parent and candidate. Two transitions
can end at the same coordinates with different writes.

The observation in provenance has its own address space.
[Record ownership](atom-completion-transitions.md#which-record-supplied-this-atom)
connects its slots to input declarations. Enumerating all selected
atoms does not establish coverage of discarded alternatives.
[Filtering the observation](atom-completion-transitions.md#when-source-rows-change)
can reindex evidence without replacing the atoms it describes.
The [atom completion model](atom-completion-transitions.md#occupancy-b-factor-and-altloc)
distinguishes a field carried by a snapshot from its source evidence
and from a value chosen for a particular use. Checking a file by reading
it back leaves the snapshot unchanged. Starting a new run from the file
loses the previous run's local creation evidence. A number in the file
alone cannot tell the reader whether the writer supplied a default.

The context binds the evidence available to this evaluation, including
branch-specific coordinate availability and the selected chemistry. The
profile identifies the query, [operand roles](atom-completion-transitions.md#what-can-a-position-establish)
and any assessment rule. An evaluation can share one binding across
reports. Equal readings do not make two bindings interchangeable.
If a prerequisite is missing, keep the request
and the cause instead of fabricating a binding. An exception that
propagates out of the check is a failed attempt, not an empty examination.

`Observed` covers measurements and other evidence such as a reader's response.
`Descriptive` means no grading was requested. `Ungraded` means the requested
comparison lacked support. Neither is an intermediate quality grade. A
check can return its evidence and grade together without storing a second
copy of either. These distinctions do not require a common runtime wrapper.

Each requested check gets a slot. These are the inputs and evidence for
an examination:

```text
check          subject      profile       key          evidence
length         Snapshot     BondProfile   BondKey      Distance
steric         Snapshot     VdwProfile    PairKey      SeparationAndOverlap
waterChange    Interval     WaterPolicy   WaterKey     ChangeEvidence
readability    Snapshot     FileProfile   ModelKey     ReaderOutcome
edgeFidelity   Readback     EdgeSpec      MappedPair   EdgeComparison
```

### Check status and verdict

The evaluation context tracks one slot per request, even while waiting
for its subject. An unrequested check has no slot. Derive the private
`CheckStatus` enum from the slot rather than storing a second status field:

| Slot | `CheckStatus` | What the caller knows |
| --- | --- | --- |
| `Pending` | `PENDING` | The check has been requested but has no result yet. |
| `Unavailable(cause)` | `UNAVAILABLE` | The check could not run for these inputs. The cause identifies the unmet prerequisite. |
| `Examined(...)` | `EXAMINED` | The check ran. Its coverage and item results determine what can be concluded. |

`Pending` means **no answer**, not **never called**. The workflow
records [which calls ran](#checks-on-a-candidate) separately. A failed
call supplies no diagnostic result.

A reader that rejects a file has examined it. A request for edge fidelity
can then return `Unavailable` before a `Readback` subject can be built.
A missing reader prevents both checks.

For a tolerance check, only `Graded(Within)` and `Graded(Outside)` supply
a verdict. Other item outcomes project to `None`. Keep the item so the
caller can tell why. For example, if grading was requested but no reference
covers a measured bond, the check is `EXAMINED`, the item records
`Observed(4.453 Å, Ungraded(NoReference))` and the verdict is `None`.
A consumer's fallback changes its decision, never the evidence or grade.

Add a new cause to the affected check when only the explanation changes.
If the workflow must distinguish a new state, add an enum member and
review each consumer. Never interpret an unhandled case as a pass or a
request to retry.

### Coverage

Three questions determine coverage:

1. **Is the key in the domain?** A polymer-only goal says nothing about a
   protein-sugar angle. Exclusion by scope is not a gap in that goal.
2. **Did we find every required key?** An unknown component can prevent us
   from listing its expected H sites. Keep that gap at the component, alongside
   the known sites. Do not invent atom names or discard the whole structure.
3. **What did we learn about each known key?** A missing coordinate blocks a
   known distance. A missing reference leaves the distance measured but
   ungraded. A chemical rule can make a known check inapplicable. Nonfinite
   coordinates cannot support either a measured distance or a spatial bound.

For an examined check, keep the counterexamples **and** the gaps. Answer
"are all applicable terms within limits?" in this order:

1. Any `Outside` disproves the claim, even with gaps elsewhere.
2. Otherwise an open enumeration, a blocked term or an ungraded required
   comparison leaves the answer unknown.
3. Otherwise at least one `Within` establishes the claim. If none apply,
   report that the applicable set is empty.

Descriptive observations do not vote. For "is there any clash?", one definite
witness suffices. No hits rule out clashes only over the covered domain.
For example, [protein self-clash assessment](../../src/protrepair/state/structure_geometry.py)
can report a heavy-atom count and leave the H-inclusive count unobserved.

For a sparse search, keep its scope, completeness evidence, gaps and
witnesses. Counts of grid candidates are not coverage denominators.
An empty list can be the exact answer to "which hits did the search
return?" for both an empty focus and a populated, well-separated one.
To distinguish those cases, the consumer also needs the selected domain
and evidence that some pair was eligible. A claim about a fully
hydrogenated structure also needs independent H inventory evidence.

### Checks on a candidate

Specify **when** to check a subject separately from **whether** the
result blocks a repair. For example, a water comparison after H
orientation needs the scaffold at the start of that H pass. A final
comparison after cleanup needs the parent of the entire operation.
Neither comparison uses the unturned H positions as its baseline.

```text
CheckRequest = { check: v, subject: SubjectSpec[v], profile: Profile[v] }
SubjectSpec  = At(point) | Change(i,j) | ReadAt(point, file_profile)
Point        = RunInput | After(batch count on this path)
Interval     = { scope: EditScope, prefix: Prefix through j, start: i,
                 entry: Snapshot, exit: Snapshot }
Evaluation[X] = { owner: X, requests: Set CheckRequest,
                  obligations: (use of an applicable requirement) -> Bound(nonempty requests) | Unreached,
                  work: Sequence CheckWork }
CheckWork    = Call(r in requests, Returned(Result[r.check]) | Halt)
             | Prepare(prerequisite, dependents: nonempty subset of requests, Ready | Missing(cause) | Halt)
             | Reuse(r in requests, earlier returned call)
Halt         = Failed(error) | Stopped(reason)
Checkpoint   = { phase: Phase, evaluation: Evaluation[Trial], rule: CheckpointPolicy,
                 result: Proceed | Stop(nonempty reasons) }
Admission    = { evaluation: Evaluation[Transition], rule: AdmissionPolicy,
                 decision: Decision }
Decision     = Admit | Refuse(nonempty reasons) | Withhold(nonempty gaps)
Selection    = KeepParent(operation) | Choose(admission with decision Admit)
```

The owner fixes the [path](atom-completion-transitions.md#the-edit-account).
A trial describes the steps taken so far, even if it stops early.
A transition closes one such path with outcomes for every target.
For n batches, `After(0)` is S and `After(n)` is the trial's current
snapshot or the transition's T.
`At` selects a snapshot. `ReadAt` needs its readback under the file
profile. `Change(i,j)` binds an interval with `0 <= i <= j <= n`.
Bind the actual snapshots after i and j batches while both are live.
Compare them using just the intervening matches. Recover I and its
matches to the entry from the operation and the prefix through i.
An interval has no separate edit authority.

Both ends of `Change` must lie on one path. The
[contact fit and a competing H orientation](atom-completion-transitions.md#alternative-turns-from-one-parent)
share the unturned scaffold. Neither follows the other. Check each
against its own required baselines. A [turn comparison](atom-completion-transitions.md#alternative-turns-from-one-parent)
scores alternatives in one pocket. It is neither an interval between
siblings nor a check authorizing the winning turn.

The phase says which stage the operation reached. For example, H
orientation can finish without a turn, at the same batch count as H
addition. Stopping before orientation supplies no such checkpoint.
On reaching the stage, resolve its requirements and diagnostics to
requests before inspecting the results. A report and a guard can
interpret the same answer differently. Allocate a slot even if a
prerequisite is missing.

The evaluator records work in execution order. Within one evaluation
each request has at most one `Call` or `Reuse`, never both. Derive its
slot from a returned or reused answer; otherwise it stays `Pending`.
Retrying an interrupted call starts another evaluation, even on the
same path.

Record shared preparation once with its actual dependents. Work
inside a single call belongs to that call. `Prepare` alone fills no
slots. For example, a reader lookup can establish `Missing` without
raising. A `Call` to the check evaluator can then return `Unavailable`
without invoking the reader. If search stops before evaluating a
second request, that slot stays pending even if it needs the same reader.

For example, request heavy-only and H-inclusive steric checks. If the
first call raises on an unknown radius, record which profile ran. Neither
slot has an answer. If preparing a shared radius table raised instead,
record the preparation once with both dependents. Neither check ran.
If both returned answers before a decision rule failed, keep both
answers. The rule failed, not either check.

`Proceed` requires the proofs specified by the checkpoint policy.
It lets this path continue without granting permission to publish.
`Stop` ends this attempt before `finish`. Retain its
[feedback](atom-completion-transitions.md#feedback-to-search) before
releasing the trial. A failed H check on a discarded extension can
explain an incomplete target on the retained scaffold. It cannot
serve as a result on that scaffold.

At a checkpoint, bind only the requirements due there. At completion,
account for every requirement that applies to the selected scope,
writes and outcomes. For each use, `Bound` refers to requests in this
evaluation. If a required stage never ran on this path, `Unreached`
records a missing proof. A check on identical XYZ cannot supply it.
An advisory diagnostic can have a slot without serving any obligation.

Carry a check's answer forward only for the same request on a shared
prefix with the same scope, context, prerequisites and profile. Cite
the original return, even after several uses. This requires the full
answer while it is live. A reuse incurs no new check call. The checkpoint
decision itself never carries over. Check the endpoint on T. Release
intermediate snapshots after their last dependent calculation or report.

Admission policy reads the actual write permissions, the obligations
for this scope and the assessment. A known violation of a required
condition refuses the candidate. Otherwise a missing required proof
withholds it. Retain **both** findings and gaps in the assessment even
when one decides the outcome. An advisory finding alone does neither.
A pending required check cannot support admission. Keep a stopped
evaluation or an execution failure distinct from a completed assessment.
Preference policy compares only admitted alternatives and can keep
the parent. Search policy can use a refusal or a gap when deciding
what to try next. Each retained branch has its own selection. Neither
selection nor a repair event follows from `Admit` alone.

### Repeated evaluations

Diagnostics observe a subject and assess the evidence. The
[workflow](../../src/protrepair/workflow/engine/runtime.py) decides what
to do next. A missing verdict alone cannot tell it which step to repeat.

| What changed? | What to repeat |
| --- | --- |
| A consumer's fallback or preference | Revisit the decision and its downstream consequences. Keep the original verdict, including `None`. |
| A grading reference or tolerance | Regrade and refresh dependent state answers if the same terms, units and evidence still suffice. |
| A query domain, chemistry binding or usable site set | Recheck eligibility and coverage. Reuse only evidence sufficient for the new question. A wider cutoff can require a new search. |
| A missing prerequisite became available | Evaluate the affected check with the new evidence. Retain the previous result on its original inputs. |
| A repair changed the structure | Evaluate the new candidate on its own snapshot. Recompute affected paths, measurements and grades. |

In particular, a [shared rigid motion](atom-completion-transitions.md#coordinate-changes)
establishes how coordinates were obtained. Recheck the stored positions
even for an internal distance. Rounding can change its grade.

The workflow has its own state. A [rejected bonded repair](../../src/protrepair/workflow/engine/runtime.py)
can keep the parent structure and consume a search node. The planner
can act on that attempt even though every geometry reading is unchanged.
An execution record describes what ran. The selection records which
candidate, if any, replaced the parent. Neither follows from the other.
Use actual execution evidence when a backend outcome is not determined
by the recorded inputs.

Treat reuse of a rejection as a separate [sufficiency question](#when-is-a-summary-sufficient).
Two poses can give the same protein-only contacts but different contacts
when ligands are included. A summary sufficient to propose an edit can
therefore be insufficient to suppress it on another branch. Reuse requires
the same answer under the applicable baselines, authority, context and
decision rule. If the workflow tries the edit on the other branch, start
from that branch's parent and assess its own candidate.

See [workflow observations](workflow-observations.md) for how the planner
checks orientation and when a new measurement is necessary.

### Which equality does the caller need?

| Question | Compare | What agreement establishes |
| --- | --- | --- |
| Can the next batch read this result? | The trial's scope, selected prefix and **same intermediate snapshot** | The edits join on the same occurrences, including their evidence. |
| Did reversing independent contributions change the product? | Match the selected roles. Compare the atom inventory, isotope, XYZ, carried fields, field bindings, pose bases, creation evidence and charges by atom. Compare edges by mapped endpoints and attributes, plus the relevant sequence and chemical decisions. | These observations agree regardless of slot order. This says nothing about the path taken or a consumer that observes order. |
| Should the planner suppress an action? | The proposed action and the [attempt](../../src/protrepair/workflow/planning/action/attempt.py) under the action's reapplication rule | This particular proposal is blocked or remains available on this branch. |

Resolve a source handle in its own declaration table before comparing
evidence across reads. Use the established site correspondence and the
declarations it exposes. An equal ordinal proves nothing. Preserve
unresolved comparisons rather than pairing by row order.

For example, [applying lysine patches](../../src/protrepair/transformer/polymer_microstate.py)
for the side chain and backbone N in opposite orders can place `H`
before or after `HZ1`, `HZ2`, `HZ3` in the atom array. The current
[H action](../../src/protrepair/workflow/actions/hydrogen_completion.py)
uses the ordered structure as its reapplication context.

To test whether order matters, use ATOM rows A:3-13 of
[1UBQ](../../tests/fixtures/pdb/span-reconstruction/1ubq.pdb), request
complete H coverage and apply terminal augmentation first. Prepare
two inputs with equal atoms and bonds by name. Record an H attempt
on one, then ask the planner about each. Reverse the roles. In both
controls below, the attempt blocks only its own order. Execute the
same proposed H action separately on both inputs without suppression:

- Reverse the two patches at LYS A:6. The resulting atom fields and
  bonds still agree by name, as do the repair events and issues.
- Instead, set occupancies to 1 and B factors to 10 before ingress,
  except for ILE A:3 CG2 with occupancy 0.43. After terminal augmentation,
  move CG2 to the first residue-local slot in just one copy. Ten new H
  atoms take different occupancies at identical XYZ. Repeating with
  THR A:7 OG1 instead of ILE A:3 CG2 changes six.
  Varying just the B factor (17 instead of 10) changes that field on
  the same sites. With uniform fields neither difference occurs.

The second control exposes the [first-atom copy](../../src/protrepair/transformer/completion/shared/patch.py).
Ignoring slot order in the retry key now would hide an observable
difference. In [refinement preparation](atom-completion-transitions.md#what-does-a-reader-need-at-the-point-of-use)
the copy can even change which atoms survive. These paired attempts
test the decision directly; they do not establish that a workflow
normally visits both orders.

Keep the [run bindings](../../src/protrepair/workflow/engine/processing.py)
fixed for a retry. Switching the backbone binding can change the
[stationary H list](atom-completion-transitions.md#what-does-a-reader-need-at-the-point-of-use),
but each [workflow run](../../src/protrepair/workflow/engine/runtime.py)
starts with new planner memory. Carrying an attempt across runs would
test a different lifetime.

The [planner](../../src/protrepair/workflow/planning/planner.py)
records an attempted action even if the operation publishes no edits.
Read the existing attempt fields as follows:

```text
Attempt  = { action: Transformer, evidence: HistoryOnly | On(input) | Bonded(input, feedback) }
Feedback = { failure: Optional Reason, coupled_atoms: Sequence AtomRef, residual_focus: Bool }
```

Compare the action first. A matching branch-only action needs no
structure comparison. `HistoryOnly` cannot prove equal input for an
input-sensitive action. For `On`, compare the retained input with the
action's current reapplication context. Bonded feedback requires the
actual input: a refusal blocks that input only, while feedback without
a failure blocks the matching action on the branch.

During comparison, preserve the live order and record the planner's
answer separately. Changing the retry key requires showing that the
omitted distinctions cannot affect the [next operation](#can-we-update-the-summary)
under the chosen rule. Per-atom agreement alone does not justify
changing structure equality or sorting all producers.

## First application: a link across a residue boundary

### Separate relationship, order and reference

Use the selected canonical topology for connectivity. A source record,
a projected local neighbor and a published bond are not interchangeable.
Keep [source resolution](../../src/protrepair/structure/source_connection.py)
at ingress. A contradictory input already rejected there remains an input
error. For a surviving occurrence:

| Evidence | What follows for the proposed junction check |
| --- | --- |
| Unambiguous canonical covalent relationship, order unresolved | The connection exists. Measure the length and incident angles. Do not assume single order, valence or a reference. |
| Known order too | Same keys. Grade only if a reference actually covers this chemical state and term. |
| Unknown relationship, conflicting endpoint identity or alternative attachments that cannot be distinguished | Preserve the uncertainty and any measurable separation. No new bonded exemption from this evidence. |
| Expected partner absent | Record a missing inventory or custody fact. Block any already specified term that needs it. Do not manufacture an observed bond. |
| No record | No new connectivity evidence. Distance can raise a proximity finding, not create the missing graph edge. |
| Metal coordination, hydrogen bond, disulfide, peptide or cap | Keep the existing relationship-specific rules. Do not turn a coordination or hydrogen bond into a covalent path. |

Connectivity and chemical consistency can disagree. An explicit bond can be
present in a graph with an invalid valence. Report the contradiction; neither
delete the bond nor turn that contradiction into a passing geometry grade.
Multiple distinct bonds at a center are not by themselves conflicting evidence.

### Enumerate terms before applying a contact mask

For the first comparison, take ordinary inter-residue covalent links with a
retained non-polymer endpoint, including two retained components. Leave water,
caps and specialized junctions to their current policies. Use roles and
relationship evidence, not component names, atom spelling or measured distance.
Do not let an uncertain special case fall through to a more permissive rule.

```text
BondKey   = unordered(a, b)
AngleKey  = (center, unordered(outer1, outer2))
PairKey   = unordered(a, b)

for each qualifying junction a--b:
    emit BondKey(a,b)
    for (center, other) in [(a,b), (b,a)]:
        for arm in eligible covalent neighbors(center) except other:
            emit BondKey(center, arm)
            emit AngleKey(center, arm, other)
```

These are keys for realized paths. Keep expected terms keyed by their
chemical roles until each role maps to an atom. A missing required atom
is an inventory failure and blocks the corresponding distance.

Use incident bonds in the full snapshot. Each arm needs its own evidence.
The comparison uses realized canonical covalent edges, including typed
order-unknown edges. It does not fill a missing arm from an isolated dictionary,
an untyped connection or a nearest atom. H/D/T participates with an unambiguous
covalent parent. Keep unresolved arms and unavailable coordinates explicit.
An unknown relationship can leave a candidate arm unresolved. Record that
possibility separately from the list of verified paths. Without a complete
neighborhood definition, the list establishes coverage of published bonds
only, not all expected bonds.

Deduplicate keys, not paths by endpoint alone: two centers in a ring give
two angles. If two junctions supply the same angle, measure it once and retain
both origins. Use the middle atom of a path even if the caller is interested
only in the outer pair. Order-sensitive terms such as signed volumes keep the
reference ordering. Distinct or incompatible targets for one key require a
reference decision, not last-writer wins.

### When does a path explain a close pair?

Keep the original contact report. Alongside it, classify each close pair
using the paths above. Connectivity determines the path, even if no
coordinates can be used. For this comparison, a **new** exclusion also
needs a measurable geometric witness:

| Path | Steric treatment for this comparison | Corresponding observation |
| --- | --- | --- |
| A-B | Exclude A,B if witnessed | A-B length |
| A-B-C | Exclude A,C if witnessed | A-B-C angle and both lengths |
| A-B-C-D | No exclusion from this path | A,D remains eligible under the contact policy |

Measurable means finite results from usable coordinates. An angle requires
two nondegenerate arms. A collinear angle or an extreme length is still
measurable. The witness need not be within tolerance or even have a reference.
Keep its grade in the bonded report. Otherwise stretching a bond could
reclassify it as nonbonded, precisely when its length matters most.

One witnessed path suffices. In a ring, another path through an unusable
center remains blocked in the bonded report. Count the pair once. For usable
outer atoms A and C, use the first applicable row and keep all gap reasons:

| Evidence for A,B,C | Contact comparison for A,C |
| --- | --- |
| Direct length or two-bond angle and lengths witnessed | `Inapplicable(BondedNeighbor)`, with a link to the witness |
| Verified paths exist, but none has measurable geometry | `Observed(separation, Ungraded(UnusablePathWitness))` |
| A relevant relationship is unresolved and there is no independent witness | `Observed(separation, Ungraded(UnresolvedPath))` |
| No qualifying evidence for this pair | Keep the existing result. This does not prove the atoms are unbonded. |

Here `separation` includes the raw overlap when the radii are available.
An ungraded contact stays visible without counting as either a definite
nonbonded clash or a clean result. If A or C itself lacks usable coordinates,
the distance is blocked. A spatial search that could not enumerate affected
pairs must record the gap at the missing atom.

A three-bond path is not a blanket exemption for an entire residue pair.
Nor should this rule replace existing same-residue or adjacent peptide hop
policies. In particular, do not extend the residue-local traversal in
[polar chemistry](../../src/protrepair/chemistry/polar_contacts.py) to a
global shortest path: it also contains projected neighbors. An unsupported
ligand fragment should leave its unexplained contacts visible.

### Select the result, not the chemistry

Fix a snapshot, its usable sites, the chemistry and the query profile.
A **touching** view selects keys with at least one operand in the focus.
For nested focuses `F ⊆ G`, we can restrict a view of `G` to `F`.
Restricting to the same focus does nothing, and restrictions compose:

```text
restrict(F, view_F)              = view_F
restrict(F, restrict(G, whole))  = restrict(F, whole)
query_at(F)                      = restrict(F, whole)
```

The last equality tests an optimized query against the whole result.
For contacts, discarding path explanations must also commute with
restriction: `raw(restrict(F, report)) = restrict_hits(F, raw(report))`.
Both routes keep the same hits in the same order, including duplicates.
The converse operation, recovering explanations from raw hits, fails
the [sufficiency test](#when-is-a-summary-sufficient).

Compare keys, evidence, gaps and any promised order, not just counts.
An angle retains both lengths as evidence even if only one length is a
selected key. Restrict before counting: a hit touching two focuses occurs
once in their union. If the original search emitted two occurrences of
the same pair, both survive. Pair identity answers a different question
from occurrence identity.

Consider A-B-C with focus {A,C}. Both the contact and the angle touch the
focus. Requiring **all** operands inside it would keep the pair while dropping
its witness. Keep existing projected reports separate from this comparison.
With focus {B}, the angle is in scope but the A,C contact is not. A focus
filter is therefore insufficient for finding everything affected by moving B.

Cutting the structure down to the focus changes the question. Keeping
only the protein residue can remove its sugar partner and every crossing
hit. That result need not agree with a focused query in the intact pocket.

[Spatial pair generation](../../src/protrepair/diagnostics/clash_pair_generation.py)
is an optimization for proximity queries only. A shared index must cover
the widest requested reach, followed by each metric's own test. Keep
[vdW and near-covalent policies](../radius-policy.md#near-covalent-detection)
independent. A pair outside the vdW cutoff need not be outside the covalent
cutoff. Unknown radius or position cannot justify a negative search result.
Keep current public errors where a required radius is unavailable.

### Authority to grade

A reference must match the selected molecular state, atom roles, relevant
orders, units, convention and applicability of the term. Record its identity
and limits with the comparison. Retain any existing fallback under its own
profile. Neither a vdW threshold, a parser's invented bond, a minimizer's soft
window nor the deposited length supplies a new chemical tolerance.

For an unreferenced junction report the distance, the angle where measurable,
and changes between comparable poses. A positive length change is not by
itself a regression: the starting bond might have been too short. Removing
a false clash alone cannot distinguish an intact junction from a torn one.
Keep these results out of default selection until there is an independently
justified way to handle ungraded changes.

## Bonded geometry and contact assessments

The first diagnostic answers two questions: "What geometry did we observe
at the junctions?" and "Which existing vdW hits can those paths explain?"
The second question needs the first. The reverse dependency would lose every
bond stretched beyond the contact cutoff.

### Field domains

Fix one snapshot and one whole-structure clash search. Start with two sets
of [atom references](../../src/protrepair/structure/labels.py):

- `D` contains every atom of the polymer and retained ligands, including
  H/D/T. Waters are outside this profile.
- `S` is the subset of `D` bound to sites in that search. An atom in `D`
  can have a topology record even when it is absent from `S`.

The domains below constrain the values a producer can return. A name such
as `Angstrom` specifies a unit and a range, not a new Python class.

```text
Pair          = (low, high) in D * D with low < high in AtomRef order
Order         = None | positive integer excluding bool
Role          = Junction | SupportOnly
LinkCause     = UnknownRelationship | UnverifiedHydrogenParent
Angstrom      = finite float >= 0
Degrees       = finite float in [0, 180]
Separation    = Angstrom | UnavailableEndpoint | NonfiniteDistance
AngleReading  = Degrees | BlockedByArms | NonfiniteAngle
```

**Edges.** Use the [canonical bond](../../src/protrepair/structure/topology.py),
not the order reported in a source file. `None` means only that the order
is unresolved. There is no upper bound of three in this representation.
Aromaticity is a separate topology fact. The comparison projects the order
but does not assign aromaticity, validate valence or select a reference.

For a pair with both ends in `D`, set aside
[peptide caps](../../src/protrepair/chemistry/peptide_caps.py), including
unresolved cap links. The ligand profile uses the following partition:

| Canonical record | Evidence available to this comparison |
| --- | --- |
| No record | No edge or uncertainty row |
| `DISULFIDE`, `METAL_COORDINATION`, `HYDROGEN_BOND` | Outside the new path rule |
| `UNKNOWN`, even with a positive order | `UnknownRelationship` |
| `COVALENT` involving H/D/T without a unique supported parent matching the other end | `UnverifiedHydrogenParent` |
| Remaining `COVALENT`, including unresolved order | Verified edge |

For H/D/T require the same heavy parent in the topology's
`residue_hydrogen_anchor_by_name` projection. The projection alone can
resolve identity from an untyped source record. It cannot turn `UNKNOWN`
into `COVALENT`.

In this profile a crossing joins distinct residues, at least one a retained ligand. A
verified crossing has role `Junction`. A verified edge that is not a junction
has role `SupportOnly` if it shares one endpoint with a junction. Omit other
verified edges. Only a junction can explain a direct hit. A support arm
can help explain a two-bond hit.

The internal [completion query](../../src/protrepair/diagnostics/junction_geometry.py)
also measures crossings between polymer residues, including typed
disulfides. A polymer C–N port pair can supply an arm but does not start
a crossing. Coordination and hydrogen bonds still supply neither. Both
profiles use the realized graph: an absent bond produces no angle row.

**Readings.** Apply the following rules in order. A failure tag carries no
numeric sentinel or free-form list of atoms.

1. For a verified or uncertain edge, return `UnavailableEndpoint` if either
   end is outside `S`. The affected atoms are exactly `ends` intersected with
   `unavailable`. Otherwise return the Euclidean distance in angstrom or
   `NonfiniteDistance` if the calculation is not finite.
2. For an angle, inspect **both** arm readings. An arm blocks the angle
   if its distance is unavailable, nonfinite or at most the
   [geometry norm epsilon](../../src/protrepair/diagnostics/geometry.py)
   (`GEOMETRY_DEGENERATE_NORM_EPSILON`, currently 1e-12 angstrom).
   Return `BlockedByArms` if either blocks. The two length records identify
   every affected arm and why it blocks.
3. Otherwise return the angle in degrees or `NonfiniteAngle` if the
   calculation is not finite. Check finiteness before clamping a cosine.
   Collinear arms can give 0 or 180 degrees. A distance of zero is a valid
   measurement but supplies no direction.

### Record shapes

Keep the assessments internal. Use frozen dataclasses with slots, tuples
and unions for the readings shared with consumers. The junction
geometry profile requests no chemical comparison. Its numeric readings
are `Descriptive`; the other variants identify why a reading is `Blocked`.
An uncertain edge can have a measured separation without establishing a bond.

```text
Reference     = None | JunctionTarget | ReferenceGap
BondLength    = { ends: Pair, order: Order, role: Role, distance: Separation,
                  relationship_type: COVALENT | DISULFIDE, aromatic: bool,
                  reference: Reference }
BondAngle     = { left: BondLength, right: BondLength, angle: AngleReading,
                  outer_distance: None | Separation, reference: Reference }
UncertainEdge = { ends: Pair, order: Order, reason: LinkCause, distance: Separation }
UncertainPath = Direct(UncertainEdge) | Via(BondLength, UncertainEdge)

BondedGeometryAssessment = { unavailable: frozenset[AtomRef],
                             lengths: tuple[BondLength, ...],
                             angles: tuple[BondAngle, ...],
                             uncertain: tuple[UncertainPath, ...] }

ContactPath       = BondLength | BondAngle | UncertainPath
Contact           = { hit: StericClash, paths: tuple[ContactPath, ...] }
ContactAssessment = { policy: ClashPolicy, unavailable: frozenset[AtomRef],
                      contacts: tuple[Contact, ...] }
```

`None` in `reference` or `outer_distance` means the ligand profile skipped
that query. Completion measures the outer pair even when the center is
unavailable or the pair lies outside the contact cutoff. It looks up
[product references](../../src/protrepair/chemistry/restraint/junction.py)
separately, so a blocked angle can still have a target. An unresolved
order, unresolved roles, conflicting targets or no applicable entry
leaves a `ReferenceGap`. Neither a target nor a gap grades the reading.

The fields constrain each other. For a whole-structure binding:

| Field | Admissible contents |
| --- | --- |
| `lengths` | One row per edge with a role, keyed by `Pair`. A junction encountered as an arm keeps its role. |
| `angles` | One row per [angle key](#enumerate-terms-before-applying-a-contact-mask). Its arms are distinct rows in `lengths` with one common center and at least one junction. Order them by outer atom. |
| `uncertain` | One `Direct` per uncertain crossing. One `Via` per distinct junction and uncertain edge sharing exactly one endpoint. Reuse the junction row from `lengths`. |
| `policy` | The ligand query uses `ClashPolicy(include_ligands=True)`. Completion also includes H–H hits and runs a separate near-covalent search. |
| `unavailable` | Both assessments share the same immutable set `D - S`, including every atom of a residue that lost all its sites. |
| `contacts` | One row per original `StericClash`, preserving order and multiplicity even when a path explains the hit. |
| `paths` | All matching direct junctions, angles and uncertain paths from the bonded assessment, in that order. Empty if none match. A support-only length cannot appear on its own. |

All three geometry tuples can be empty. A blocked reading keeps its key.
An empty raw report can coexist with measured or blocked terms. Order
lengths by pair and angles by center then outer pair. List direct questions
by pair, then two-edge questions by junction pair and uncertain pair.
Never reorder the original hits.

For example, if A and B are in different residues and B and C are in
the same residue:

```text
A -- B --? C    junction A-B: Via records uncertainty for A,C
A -? B --- C    uncertain crossing A-B: Direct only, no path to C
```

Never start a traversal from an unknown link, chain two unknowns, or use
an absent record as an uncertain edge. A missing partner belongs to the
inventory or custody check. This report covers recorded paths, not the
completeness of an inferred molecular graph.

### One binding for both checks

Bind a fresh, whole-structure [clash context](../../src/protrepair/diagnostics/clashes.py)
with `ClashPolicy(include_ligands=True)`. This includes H sites but excludes
H-H pairs. Capture the actual policy, including its tolerances. A
metric-neutral pair policy cannot reproduce the cutoffs.

1. Record the unavailable atom references as the context binds the sites.
   Check the full domain `D`, including residues for which no site survives.
2. Build `BondedGeometryAssessment` from the
   [topology](../../src/protrepair/structure/topology.py), including edges
   incident on unavailable atoms. Measure using the bound sites only.
   This check needs no spatial search results.
3. For each hit from the same context's contact search, attach the paths
   that match its outer pair. Keep the geometry even if there are no hits.
   A search error still propagates. It cannot yield an empty contact list.

Keep this binding private to diagnostics. Do not accept independently
computed hits, paths or usability masks. The same structure can have
different [usable atoms](../../src/protrepair/structure/backbone_availability.py)
in different repair branches. Even with identical coordinates, peptide port
reservations can change which cap contacts count as clashes. Reuse chemistry
and contact observations only while backbone availability, peptide ports
and site protonation requests retain their original bindings.

The [focused candidate query](../../src/protrepair/diagnostics/junction_geometry.py)
uses the caller's search policy. Excluding ligands removes ligand junctions
from its domain. Excluding H removes H arms. Neither exclusion adds an
`unavailable` entry. Search the whole pocket for pairs touching the focus,
and retain each angle that has at least one atom in the focus, including
its other arm. The availability record still covers the whole search domain.

### What to derive

Each contact derives its disposition using the
[witness rule](#when-does-a-path-explain-a-close-pair). The original
`ClashReport` is the projection of every `hit` in order, before applying
that rule. Never rebuild overlap from the cutoff or maintain a second
list of hits. On a focused view, `raw_report()` returns only that view's
hits. The [branch observation](../public-api.md#process-result) carries the
polymer-ligand rows directly so that callers can distinguish them from the
diagnostic search, which can also find ligand-ligand pairs.

The contact record answers **which hits occurred on the bound sites, and
which paths explain them?** Compute counts and focused views from that
record without consulting the current repair branch. It cannot by itself
establish [coverage](#coverage) of a broader population.

Both views retain the binding's `unavailable = D - S`. This is context,
not the set of gaps in every query. Interpret each view together with
its focus and domain, which the rows alone cannot recover:

- **Recorded geometry.** A missing coordinate blocks a selected term
  that uses it. The key is known, so enumeration can still be closed.
  An unrelated unavailable atom has no bearing on that term.
- **Spatial contacts.** An unpositioned atom outside the focus can affect
  a pair touching the focus. Unless the profile or independent evidence
  rules that pair out, a search of positioned sites cannot establish its
  absence. An empty focus admits no touching pairs, whatever the binding's
  unavailable set.

For instance, hide the coordinates of an unconnected ligand atom. A
nearby junction's lengths and angles can remain fully assessed while
the question of a contact with that atom stays open.

Compare the old and proposed interpretations in tests. The two assessments
are the diagnostic outputs. During this comparison the existing issue
projection and workflow scores use the original results.
Near-covalent detection has different cutoffs and direct exclusions.

## Compare structures without moving the goalposts

### A repair is a transition

The input says what was entrusted to the run. The parent says what this
particular operation could make worse. The candidate supplies the new facts.
Use the baselines required by the operation, as the
[stationary-water guard](../../src/protrepair/diagnostics/water_contacts.py)
already does. An omission at ingress is a separate observation.

The workflow binds the edit scope to one operation on this input and
parent. The edit account describes what the operation proposes, including
site correspondence, unresolved matches, coordinate and field writes,
and chemical edits. Compare it with the parent and candidate to catch
undeclared changes. A refit that lands on the old coordinates still counts
as a placement. Check its declared scope and resulting evidence before
reducing the result to a list of moved atoms. A coordinate-only operation
can change the basis of a position without changing a field binding or
granting creation credit.

Keep each result bound to its [subject](#a-small-algebra-for-the-results),
context and criteria. A stationary water clash can be milder in the
candidate than in the parent but worse than at the start of the run.
Measure the separation on each snapshot and compare the same pair
against both baselines on the transition. Passing that check cannot
authorize moving a protected atom. If the file reader fails, the
requested edge comparison on the readback is unavailable. The contact
measurements still stand.

1. Fix the requested domain, protected facts and authorized changes from
   the request, selected chemistry and applicable policy **before** generating
   candidates. Check the proposed edits against those limits. An
   authorized substitution can retire a role. A missing atom alone cannot.
2. Within a snapshot, use canonical atom references, not array indices.
   Across snapshots, use the operation's retained, removed and added atoms,
   selected alternatives, isotope identity and [recorded substitutions](../../src/protrepair/structure/provenance.py).
   A coordinate-only edit retains an occurrence. Removing and regenerating
   an H retires one and introduces another, even with the same name.
   For input-relative checks, include the input-to-parent correspondence
   in the account. Compose it with the parent-to-candidate matches.
   A known replacement breaks continuity. If the correspondence is
   unknown, keep the match unresolved. Uncertainty about a field on
   an unchanged atom need not prevent matching that atom.
3. Compare the union of required, baseline and candidate keys. Separate
   retained, intentionally retired, lost, introduced and unresolved matches.
   An atom disappearing from the candidate does not zero the old excess.
   If connectivity changes, recompute affected paths and eligibility.
4. Compare measurements on like terms. Compare excess only with the same
   reference and grading policy. Keep changes of reference, capability or
   coverage separate. Do not subtract the counts of unmatched findings.

The [edit account](atom-completion-transitions.md#the-edit-account)
binds each batch to the full structures on both sides, even if the
fitter saw neither the fragment nor its H. Combine contributions to
one batch before checking its coverage. Between batches, compose the
[matches](atom-completion-transitions.md#atom-correspondence) through
the same intermediate snapshot. Check the [assembled result](#checks-on-a-candidate)
against its required baselines. A sequence of authorized writes can
still leave an unacceptable product.

If the caller also requests a chemical comparison, a transition can
have these independent results:

```text
same attachment   yes
length            1.453 -> 4.453 angstrom
change            +3.000 angstrom
reference grade   Ungraded(NoReference)
motion permission determined by the operation
```

If a fixed observation moved without permission, the transition already
violates custody. A chemical length threshold is unnecessary for that
judgment. Conversely, permission to move an atom says nothing about the
plausibility of the result.

### Comparing contact coverage

Report contacts on each pose under the requested profile. To measure
change, match occurrences and compare like readings on the common
domain. The profile can stay fixed while a particular pair changes
eligibility.

| Evidence for a pair | What follows? |
| --- | --- |
| Eligible and measured on both sides | Compare overlap under the same rule. |
| A distance bound proves the old pair clear and a new reading shows a clash | Report a new clash. The bound need not determine the old distance or the size of the change. |
| Excluded on one side, assessed on the other | Report the exclusion and the reading. There is no overlap delta under this profile. |
| One endpoint added, removed or replaced | Check each incident pair on its own side. A replacement at the same address still breaks the match. |
| Unresolved correspondence, blocked endpoint or incomplete search | Retain known findings and the gap. A missing result cannot establish clearance. |

For example, [preparation](atom-completion-transitions.md#which-poses-can-a-local-preparation-reopen)
can replace a placeholder position while preserving the H occurrence.
A clash at the new position still counts against any requirement for
a clear product. Excluding the old position gives no evidence of
increased overlap or credit for clearing a clash. A rule asking
only about comparable pairs cannot enforce a clear product by itself.

For a sparse implementation, revisit the union of both searches'
witnesses on both poses. Account separately for coverage and required
pairs even if neither search returned a hit. A changed topology, parent,
donor position or report scope can change eligibility without moving
either endpoint. Compare against fresh full searches before reusing
any local result.

### Readability and fidelity use different baselines

[Direct RDKit projection](../../src/protrepair/io/rdkit.py) starts with a
chosen graph. It checks that sanitization preserves the selected chemistry,
including bonds and charges. The [parser probe](../../src/protrepair/diagnostics/parser_readability.py)
starts with a rendered PDB. Retain the projection and reader options, including
water and hydrogen scope. The current no-CONECT profile is unobserved without
H. A successful parse does not prove that the intended graph survived.

A fidelity check starts from what the output profile promises to preserve,
plus any explicit diagnostic question such as "did this attachment survive?"
Align atoms first. Keep absent, extra and ambiguous atom matches separate.
For endpoints matched one-to-one, let E be the expected endpoint pairs and R
the read pairs in the same representation:

- Check E minus R for missing required edges.
- Compare R minus E against the **allowed** edges. A positive list of required
  edges alone cannot establish that every other edge is wrong.
- Compare attributes of shared edges only when the profile carries those
  attributes and both values are known. A missing order is not a changed order.

Keep partial matches useful. An unmapped endpoint blocks its incident edge
comparisons, not an independent mapped pair. If there is no comparable parsed
graph, edge fidelity is unavailable. Extra proximity witnesses in the current
probe are not an exhaustive graph difference. A diagnostic about a lossy
profile does not add a preservation promise to that format.

## How to evaluate the proposal

### What counts as an improvement?

Run the current and proposed workflows on the same inputs and requests.
Keep refusals and partial repairs in the comparison. Report how often each
workflow meets the requested goals across the full set of inputs.

Assess both outputs against the same independently chosen references and
checks. A changed score cannot validate its own choice. Respect the requested
chemistry, allowed edits, caller's branch policy and file contracts in both
runs.

Ask two questions separately:

1. **What remains wrong with the returned structure?** Check the required
   atoms and attachments, bonded geometry, stereochemistry and genuine
   nonbonded contacts. Report gaps in what could be assessed. A defect
   inherited from the input still matters.
2. **What did the repair change?** Compare the result with the input and
   each edit with its parent. Distinguish defects fixed, introduced, worsened
   or left unresolved. Losing an atom or a measurement can remove a finding
   without fixing anything.

For example, rotate a linked Asn side chain while keeping its sugar fixed.
Compare the attachment length and the identities of the close pairs before
and after the rotation. A lower overlap can favor the rotated pose even
when the attachment stretches. Repeat with and without H so that a parser
check available in only one run cannot stand in for the geometry check.

### Migrating diagnostics

**Keep the first change observational.** The structure owns realized bonds and
identities. Selected chemistry owns expected roles. The restraint provider owns
reference applicability. Diagnostics can enumerate paths once per binding and
let bonded and contact checks consume the same path evidence. The file adapter
owns rendering and atom correspondence. Workflow policy decides which
observations affect admission, [branch preference](../../src/protrepair/workflow/engine/reporting.py)
or motion. Do not reconstruct coverage from a score.

Introduce the assessments alongside the existing consumers. Avoid a switch
inside `should_ignore_pair`: it also feeds near-covalent searches, H cleanup
and cap placement. Compare the same snapshot with and without the proposed
exclusions. Preserve raw hits for the same query so a change in their
interpretation can be distinguished from a change in the search.

Migrate one validator at a time. Retire duplicate calculations once the
validator meets its contract on every supported path. Keep a projection
while a caller or public contract needs it. Evaluate a new selection policy
on its own merits, including cases where it picks a different structure.

Bind connectivity to the constitution and topology, and any interpreted facts
to their actual evidence and library. A cache of evidence-dependent results
must compare the applicable atom evidence even when the geometry and
residue provenance agree. Bind source row references to the declaration
table that issued them. Equal ordinals in different tables cannot justify
reuse. Bind measurements to the current pose, usable coordinates and
query profile. A coordinate-only replacement can reuse
pure incidence but not measured angles, neighbor cells or donor geometry.
Rebuild on a change of interpretation. Do not persist an exemption across
packing, mutation, projection or re-entry merely because the atom names match.

With an incident-edge index, visiting junction arms costs the sum of the
endpoint degrees over the selected links. Account separately for building
the index, qualifying parents and sorting the output. Avoid all-pairs graph
traversal. Keep existing spatial searches and exercise their prepared
and streaming forms. Measure total workflow time and memory before deciding
whether to cache anything else.

### Discriminating checks

| Perturbation | What must be distinguishable |
| --- | --- |
| Request readability and edge fidelity. Withhold the reader, stop after one answer, then supply a reader that rejects the file. | First, one unavailable answer and one pending slot. Next, a negative readability result and no readback for edge fidelity. A failed lookup would establish no missing reader. |
| Fail the first of two steric checks with the same exception in either order. Then fail their shared preparation instead. | The two pending slots agree in all three runs. The failed work and the requests never called differ. |
| Stop after the first answer, during the second call or in the rule. Retry on the same path and reuse the first answer. | Identify the interruption and the original call. Only the retry can supply the new decision. Count each execution once. |
| Compare an empty polymer scope to a complete peptide with no excesses. Repeat with one missing chain. | Empty, within tolerance and incomplete coverage survive reporting even with no outliers. |
| Assess a distance without a reference, change a consumer fallback, then supply the reference | The fallback leaves the measurement and missing verdict unchanged. Only the new assessment can supply a grade. |
| Set an arm length to zero, to the norm epsilon, then just above it | All three lengths are measurable. Only the third can support an angle. Both 0 and 180 degrees are valid readings. |
| Make one outer atom unusable and the opposite arm degenerate | One missing endpoint, one measured short length and both reasons for the blocked angle survive together. |
| Move a linked fragment out of search range | Length and incident angles keep their keys. A contact can disappear. A reader can lose the edge. |
| Keep only an isolated template for the far side | A local projected neighbor is not a realized arm. Retain unexplained contacts and record gaps. |
| Move the only unknown relationship from a local arm to the crossing | Only a verified crossing can extend uncertainty to an outer pair. The raw hit is preserved in both cases. |
| Add a second path, a cycle, an unrelated close neighbor and a three-bond contact | No double-counted pairs, distinct angle centers, no blanket residue-pair exemption. |
| Add H/D/T, remove its parent evidence, or make a center unusable | Additional supported terms, blocked observations and coordinate gaps remain distinguishable. Never use an unresolved placeholder as a position. |
| Select one endpoint, both endpoints, or only the middle atom | Compare touching results with the corresponding whole-report filter, including path witnesses. |
| Hide a disconnected atom, then reveal it close to or far from the focus | The focused junction terms agree in all three cases. Only the positioned cases settle whether the atom is close. |
| Retain a parent after a rejected attempt | Measurements on an unchanged binding agree. Attempt history and remaining budget can differ. |
| Propose the same movement with and without permission to move that atom | The measurements agree. The unauthorized edit cannot pass even if every measurement improves. |
| Keep the parent and candidate fixed. Change only the run input so the candidate worsens a water clash relative to that input | The parent comparison stays the same. The input comparison must expose the regression. |
| Remove, reorder or replace an occurrence; change a target definition | No spurious improvement through loss of evidence, slot renumbering or a different reference. |
| Reuse a prepared basis on another pose and then on a different graph | Pose-dependent answers agree with a fresh computation. Incompatible evidence must not be reused. |
| Compare native projection, sanitized readback and mapped edges. Change only the file profile. | A readable but disconnected graph and an unobserved profile remain distinct. Neither projection nor readback changes the original snapshot. |

For small graphs, compare the junction-first traversal with an independent
oracle: for each pair, inspect the direct edge and every possible third atom.
Check the set of centers and reasons, not just the final count. Reversing
edges or visiting a support arm before its junction must not change the
result. Projecting every contact view back to its original hit must recover
the exact input tuple, including order and multiplicity.
Compare a residue focus with the [existing focused search](../../tests/unit/test_clash_diagnostics.py)
on the same binding, with and without its prepared pair index.

To test [repeated updates](#can-we-update-the-summary), use the
[four-atom fixture](../../tests/unit/test_junction_geometry.py) with
CA at the origin, bonds CA–CB and CB–Y, and unbonded X on the z axis.
Start X at 3.125 or 4.125 Å and subtract 0.25 Å twice. With the fixture's
2.8 Å C–C cutoff, the two poses give identical junction readings and hit
lists initially and after one move. Only the nearer start produces a
CA–X hit after the second move. Checking the first update alone would
miss the loss of information in those projections. A fresh search bound
to each moved pose supplies the comparison.

### Same contacts, different evidence

Take [`deposited_glycan(SER).read()`](../../tests/support/glycosidic_links.py).
With `with_bonds`, vary only the current OG-C1 edge. Keep the coordinates
and original observation fixed. All five inputs give the same existing
ligand-inclusive report, including four hits across this junction. The
proposed comparison distinguishes them as follows:

| OG-C1 relationship | Order | Proposed evidence for OG-C1 | Proposed interpretation of the four hits |
| --- | --- | --- | --- |
| `COVALENT` | `None` or 1 | `BondLength` with role `Junction` and that order | OG-C1 has a direct witness. CB-C1, OG-C2 and OG-O5 have angle witnesses. |
| `UNKNOWN` | `None` or 1 | `Direct` with reason `UnknownRelationship` and that order | OG-C1 remains ungraded. The three other hits stay unchanged. |
| No record | No order field | No row | All four hits stay unchanged. |

Three further controls distinguish missing paths from missing coordinates:

1. Restore OG-C1 and change only C1-C2 or only C1-O5 in the first sugar. The
   existing ligand-inclusive report gives four contacts across this junction
   in every variant. All four have a measurable one- or two-bond path if only
   the order is removed. Three do if the arm is removed or its relationship
   becomes unknown. The local polar graph still reports one hop for that arm.
   Using it to justify the fourth exclusion would hide the loss of evidence.
2. In the unchanged Ser graph, simulate C1 being unusable when binding the
   contact context. The full, focused and projected searches still report
   OG to C2 and OG to O5. Both distances are measurable. The angles at C1
   are blocked, so the comparison must retain both contacts as ungraded.
   Repeat with every site of the first sugar unavailable: the crossing hits
   disappear but all its atom references must remain in the missing set.
   Inspect the result after leaving that scope, then make a fresh comparison
   with all sites usable. Only the fresh result should change.
3. After H preparation, translate both sugars together by 3 angstrom along
   the attachment, keeping the topology fixed. Each attachment has three
   heavy-atom angles; the Ser and Thr examples each add one H-containing angle
   and the Asn example adds two. The terms must survive the translation from
   1.453 to 4.453 angstrom. The existing polymer goal covers none of these
   crossing terms.

Before changing a default, repeat on independent depositions and unrelated
link chemistries. Include intact and distorted links, missing local graphs,
coordination, peptides, caps, disulfides, retained waters and structures with
no junctions. Report coverage, residual false contacts, genuine new or
worsened contacts, reference quality, changed branch choices, source movement
and cost separately. Compare full workflows as well as isolated diagnostics.
A lower clash count by itself is not evidence for adoption.
