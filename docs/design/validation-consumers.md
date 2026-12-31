# Which validation results can a caller reuse?

At `c62d80a5`, moving an atom that the workflow has refused to rebuild can
change whether a bonded-geometry goal succeeds. The diagnostic ignores the
atom. The goal counts it. That is the first place to share an observation:
both callers need to know **which terms were actually measured**.

This audit applies the [summary test](structure-validation.md#when-is-a-summary-sufficient)
to the current workflow. The examples below use `process_structure` unless
marked as diagnostic or fixed-pose comparisons. The proposed changes concern
the evidence passed between callers. They leave thresholds, scores and
permission to move atoms open to separate decisions.

## A refused atom changes the goal and the plan

The [heavy-geometry diagnostic](../../src/protrepair/diagnostics/geometry.py)
drops unresolved coordinates and lists outliers, including fallback findings.
The [bonded goal](../public-api.md) requires qualified intra-residue heavy
bonds and angles. [Its observation](../../src/protrepair/state/bonded_geometry.py)
independently counts terms from stock references, atom identities and ordered
covalent edges. It checks for unresolved reference chemistry, but misses the
current branch's coordinate exclusions. It counts a bond without measuring
it and tests angle degeneracy on the excluded coordinates.

Use the two [partial backbone fixtures](../../tests/workflow/test_partial_backbone_placement.py)
with the rebuild request and `BondedGeometryState.WITHIN_TOLERANCE` scoped
to the affected residue. Compare the default shifted placeholder with the
same atom placed on its rebuilt partner. The returned structures agree on
all other positions, scalars, identities and topology.

| 1UBQ residue | Rebuilt / refused | Terms counted with shifted / coincident placeholder | Terms counted only when shifted | Term counted in both despite refusal |
| --- | --- | --- | --- | --- |
| Lys6 | C / O | 16 / 15 | CA-C-O | C-O |
| Gly10 | CA / N | 5 / 4 | C-CA-N | CA-N |

Neither fixture showed a qualified outlier. In each case the shifted input
gave `ALREADY_SATISFIED` and preference `(0, 0.0)`. Coincidence made one
angle undefined, giving `UNMET`, no observed verdict and `(1, 0.0)`.
The first component of the preference counts unassessed residues and
missing chains.

Now add 0.85 angstrom to the x coordinate of Lys6 NZ in both inputs.
Both report the same CE-NZ outlier. Only the shifted case qualifies the
residue for a [repair proposal](../../src/protrepair/workflow/planning/default_action_registry/bonded_geometry_proposals.py).
The relaxation guard refuses the attempt. Neither run repairs CE-NZ.

**Required distinction.** Check branch availability before reading coordinates.
Count a term only if it was measured. Mark affected terms as unassessed
and retain independent violations. With these inputs the goal should be
unmet in both poses: unknown without the NZ defect, `OUTLIERS` with it.
Filtering by occupancy would also discard the valid modeled C or CA.

## A skipped center and an inapplicable check

The [stereochemistry diagnostic](../../src/protrepair/diagnostics/stereochemistry.py)
tests signed volume only when the center and all three neighbors are
available. It records which centers passed, failed or lacked a usable atom.
The [state calculation](../../src/protrepair/state/structure_observation_rules.py)
summarizes those same measurements. For example, Ile3 needs CB, CA, CG1
and CG2 to check CB. Refusing to rebuild O leaves that check intact.
Refusing CA prevents it. A successfully rebuilt CA counts even when it
retains zero occupancy and O remains unresolved.

During a backbone rebuild, the planner excludes residues with unresolved
backbone placements from side-chain correction. The binary stereochemistry
penalty is 1 if any violation remains outside that exclusion, otherwise 0.
This lets a correction on another residue reduce the penalty.
The [correction phase](../../src/protrepair/workflow/engine/reporting.py)
still reports a measured violation on an excluded residue as a defect.
An unmeasurable center alone leaves the phase unresolved for lack of evidence.
When both occur, the [final geometry report](../public-api.md#final-geometry-checks)
lists both centers on the returned structure, independently of that phase.

The [side-chain warning policy](../public-api.md#side-chain-stereochemistry)
uses the final measurements. For each violation, keep the most recent
correction refusal that matches the residue, component, center, ordered
neighbors, expected sign and measured signed volume exactly. A later
observation of the same violation does not erase that explanation.
The returned `ValidationIssue` carries the explanation in its message.
The attempt itself adds no penalty under `ISSUE_BURDEN`.

Read the ATOM rows for one residue of [1UBQ](../../tests/fixtures/pdb/span-reconstruction/1ubq.pdb)
at a time, with no repair goals. The last column is the intrinsic correction phase.

| Input | Side-chain center measured | State | Score penalty | Phase |
| --- | --- | --- | --- | --- |
| Gly10 | No center defined | `NOT_APPLICABLE` | 0 | `CLEAR` |
| Ile3 | CB | `CONSISTENT` | 0 | `CLEAR` |
| Ile3 without CG2 | None, required neighbor missing | `UNASSESSED` | 0 | `UNRESOLVED` |
| Ile3 with CG1 and CG2 positions exchanged | CB | `VIOLATED` | 1 | `UNRESOLVED` |

The [phase controls](../../tests/unit/test_workflow_reporting.py) check
Gly10 with and without H and compare Ile3 before and after restoring CG2.
A deferred report still describes its original structure.

[Correction](../../src/protrepair/transformer/completion/stereochemistry/batch.py)
can temporarily remove atoms to rebuild a subtree. A missing neighbor can
make an inversion disappear from the violation list without fixing it.
Retain a rebuild only when the original heavy sites remain, the targeted
centers pass and the residue has no remaining violation. Restore rejected
residues from the input, then check the retained subset again: a restored
contact can invalidate a modeled backbone. Each retry removes at least one
candidate.

A corrected side chain can also clash with a rebuilt backbone on another
chain. The [correction step](../../src/protrepair/transformer/completion/stereochemistry/correction.py)
checks that every backbone target usable before the edit stays usable after
the heavy rebuild and again after restoring hydrogens. For a partial fit,
this protects the atoms that were placed even if a peer remains unresolved.
If a batch fails this check, the workflow tries its two halves in residue
order, starting each from the last accepted structure. A single correction
that still fails leaves the original residue and a stereochemistry warning.
Only accepted corrections contribute repair events.

## A zero score with three meanings

In the [1AFC Ser17 window](../../tests/unit/test_geometry_interaction_facts.py),
run `add_hydrogens`, then retain a one-carbon ligand at
`HB1 + 1.78 * (HB1 - CB)` using Ser17 coordinates. Repeat after removing
only Cys16 HA. Both inputs have one polymer-ligand hit
(Ser17 HB1 against C1) and no heavy-atom hit. For a clean control, move
C1 to (35, 50, 35) angstrom before processing. Each run kept its input
coordinates.

| Polymer H inventory and ligand pose | Ligand context | Count used for ranking | Interaction phase |
| --- | --- | --- | --- |
| Complete, close | Consider if present | 1 | `UNRESOLVED` |
| Missing Cys16 HA, close | Consider if present | 0 | `CLEAR` |
| Either inventory, close | Ignore | 0 | `NOT_APPLICABLE` |
| Complete, distant | Consider if present | 0 | `CLEAR` |

[Interaction facts](../../src/protrepair/state/structure_interactions.py)
retain both counts. The workflow selects the heavy-only lower bound when H
coverage is incomplete. With ligand context off, the score supplies a neutral
zero without asking for those facts. The distant control scores zero after
an H-inclusive search. To distinguish the two `CLEAR` rows, inspect the
[branch observation](../public-api.md#process-result). In the second row
`ligand_contacts.hydrogen_inclusive_contacts` retains the HB1 hit even
though `selected_contacts` is empty. In the fourth row both tuples are
empty. Whether a known H contact should affect ranking under incomplete
coverage is a separate policy question.

Three further differences matter when sharing the search:

- [Protein self-contacts](../../src/protrepair/state/structure_geometry.py)
  leave the H-inclusive count absent when H coverage is incomplete.
  Interaction facts count contacts involving present H even in that case.
  Neither default search includes H-H pairs.
- A [residue projection](../../src/protrepair/state/structure_clash_observation.py)
  asks about pairs **inside** the selection. A [focused search](../../src/protrepair/diagnostics/clashes.py)
  asks about pairs **touching** it. Selecting Ser17 alone excludes the
  ligand hit from the first query but retains it in the second.
- The interaction count keeps only polymer to retained non-polymer pairs.
  Enabling ligands in a raw search does not by itself select that subset.

## A better score can hide damage

For [linked Asn](../../tests/support/glycosidic_links.py) in 2Z62 A:205,
hold the sugar fixed and rotate the amide by 180 degrees about CB-CG.
The [discrete selector](../../src/protrepair/transformer/discrete/axis_rotation.py)
sees four ligand-aware heavy contacts in each pose. OD1 replaces ND2 in
three pairs. The fractional overlap sum falls from 1.433 to 1.322 while
ND2-C1 lengthens from 1.453 to 3.588 angstrom. The [focused comparison](../../tests/unit/test_junction_contacts.py)
finds bonded paths for all four original pairs but only one after the flip.
The independent near-covalent search goes from zero hits to one.

When asked for local repair at A:205 on the H-prepared structure,
the workflow chose the flip as a starting pose. The [acceptance check](../../src/protrepair/transformer/refinement/acceptance.py)
rejected that pose. The [returned candidate](../../src/protrepair/transformer/refinement/local_pipeline/assessment.py)
had a relaxed ND2-C1 distance of 1.653 angstrom.

For a second fixed-pose control, translate both sugars 3 angstrom along
ND2-C1, away from Asn. At 4.453 angstrom the four heavy hits disappear.
The current ranking favors the translation. Experimentally excluding pairs
explained by bonded paths makes the contact comparison tie. The [no-CONECT parser check](../../src/protrepair/state/structure_parser.py)
accepts the H-bearing translated pose, but mapped readback loses the
attachment. With no H, the check gives `NOT_OBSERVED`. Both parser states
contribute zero incompatibility penalty. Measure the link independently of
the spatial search and compare mapped edges when fidelity is the question.

## Which evidence must survive a move?

These are the current comparisons in the code. They answer different
questions even when they start from the same contact search.

| Caller | Compared with | Information needed beyond a count |
| --- | --- | --- |
| [Regional packing](../../src/protrepair/transformer/packing/backbone_regions.py) | Full structure before merging region writes | Reject new contacts with atoms outside the region and increases in overlap above 0.001 angstrom. A substituted side chain cannot inherit a contact by reusing an atom name. Check water separately. |
| [Rotatable H cleanup](../../src/protrepair/transformer/completion/hydrogen/cleanup.py) | Best position so far for one H | Compare the count, total overlap and worst overlap against fixed heavy atoms, in that order. A better orientation can change partners. |
| [H-length repair](../../src/protrepair/workflow/engine/hydrogen_lengths.py) | Structure before the proposed moves | Reject any new or deeper steric or near-covalent contact involving a moved H, excluding bonded pairs. Include ligands and H-H in the steric query and same-residue pairs in the near-covalent query. Check parser regressions separately. |
| [Bonded trial](../../src/protrepair/workflow/actions/bonded_geometry.py) | Request parent | Reject changes to the set of assessed reference terms. Use the same steric hits for scoring and for identifying partners across the motion boundary after a rejection or when strain remains. |
| [Parser-witness scoring](../../src/protrepair/transformer/discrete/parser_witness_pre_untangle_scoring.py) | Candidate poses for the same cluster | A shared spatial index supplies two focused queries. Near-covalent counts and overlap remain separate from steric counts. |

The first four checks compare coordinate availability across the whole
search domain, even when they score only a few residues. For example,
lengthening an S-H bond can invalidate a nearby rebuilt carbon. The H-C
contact then disappears from the search. The length repair rejects the
move because it lost evidence about the carbon. An atom already unavailable
in both poses does not block unrelated work. An unavailable donor cannot
supply the angle for a hydrogen-bond exemption.

Rotatable H cleanup can reuse the fixed heavy atoms while it tries angles.
It checks availability again after applying all rotations and keeps the
original pose and report if it loses a site. Regional packing checks the
merged structure. After removing a region's writes, it checks the remaining
writes again because restoring the original atoms can create new contacts.
If only the combination loses evidence or fails the water check, packing
refuses the combination.

## Where to share results

[Axis rotation](../../src/protrepair/transformer/discrete/axis_rotation.py),
parser-witness scoring and local refinement use the same
[focused contact query](structure-validation.md#one-binding-for-both-checks).
All three score the raw steric hits, including those with a bonded path.
Axis rotation also scores the heavy subset and skips the near-covalent
search. The other two retain its cutoff policy and hits, even when the
search finds no pairs. Only parser-witness scoring shares a spatial index
between the two searches. Each new pose needs a new index or a fresh scan.

For local refinement, the [observation query](../../src/protrepair/transformer/refinement/observations.py)
uses the proposal's selected residues for geometry and stereochemistry.
It checks contacts touching those residues against the full pocket and
runs the no-CONECT parser on the entire structure except water. A distant
parser failure can therefore coexist with zero local clashes.

The [transformer](../../src/protrepair/transformer/refinement/local_pipeline/assessment.py)
applies the same query to the fallback and trial. Within a batch it can
reuse local metrics for the same fallback, selection and active chemistry
bindings. It measures each trial and any subsequent change to hydrogen
coordinates afresh.

The first trial to reach the whole-product check also establishes the
fallback's geometry, reference coverage, stereochemistry and contact
sites. Later trials can reuse these observations while the fallback and
bindings stay the same. Each move determines which contacts to check on
**both** poses. A different move can expose a different set of pairs,
so the transformer never reuses another trial's list of overlaps.
The [acceptance policy](../../src/protrepair/transformer/refinement/acceptance.py)
derives metrics from these reports and compares them without running
diagnostics again.

- **Term checks:** bind expected terms to the current branch once. Derive
  outliers and goal coverage from the same measurements and gaps. A fallback
  diagnostic can warn without qualifying a term for the goal.
- **Searches:** share a compatible search basis. Evaluate the requested
  pairs on the current pose. Keep the raw hits in search order for counts
  and reports. For pairwise comparisons, use the deepest overlap per
  unordered atom pair, separately for steric and near-covalent hits.
- **Reports:** carry the scope and observation mode alongside the answer.
  Apply a neutral default only where the consumer needs a number. Keep the
  reason for a missing verdict available to other callers.

The [assessments](structure-validation.md#bonded-geometry-and-contact-assessments)
preserve these distinctions while each caller chooses how to score a pose.

## Does a comparison need its own type?

For these comparisons, keep the existing observations. Let each operation
pass the relevant ones to a function that checks a proposed change. Give
the caller a separate ordering key when it needs to choose among candidates.
The following fixed-pose controls show what a common score would miss.

**Did the attachment length change?** In the H-free
[Ser fixture](../../tests/support/glycosidic_links.py) (`deposited_glycan(SER)`),
focus on Ser207. Translate both sugars together along OG-C1 by 3 and 4
angstrom from the original pose. For a third control, remove the OG-C1
edge from the topology of the first translation. All three have identical
[refinement metrics and steric assessments](../../src/protrepair/transformer/refinement/acceptance.py).
The junctions in `RefinementObservations.contacts` give OG-C1 lengths
of 4.453 and 5.453 angstrom in the first two poses. The third has no
such bond to compare.

**How much did a known outlier worsen?** In the
[1UBQ fragment](../../tests/workflow/test_partial_backbone_placement.py)
(residues 3 through 13, no masks), focus on Lys6. Move NZ away from CE
along the bond by 0.20 and 0.60 angstrom from the original pose. The
`FocusedContacts` agree and the poses tie in the refinement ordering.
Both have one severe bond length outlier. The metrics retain the two
readings (1.698 and 2.098 angstrom), so `severe_bond_regressions` finds
the worsening in one direction only. Across the same 16 stock terms,
`BondedGeometryObservation` gives CE-NZ excesses of 1.617 and 6.617 times
the allowed deviation.

For a coordinate-only trial, match severe findings by residue, component,
unordered atom names, target and tolerance. A missing match says only that
the parent had no corresponding severe finding. The [two-bond control](../../tests/unit/test_refinement_api.py)
shows how a severe finding on one bond can replace another while the count
stays at one. The local veto still uses the count. A rejection can now
identify an unmatched or worsened bond even when another check vetoed the move.

**Can we change the grading rule later?** The original Lys6 and a 0.05
angstrom extension give identical stock observations. Both CE-NZ lengths
(1.498 and 1.548 angstrom) fall within 0.08 angstrom of 1.489. Rerunning
the [diagnostic](../../src/protrepair/diagnostics/geometry.py) with the bond
length multiplier reduced from four to two standard deviations flags CE-NZ
only in the second pose. A record of outliers cannot recover those lengths.

**Which baseline matters?** In the
[stationary-water test](../../tests/unit/test_retained_water.py), each step
passes against its parent, but the second fails against the run input.
Keep that input in the [operation's comparison](structure-validation.md#a-repair-is-a-transition).
If a caller must regrade after the structures are gone, retain the required
measurements, term identities, scope and coverage at that boundary. Introduce
a shared record only when callers need the same evidence under the same
conditions for reuse.

## Which refinement moves can compete?

Local repair applies the [same policy](structure-validation.md#who-decides)
to full steps, shorter steps and discrete turns. A difference in the
evidence can matter, such as a [bound H frame](atom-completion-transitions.md#what-must-survive-preparation)
or a measured energy change. Changing only the reporting events must
leave the verdict unchanged.

The [local policy](../../src/protrepair/transformer/refinement/acceptance.py)
compares observations before selection. For example, a new CD-OE2
length outlier on a rebuilt side chain faces the same test as on an
intact one. Waiting for a repair event to trigger a check after selection
would lose alternatives already set aside.

Use the [snapshot](workflow-observations.md#which-change-did-the-caller-receive)
that answers each question:

| Question | Baseline |
| --- | --- |
| Did preparation preserve the supplied atoms and satisfy its own checks? | Input to preparation |
| Can this trial replace the prepared structure? | Checked preparation. Stationary water also needs the run input. |
| Is a shorter step downhill in the same force field? | Actual starting coordinates of that solve, which may include a discrete turn or preconditioning |

For each candidate:

1. Check the motion limits on the actual edits, including any discrete
   turn and permitted dependent H update. A pose awaiting an H update
   can be a starting point, but cannot displace a checked alternative.
   Evaluate each updated pose against the preparation. Do not inherit
   a rank or energy measurement from the previous coordinates.
2. Reevaluate each bound frame. Give admission policy the observations
   and gaps for the actual result. Only preference policy ranks admitted
   moves against each other and the checked preparation.
3. Give search policy the outcome, alternatives and remaining budget.
   It can request a [shorter step](../../src/protrepair/transformer/refinement/local_pipeline/candidates.py)
   from a rejected endpoint, try another start or stop. Check each new
   trial separately. Only the endpoint carries the solver's convergence
   status.

Retain the checked preparation if no move qualifies. Report native
executions and statuses separately from the chosen move. An attempt
that failed alongside an executable alternative gets its own
`REFINEMENT_ATTEMPT_FAILED` diagnostic. Its severity is informational:
the attempt failed, but that does not invalidate a different result.

**Default trade.** Reject any new or deeper all-atom clash, including
H-H pairs. With that constraint met, removing a clashing pair or
reducing its overlap counts as progress. Parser or near-covalent
improvement alone does not. A clash improvement permits a new or
worsened restraint-backed length outlier below the severe threshold
(0.20 A absolute deviation). Joint preparation uses the strict comparator:
adding atoms changes the inventory, so it cannot use contact relief to
justify a new or worsened bond outlier.
The final geometry report retains the finding if it persists.

Neither rule permits a new or worsened angle outlier, a worse
ungraded bond finding, a new alpha or side-chain stereo violation,
a broken bound H frame, or a stationary water regression. Compare
like terms under the same references across the product. Losing
required evidence cannot clear a finding. An unchanged unrelated
gap is not a new defect.

**Reading a refusal.** Compare each trial with its step parent.
[ProductTransitionFacts](../../src/protrepair/transformer/refinement/product_comparison.py)
lets a caller revisit the reported pairs, outliers and coverage losses
independently. Admission still stops at the first veto. That reason
does not describe every defect or compare the trial with the run input.

Resolving histidine chemistry can make a ring-angle restraint applicable
without changing the angle. Check whether the same angle already fell
outside the fallback limits. Compare deviations only under matching
limits and grading bases. Keep the measured value separate from the
reference: an angle can become undefined in the same step that removes
its ESD. Verified bonded motion checks reference coverage separately,
so its comparison omits those records rather than reporting that it
found no references.

A newly reported clash may involve an added atom, a previously excluded
placeholder or a pair whose separation stayed constant. Report known
exclusions and measure separation only on usable endpoints. A sparse
report alone cannot explain why the pair was absent. The default rule
still charges the new overlap against the trial.

Joint preparation checks the assembled product for non-water
no-CONECT readability. Local moves use the [parser comparison](../concepts.md):
they must not introduce a failure, but can make progress when a
remote failure persists. Only endpoints that pass the native geometry
guards supply displacements for the shorter-step search.
