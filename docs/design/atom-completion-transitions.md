# When should completion move an existing atom?

**Proposal for polymer completion.** Keep the input coordinates as
evidence for judging a repair. Allow a result to improve on them.
The comparisons below go beyond the [current workflow](../concepts.md#planning-and-transformation).

Suppose a cysteine lacks CB and its SG forms a disulfide. Fitting CB alone
preserves the S-S distance but can leave a poor CB-SG bond or CB-SG-SG
angle. Rebuilding SG in isolation can fix the internal join by stretching
the disulfide. A third candidate can adjust the fragment and its dependent
hydrogens while constraining the junction. **CB is new and SG continues**
in all three candidates. Each restores CB-SG while retaining the
existing sulfur pair and its applicable chemistry.

Apply the [policy boundaries](structure-validation.md#who-decides)
to three decisions:

1. **Propose.** Which positions could change together to address the defect?
2. **Admit.** Is the assembled result a supported edit of this structure?
3. **Prefer.** Of the admissible results, which best serves the request,
   including the option of leaving the site unresolved?

## The input to a change

In the [validation model](structure-validation.md#a-repair-is-a-transition),
**S** is the parent before the operation hides any atoms. Keep the
run input as a separate baseline for facts protected for the whole run.
The [ingress observation](../ingress-policy.md#original-chemistry-observations)
can supply evidence about an earlier state. It can also be absent.
A trial view can omit H, a disconnected fragment, other chains or
retained compounds. A reference can suggest positions. Neither supplies
the inventory or topology to publish.

    S + request -> authorized scope and chemical constraints
    search policy + scope + trial views + outcomes and budget -> next trial or stop
    solver + trial -> alternative positions or failure
    S + one alternative + explicit chemical edits -> candidate T
    check(S, T, run input, query and assessment rules) -> evidence
    admission policy + scope + constraints + evidence -> admit, refuse or withhold
    preference policy + admissible alternatives and evidence -> ranking

Only a selected, admissible T can replace S. A rejected trial can
still guide the next attempt. For example, a failed H placement can
point to a turn worth reopening. Publishing the H-free intermediate
would let the planner interpret an omission as a chemical fact.

### Atom correspondence

For each proposal, match continuing sites one to one from S to T.
An `AtomRef` addresses a site in one structure. Neither a row number nor
the same `AtomRef` in two structures proves continuity. The operation
knows which residue occurrence, selected variant, component and atom role
it kept. Check element and isotope, and for H, the applicable attachment.
A recorded rename can preserve a site. A name collision cannot establish
a match. If several assignments would carry different evidence, withhold
the dependent edit rather than silently treating the atoms as new.

Represent only the affected sites. The unchanged remainder maps to itself.
The following is an internal vocabulary, not a public history format:

    Output site = Continue(input site, pose) | Add(identity, position, field sources)
    Pose        = Keep | Transport(rigid transform) | Place(position)
    Removal     = input site + authority for removal

Every affected input continues once or has an authorized removal. Each
output address occurs once, including those kept implicitly. Check these
conditions before building a lookup by name. A placement can land at
the input coordinates and still require all placement checks. A missing
value in the fitter's output cannot request deletion.

For accepted steps S to T to U, a site continues from S to U exactly when
both matches exist through the same site in T. A trial mask contributes
no step. A genuine removal breaks the chain. Restoring an isotope from
applicable input evidence is then an addition to the current structure.
Likewise, [substituting a component and changing it back](../faspr-runtime-policy.md)
cannot revive the old side chain. A substitution can supersede chemistry
even on a backbone atom whose position never changed.

### What each match carries

| Fact | Authority and rule |
| --- | --- |
| Position | The transformer identifies the positions it may write and why. Check the actual writes, including those made by a fallback. |
| Occupancy, B factor, altloc | Keep each continuing atom's own values, including zero and absence. For an addition, identify the source of each field: an applicable observation for that atom, a rule using named supporting sites, or an explicit modeling convention. |
| Charge and site chemistry | Carry the **current** charge, distinguishing unspecified, explicit zero and nonzero. Only a chemical edit can change it. Apply that edit together with its bond orders, H inventory and site choice. |
| Connections | Map surviving endpoints and preserve the relationship, order and evidence. Account separately for added, changed or removed edges under the [topology rules](../topology-bond-policy.md#source-bond-preservation). Endpoint continuity alone does not validate an edge. |

For example, hiding lysine CE and NZ to fill CD cannot erase an effective
neutral NZ charge. The original file might have left the charge blank.
Replaying that file over a selected microstate would lose the same fact
as rebuilding from the pruned residue.

For new atoms, the rule must give the same answer after a row permutation
that preserves the selected input. A parent identifies a hydrogen's
attachment; it does not supply a measurement of the hydrogen. A missing
bridge can have several neighbors with different values. Resolve each
field before any check that reads it. Withhold an addition if its field
rule cannot supply a result. That differs from a decision to leave the
B factor unspecified or the altloc blank. Never default to the first
row, donor metadata or a zero-occupancy omission receipt.

## Propose a repair

The transformer derives the following from the request, the defect and
the full current structure before pruning. The solver cannot expand its
own scope by returning extra coordinates.

| Set | Example when CB is missing |
| --- | --- |
| Target | Supply CB and its required connections. |
| Possible writes for this proposal | CB alone, or CB plus a disconnected SG and any affected H positions that the operation can adjust. |
| Context for the checks | Both sides of the junction, the rest of the coordinate frame, and contacts with other chains, retained compounds and waters. |

Try a missing-only fit first. Try a coordinated adjustment if fixed
anchors prevent closure or the assembled fit leaves a strained join,
an invalid H pose or a pocket conflict. Expand only to sites implicated
in that failure. Stop when the target is met and the affected checks
show no remaining defect. A missing reference alone calls for evidence,
not a wider search.

Use the [fragment policy](../faspr-runtime-policy.md) to restrict the
alternatives. For example, `PRESERVE` excludes a moved fragment. Under
rebuilding, an external bond adds a constraint to the fit even for a
one-atom fragment. Its partner can stay fixed while the fragment moves.
If both ends need to move, the planner needs a joint proposal covering
both. Merely reading the other end does not make it editable.

Ordinary completion still treats the connected input scaffold as fixed.
A broader adjustment belongs to an applicable repair or refinement action
with its own movable atoms. A joint fit can use temporary intermediate
poses, but only its checked result can compete. This does not implicitly
enable force-field refinement.

### Fit across a residue boundary

Consider a gap at A on the path A-B-C-D. B-C joins two residues. If the
trial adds A and its bond to B, the angle A-B-C becomes measurable. Moving
B can also change the old B-C length and the angle B-C-D, even if C and D
are fixed. Check all three. For a branched center, include **every** incident
arm, not just the one that supplied the seed.

Keep three questions separate:

| Question | Evidence | Owner |
| --- | --- | --- |
| What is connected? | The intended product and its realized edges, including relationship, order and unresolved attachments | Topology and the applicable product chemistry |
| What geometry does that product support? | A reference for a particular term, with its source and atom roles, or the reason no reference applies | [Snapshot-bound restraint selection](../../src/protrepair/chemistry/restraint/structure.py) |
| What geometry resulted? | Distances and angles, including blocked readings, in the assembled structure | [Geometry assessment](structure-validation.md#enumerate-terms-before-applying-a-contact-mask) |

**Bind the chemistry before optimizing coordinates.** Build the proposed
inventory and edges from the requested repair on S. Keep expected roles that
still lack atoms. A local template can propose A-B but cannot establish B-C.
For example, supplying CB can let the [glycosidic product check](../../src/protrepair/chemistry/retained_non_polymer/glycosidic_links.py)
identify an alcohol acceptor. That finding alone supplies neither a missing
bond order nor an angle target. Recheck the product after assembly. A
coordinate that fits a link template cannot select that very template.

Match a link definition in both orientations using the roles at **both**
ends, including the chemical groups, orders and changes to the isolated
components that the definition requires. An unknown order cannot satisfy a
requirement for a known order. A role that does not depend on that order
can still be known. Check the required changes against the product. For
example, a leaving group still present can invalidate the match; the fitter
cannot delete it to make the definition apply. Resolve replaced local terms
before combining restraints. Do not count both the free and substituted
targets for the same angle.

Use the [existing term keys](structure-validation.md#enumerate-terms-before-applying-a-contact-mask).
An angle keeps its center and unordered outer pair. Map role keys to sites
through the same correspondence used to assemble the proposal. Retain the
reference orientation for signed or periodic terms. Symmetric matches for
the same chemistry and target count once. Distinct applicable targets with
no established precedence leave the term unresolved. Never pick the closest
target or the first dictionary row.

The fit and the checks can share a description of each term:

    term -> reading (value or gap) x reference (matched target or reason)
    matched target -> source and version, product roles, target, units, optional scale

A missing coordinate can block a term even when its target is known.
Conversely, an angle can be measured without a matching dictionary entry.
Distinguish no entry, incomplete role evidence and conflicting matches.
A chemical contradiction remains a separate finding even if it also blocks
a reference.

After assembly or rollback, check which facts still hold. If only coordinates
changed, repeat the measurements and any chemical decisions that used those
coordinates. If the product, role mapping, H attachment or supporting evidence
changed, discard the affected targets and grades. Match again and check the
resulting structure. A fit under the earlier assumptions can supply trial
coordinates, but it earns no credit under the new ones.

**Generate alternatives.** Start with a component-only fit of the missing
atoms. Where a link reference applies, also try a fit with crossing terms.
Use the same fixed sites and trial budget for that comparison. For one
test objective, divide each residual by a finite positive dictionary scale
in the same units, square it, then sum over distinct variable terms.
Use the shortest periodic difference for torsions. Omit constant terms
from the solve, but measure them afterward. If the scale is missing,
leave the term out of this objective and retain its reading and target
for any separately supported check.

For example, the [CCP4 link format](https://www.ccp4.ac.uk/html/mon_lib.html)
can describe both angles and a torsion across one bond. The
[Monomer Library](https://github.com/MonomerLibrary/monomers/blob/0af022bf6f7c401d59c7bf106e6709fc5f57c3d4/list/mon_lib_list.cif)
defines these terms for a cystine bridge. With one CB missing, fitting
only CB leaves the far angle constant. A second proposal can rotate the
near SG about the far CB-SG axis, keeping the S-S distance and far angle
fixed. This construction requires a defined axis and compatible constraints
at every attachment. It does not generalize to moving a multiply attached
group by honoring just one bond.

### Follow the hydrogen's actual dependencies

Changing a parent, a defining neighbor or a contact can make an existing
H pose unsuitable. Even with a fixed parent, filling a missing neighbor
changes the angles that can be checked. If the operation can move that H,
try a new pose in the same repair, even for a heavy-only goal. Keep the
old pose as a comparator when possible. A change elsewhere in the same
residue alone is no reason to move the H.

For example, an amide H on an unchanged backbone can stay in place while
a side-chain H follows its parent. Carry the atom identity, isotope,
parent and fields through the move. Check the new pose against the
resulting frame and pocket. If an atom is explicitly fixed or its parent
is ambiguous, try an alternative that leaves that dependency intact.
Do not move a neighbor's H merely because it is nearby.

The [branch fitter](../../src/protrepair/transformer/completion/heavy/hydrogen_fit.py)
handles one case with fixed H. If the initial placement conflicts with
H on a saturated carbon, the fitter can turn a wholly new branch about
the bond to the carbon's one fixed heavy neighbor. It requires a usable
H frame and checks the full input for conflicting bonds at the pivot
and its H. A zero-occupancy H cannot supply a direction.

The fitter and the placement check use the same [bound H angles](../../src/protrepair/transformer/completion/shared/peptide_attachment.py).
The fitter tries turns that give an ideal angle, then samples the intervals
between angle limits. The placement check tests the assembled coordinates
against all affected H, bond and stereochemistry constraints and screens
the new atoms for clashes against the input, including other chains and
ligands. The search can miss a narrow opening in the pocket. If no trial
passes, the repair can remain unresolved.

When a microstate H is absent from the current structure, distinguish
its identity from its position. In ordinary H completion, reuse a recorded
position only if the parent and its heavy neighbors still match the input
frame. Otherwise generate coordinates on the current structure and retain
the recorded isotope and scalar fields. Explicit site requests have their
own [input and anchor checks](../../src/protrepair/chemistry/microstate/context.py).

## Admit the assembled candidate

### Separate motion from chemical edits

Consider an [untyped sulfur pair](../topology-bond-policy.md#disulfide-candidate-resolution).
Adding CB and its bond to SG can supply missing evidence. With the other
requirements satisfied, the topology resolver may now qualify the pair.
Repeat with an incompatible SG charge or a thiol H, D or T. The same
addition must leave that conflict visible. A trial that omits the isotope
cannot justify a disulfide which would then justify deleting the isotope.
An **already typed** disulfide has its own authorized contradiction repair.

Moving H is a coordinate edit. Removing it, changing its parent or choosing
a different protonation state needs a chemical decision supported by the
applicable evidence. A supported chemical change can supersede old facts.
Apply it as a unit and re-evaluate the affected placements. Keep active
atoms and charges in the structure: a private record of a dropped H would
not protect the next reader of an exported file.

### Check the boundary of the actual change

Specify the required checks and evidence before comparing trials. Reject
unexplained losses, writes outside the proposal and edits that depend on
an unresolved identity. Reconstruct the candidate on S, then inspect the
affected terms in the full structure. Reject a failed required check;
withhold judgment when its evidence is missing. Neither result admits
that candidate. Keep advisory findings available for comparison.

- Compare bonds, angles and stereocenters involving placed, moved or
  removed atoms, including terms across residue boundaries. A retained
  edge says nothing about its resulting length.
- Check the old and new contact neighborhoods, including H/D/T.
  Reconsider a pair if its donor geometry, availability or topology
  changed even when neither endpoint moved. Missing H limits coverage.
  Check [whether the required H fit](#can-the-required-hydrogens-fit)
  and repeat the contact checks after H preparation.
- Keep [ungraded measurements and gaps](structure-validation.md)
  distinct. A known bond can lack a length reference. If an alternative
  would change a required but ungradable junction term, it needs another
  supported check or a way to preserve that term. A fixed or jointly
  transported pair can establish unchanged length without claiming the
  length is good. Check the angles separately.

For coordination or an unresolved declaration, ask which attachments the
edit might disturb. A candidate that preserves every implicated boundary
can proceed without resolving the declaration. Withhold a candidate that
requires choosing an unsupported partner or treating the link as absent.
Uncertainty grants neither a covalent restraint nor a clash exemption.

### Can the required hydrogens fit?

A heavy-atom fit is provisional. A new cysteine CB can have the right
distances to CA and SG and still leave too little room for its two H.
Fix the proposed heavy coordinates, the surrounding structure and the
selected chemistry. Ask whether **all required H at the affected sites
can coexist**. Include neighboring sites whose placement or contacts
depend on the edit. Respect fixed H/D/T and their attachments.

| Conclusion | Evidence for this fit |
| --- | --- |
| Feasible | One joint placement satisfies the required inventory, bonds, geometry and contact checks. Separate successes in different poses do not suffice. |
| Infeasible | A contradiction rules out every permitted joint placement. State the constraints that make it impossible. |
| Undetermined | Neither conclusion follows. Identify the missing chemistry, incomplete checks or search limit. |

Distinguish a site known to require no H from one whose requirements
are unknown. A contradiction at one site can rule out the joint fit
even if another site lacks evidence. Report both findings. For heavy-only
output, trial H can stay private. They confer no H coverage on the
delivered structure.

The [three-H search](../../src/protrepair/transformer/completion/hydrogen/group_orientation.py)
implements one part of this check. It visits clashing groups in parent
atom order and keeps the first clear turn about the single heavy bond.
Each turn must preserve probable hydrogen bonds to other residues
outside water, by H identity and acceptor. A search that finds no turn
leaves the original pose subject to the usual diagnostics and water
guard. It does not prove infeasibility.

The [optional energy comparison](../how-to.md#choose-among-hydrogen-orientations)
starts from that contact fit. Each comparison uses a single capped local
model with a 6 angstrom context. Compare the proposed turn with its first
clear turn again in the assembled structure. If either the model or the
improvement disappears, restore that group's contact fit and recheck the
remaining changes. Never add energies from overlapping models.

If a pose fails, try other allowed H orientations. A clash can also
prompt the planner to reconsider a side-chain pose within the existing
motion limits and budget. Trying an alternative needs no proof that
the first fit is impossible. Recheck the affected sites together after
any change to the fit, chemistry or surroundings. Keep a pre-existing
defect visible even if the repair did not worsen it.

### What if a crossing angle has no grade?

Decide which checks are required for the proposed edit, independently of
what a solver happens to return. Compare the union of expected terms and
realized paths on S and T, with a separate record of what became measurable.

| Situation | Proposed completion rule |
| --- | --- |
| A continuing term has the same geometry and chemistry. | Record preservation. Carry any existing defect forward. |
| A continuing term changes. | Enforce any preservation requirement. If change is allowed, apply the required check or withhold the edit when the check is unavailable. |
| Adding A makes A-B-C measurable for the first time. | Compare with an applicable reference. Without one, report the measurement as ungraded. A missing-only addition may still qualify on independent checks if this grade is advisory. |
| A term disappears, loses a required operand, or changes meaning. | Account for the chemical edit or the gap. Do not count disappearance as improvement or compare across incompatible products. |

**First comparison to run:** preserve existing ungraded junction geometry.
Treat a newly measurable angle without a reference as advisory for a
missing-only fit. Require independent evidence for the product, the new
local bonds, stereo and pocket contacts. For example, fixing the observed
O and its partner S preserves O-S. It cannot preserve a CB-O-S angle
that did not exist before completion. An ungraded new angle supplies no
reason to move O. A profile that requires a grade must withhold both
fits when it is unavailable.

Inspect the same paths before interpreting a short contact. In particular,
a CB-S pair across CB-O-S can acquire a two-bond explanation. Keep the raw
hit and the angle reading. A measured path does not establish a good angle;
an ungraded angle does not erase the path.

The internal [completion query](structure-validation.md#field-domains)
measures realized paths on one candidate, including disulfides even when
there are no ligands. Its caller supplies any product references already
matched to that structure. The query does not select a dictionary entry
from coordinates, propose a fit or decide which candidate to keep.

For example, the [4GCR input](../../tests/fixtures/corpus/pdb4gcr.ent)
reports a sulfur separation of 2.09 angstroms for the disulfide between
A:18 and A:22. The higher-occupancy conformers give 5.401 angstroms;
the lower-occupancy ones give 2.087. The declaration identifies the
same pair in both cases. Its reported distance cannot substitute for a
measurement of the selected coordinates.

### Which changes stand together?

Start with the [existing fragment rollback rule](../concepts.md#planning-and-transformation).
Treat a rebuild and its dependent additions as one proposal. Without
pruning, an independently valid partial addition may stand. Keep the
edits that realize one chemical state together. A dependency between
separate proposals can run in just one direction.

Consider three H preparations. X and Y place two hydroxyl H too close
together. Z places an amide H near the oxygen at X. Suppose preparing X
also establishes that the oxygen can accept a hydrogen bond from Z.
Without that evidence the same short contact fails. If these are the
only interactions, the passing sets are `{}`, `{X}`, `{Y}` and `{X, Z}`:

    compatible = not (X and Y) and (Z implies X)

Dropping X from `{X, Z}` loses the support for Z. Adding Y introduces
the clash. Neither `{X, Z}` nor `{Y}` can grow without a failure.
Choosing the one with more sites would be a preference.

Now replace the amide donor with a rotatable hydroxyl. Withdrawing X
can change which orientation wins, so Z might succeed without X.
Use a conflict or a requirement to suggest a scope to try. To rule out
other scopes on that basis, first establish that the same edits and the
facts deciding the check persist there.

### What survives a change of scope?

**Keep the request fixed and vary which repairs to attempt.** Call that
set U. Identify a target by its operation and subject: withdrawing a
heavy rebuild need not withdraw H preparation on the original scaffold.
The reference result for U is a fresh trial from S with those targets,
the same run input, bindings, library, policy and available budget.
Withdrawing a proposal restores the input facts it alone replaced.
The residue remains part of the surroundings.

    S + U -> staged edits -> assembled T -> check(S, T, run input)

Restricting the edits of a larger trial to U need not give this result.
Apply the [reuse rule](workflow-observations.md#the-reuse-rule) to each
calculation separately. If two trials look identical to a shortcut,
the full calculation must give the same answer in both. Repeat from the
earliest affected step, then check the assembled result.

| What changed? | What to repeat |
| --- | --- |
| A parent, defining frame, applicable chemistry or permission to write changes. | Recompute eligibility. Generate positions only for permitted edits, keeping coupled edits together. |
| The candidate positions are unchanged but their scoring environment changes. | Rank the candidates again before checking the resulting pose. Include alternatives that lost the first comparison. |
| Only a check reads the changed fact, as with acceptor evidence for an otherwise fixed amide H. | Keep the placement. Recheck the contact even if neither endpoint moved. |

A fact can affect both placement and validation. In
[polymer H preparation](../../src/protrepair/transformer/completion/hydrogen/core.py),
carbonyl patches precede other site patches. Fixed-template H placement
uses the chemistry actually applied by those passes. After backbone
repair, an amide H already placed on another chain can affect a rotor.
A cap H added later in the call cannot. Rebuild each input at the point
where its consumer reads it.

Start by rerunning the affected stage in full. To test finer reuse,
try the [rotatable H scan](../../src/protrepair/transformer/completion/hydrogen/scoring.py).
Rebuild the [scoring environment](../../src/protrepair/transformer/completion/hydrogen/rotatable.py)
from the new intermediate structure. Compare the full search inputs,
including the fallback position, and the ordered environment with its
local bond distances in hops, acceptor flags, interaction parameters
and eligible stationary H. Under the same scoring rules, an exact match
permits reuse of the chosen coordinate alone. Bind atom identity and
fields afresh. [Later cleanup](../../src/protrepair/transformer/completion/hydrogen/cleanup.py)
can scan the same positions with a different criterion.

Check for changes in target eligibility and in both the old and new
neighborhoods. A previously empty search can now find an atom restored
by rollback. A previous refusal can lose its cause. Even when a repeated
calculation returns the same position, use its current dependencies for
the next change. When the inputs cannot be bounded, repeat the stage.

### Which poses can a local preparation reopen?

A local refinement may require a complete side chain outside the atoms
it can move. Adding CG changes the frame for H on CB, even though CB
stays put. The planner selects the repairs to attempt together (U) and
which trial poses to reconsider. Neither choice expands the set of
atoms the force field may move.

For this comparison, keep all positive-occupancy input positions fixed.
Fit the missing atoms. Reposition a supplied zero-occupancy H, D or T
only if its attachment is unambiguous and its frame depends on a branch
actually restored in this trial. Preserve its identity, parent and
scalar fields. Ignore its placeholder coordinates. Check these limits
again on the actual edits. A previously published atom does not become
editable just because an earlier operation generated it.

Determine H requirements on the proposed product. Restoring a heavy
atom can establish a role that was unknown on S. If no permitted pose
can supply missing evidence, report the gap and continue independent
work. Never choose a protonation state to clear a clash.

Fix S, U, the intended chemistry and the rules above. For a heavy-atom
placement b with known requirements, H(b) describes the joint H placements
in that frame before testing the pocket. A site known to need no H
contributes one empty choice. An unknown requirement cannot do that.

Call a trial choice we hold constant a *pin*. For example, keep the
template turn of an unrelated branch. A target with no surviving pose
needs no initial pin. Bind choices to their defining atoms on S or to
their roles in the proposed product, not to offsets from a failed trial.

    R(P) = { (b, h) : h belongs to H(b) and the choices agree with pins P }
    Q is a subset of P  =>  R(P) is a subset of R(Q)

Removing pins preserves the old alternatives, not necessarily the
winner or what a bounded search visits. Permissions lie outside P.
The fitter can solve for b and h together. Each result
still needs [assembly and checks](#check-the-boundary-of-the-actual-change)
from S. Combining two successful local fits can introduce an H-H clash.

1. Try the template fit. Keep unrelated choices pinned. Collect the
   affected choices across **all** rejected alternatives in this batch,
   including ones pruned before assembly. If one turn hits a fixed atom
   and another hits a generated branch, keeping only the first failure
   hides a possible joint fit. A bare failure from the current
   [branch fitter](../../src/protrepair/transformer/completion/heavy/placement.py)
   loses that distinction.
2. Reopen choices that can change a failed placement or check. Include
   defining neighbors and possible sources of missing support, such as
   X in the [acceptor example](#which-changes-stand-together). A fixed
   oxygen need not move for its contact to change. Keep the union of
   implicated choices open for this attempt. It guides the next trial;
   it cannot establish independence or certify a result.
3. Fit the released choices together. Check the assembled result and
   repeat for newly implicated choices. Charge rejected trials and
   retries to the same budget. Stop on success or when no further trial
   is available within budget. If a generator cannot explain why it
   produced nothing, report that gap. Distinguish it from a chemical
   blocker and from running out of trials. None alone proves geometric
   infeasibility.

The [local preparation](../../src/protrepair/transformer/refinement/branch_preparation.py)
implements a bounded version of this search. It first assembles the
template placement. For a new tree attached at a tetrahedral carbon,
it can turn the new atoms about single bonds and place one supplied
zero-occupancy isotope opposite the other three arms. It samples the
trees separately, then fits failed or mutually clashing choices together.
If the independent poses look clear but assembly fails, the search can
reopen all trees. It does not trace every dependency of a rejected pose.

The [solver](../../src/protrepair/transformer/refinement/branch_search.py)
tries fixed angles before allowing a bend at supported single-child
pivots. The search range spans two estimated standard deviations on
either side of the target and includes the starting angle. This is a
trial allocation. It does not change the geometry validator. A predicted
H position can guide the search, but each alternative starts from the
same parent and runs H preparation again. Context H added during a trial
need not reproduce the provisional inventory.

### How should the search spend its trials?

The first few thousand rows of a torsion grid can all try the same
root turn. With four torsions and 24 choices per distal bond, there
are 13,824 combinations for **one** root. If CG hits a fixed atom,
turning bonds beyond CG cannot clear that contact.

The grid tries one distal combination per root turn before trying
a second. It uses the roots retained by the angle screen, including
its nearest misses when none passes. Later trials sample across the
distal combinations. When a joint fit needs more starts, it resumes
each branch's sequence. The fixed-angle search runs first.
Exhausting its budget can justify trying bends without establishing
that a bend was necessary.

Count grid evaluations and full assemblies separately. Within one
deterministic preparation, skip an exact repeat of an assembly already
checked, including the rejected template. Compare the actual proposed
edits with the parent, chemistry, dependencies and assembly rules held
fixed. Nearby coordinates can fall on opposite sides of a cutoff.
Keep distinct search starts if their next moves differ. Bound batch
size separately, including the base pose and the perturbations used
to estimate a Jacobian.

### What must survive preparation?

Check the actual H frames and the non-water no-CONECT parse on the
assembled product. Compare clashes (including H-H), heavy geometry
outliers and stereochemical violations individually against S. A
placeholder clash gives no credit. A failure elsewhere in the product
can block the combination without implicating every restored branch.
Keep the failing term and its participants when deciding what to retry.

Pass the checked structure and its specific H-frame checks to
[refinement](validation-consumers.md#which-refinement-moves-can-compete).
Keep the identities of the restored arms, H/D/T atoms, parents and
defining neighbors. Mark which positions were modeled. Bind these
checks to the accepted preparation, not the provisional fit. A report
that H moved cannot reconstruct this information.

For example, restoring CG can require placing HB3 on CB. Moving CG
alone can break that frame. Starting a new search for frames from CB
instead of CG can also pull in an unrelated, unavailable HA on CA.
Rechecking the unchanged preparation must neither miss the HB3 check
nor acquire an HA requirement. If another edit affects HA, it needs
its own check. Atom names alone do not establish a handedness rule for
the two methylene hydrogens.

Keep these checks local to one preparation and its refinement trials.
An empty set of affected frames is valid. Losing a required atom or
its attachment fails the check, even if a replacement has the same
name. Each new preparation binds its own checks. Carrying a check
never grants permission to move an atom.

If the missing support requires another repair or a different product,
return that decision to the planner. On withdrawal, derive permissions
again from S for the remaining targets. Withdrawing CG also withdraws
the reason to reposition its dependent H on CB. Reassess independent
repairs on replay. Recheck [refinement prerequisites](../../src/protrepair/transformer/refinement/repair_stage.py)
for the original request on the resulting structure before running the
force field.

### Retry and publication

Use the following conservative retry policy as a comparator:

1. Assemble the trial for U on S. Keep alternative poses for the same
   target in separate candidates. Reject conflicting writes unless the
   owning operation resolves them together.
2. Check the whole candidate on every trial, including
   [stationary waters](../../src/protrepair/diagnostics/water_contacts.py)
   against the operation parent and normalized run input. Trace failed
   requirements to the edits that affect them. A contact with an
   unchanged atom does not implicate an unrelated addition in its residue.
3. On failure, first withdraw units that fail independently. A sufficient
   test is that no other proposed edit can affect either the placement
   or the failed check. Failing alone is insufficient: Z fails alone but
   succeeds with X. If only joint failures remain, withdraw their
   participants together. Restart from S with strictly fewer targets.
   If a failure cannot be isolated safely, withhold the operation.
   The planner can try a different scope separately within budget.
4. Publish only the selected result, with its atoms, bonds, choices and
   repair events together. Record moved input atoms and why they moved.
   Keep the affected sites, refusal reasons and attempt costs separate
   from successful edits. Assess coverage against the original request.

For example, A breaks its own join against fixed anchors and clashes
with B. If A's join fails independently, withdraw A first. Restoring
the original atoms may save B but introduce a clash with C.

The [water guard](../../src/protrepair/transformer/result.py) can return
the parent and one issue, discarding the trial. That answer cannot tell
which other edits would have succeeded. Inspect the private trial before
rollback or rerun from S. Never pass a rejected trial to refinement.

## Prefer a result

Include the unchanged parent as a baseline, even if it misses the goal.
Compare poses for the same intended chemistry on the union of affected
terms. Use the same references and coverage requirements. An absent CB
in the parent makes CB-SG a new term, not a zero-error bond to beat.
Ask [both questions](structure-validation.md#what-counts-as-an-improvement):
what is still wrong with the result, and what changed relative to S and
the run input? Include outstanding requests, chemical contradictions,
bonded geometry, stereo, nonbonded contacts and parser results. A
[readable file can still lose an attachment](validation-consumers.md#a-better-score-can-hide-damage).

| Alternatives | Consequence |
| --- | --- |
| Both fill the gap. The adjusted fit corrects a bad angle and passes the same remaining checks with no regression. | Prefer the adjusted fit even though an observed atom moved. |
| Fewer clashes come from tearing a bond or silently dropping H. | The candidate fails admission. A better aggregate score cannot rescue it. |
| The apparent gain comes from losing a measurement. | Keep the coverage gap. The comparison has not established an improvement. |
| The fits are indistinguishable on the relevant evidence. | Prefer leaving existing positions alone. |
| One improves a join but worsens a genuine nonbonded contact within the admitted range. | Pass both findings to the workflow's preference policy. The fitter cannot settle that trade by its own objective. |

The [local selector](../../src/protrepair/transformer/completion/heavy/placement.py)
currently vetoes extra squared motion at equal missing counts. In the
experiment, compare the actual findings instead. Favor a correction
when it resolves a defect or meets an additional requirement without
losing a met requirement, worsening another finding or losing evidence.
Compare findings by affected term. A lower count can hide a new defect
elsewhere. Equal counts can hide a missing measurement.

For example, moving SG can clear a local CB-CA-C outlier while moving
CB-SG-SG farther from its reference. Show both deviations even when the
latter stays within a reporting window. Treat that as a trade-off, not
an automatic win or a veto. A dictionary scale is not an admission
tolerance. Improvement in a term used for fitting is not independent
validation.

When outcomes trade off, let the planner offer distinct admissible
results within its search budget. Compare whole branches under the
[configured policy](../../src/protrepair/workflow/contracts/planning.py).
For this comparison, the policy breaks a tie in favor of the admissible
fixed fit when available. Report the trade-off. Record a budget
limit separately from a failed fit. Neither outcome proves that a
better repair is impossible.

## Where to enforce this

Bind correspondence at the operation that knows S. Keep the
[ordered patch](../../src/protrepair/transformer/completion/shared/patch.py)
as a coordinate proposal. One private completion routine can check the
output edits and explicit removals against S and build the residue facets.
Map bonds across the assembled structure.
Neither patch order nor a [slot delta](../../src/protrepair/transformer/artifacts/patch.py)
can tell the materializer why an atom is missing.

- [Heavy completion](../../src/protrepair/transformer/completion/heavy/core.py)
  owns the unpruned input and the final merge. Have local, reference,
  rigid and fallback placements use the same merge. Do not return early
  on a zero local penalty before checking the junction and pocket.
  Prune alternatives only as directed by search policy or when the
  shortcut preserves its result. Temporary H stripping stays private. The
  [direct heavy-only helper](../../src/protrepair/transformer/completion/heavy/repair.py)
  can strip H as a separate final projection. A workflow caller needs
  the checked structure before that projection.
- Keep product binding and numerical evaluation outside the chain-local
  selector. Bind affected edges and their incident arms on the full structure.
  Evaluate only the changing terms inside the solver. After merge or rollback
  recheck the boundary, including pairs whose contact explanation changed
  while both endpoints stayed put.
  Keep the [current diagnostic consumers](validation-consumers.md) on
  their own contact domains and scoring policies.
- [Fixed H placement](../../src/protrepair/transformer/completion/hydrogen/core.py)
  binds generated slots to selected identities before assigning fields.
  A residue-level rebuild can supply a trial, but copy back only the
  affected H positions after verifying identity and attachments.
  Site chemistry owns coupled H, charge and order edits. Share the field
  rules, not the solver or the authority to remove H. Keep terminal,
  cap and retained-compound writers on their own policies rather than
  changing a shared patch default underneath them.
- [Stereo correction](../../src/protrepair/transformer/completion/stereochemistry/correction.py)
  must bind before its own deletions. H preparation and
  [refinement prerequisites](../../src/protrepair/transformer/refinement/repair_stage.py)
  must also use the checked result before re-observation. A later
  optimization cannot justify an invalid preparation.

Committed packing retains its [separate contract](../faspr-runtime-policy.md),
including H invalidation and the warning for incomplete linked side chains.
Reference packing supplies trial positions only. This proposal does not
change proximity-based bond inference, branch ranking or file formats.

## Tests that distinguish the designs

Run the same cases through local and reference completion. Vary trial
pruning, singleton recovery, rigid salvage and fallback. For the same
selected identities and chemical edits, these paths may disagree on XYZ
but must agree on which current facts survive. Compare the structure
before replanning as well as the final result: a later action can mask
an earlier loss.

| Vary one input or operation | Compare |
| --- | --- |
| Mask one or both CB atoms at a declared disulfide; repeat across a chain boundary and with an oxygen linked to a retained ligand | Displacement by role, both joins, crossing angles, stereo and contacts. Include a bad fixed fit that an adjusted pose improves and a torn link that scores fewer clashes. |
| Reverse a link definition or duplicate a symmetric match; then substitute an incompatible group with the same atom names | One contribution per term for equivalent mappings. No transfer by spelling or best geometric fit. |
| Hold the external length fixed and bend one angle. Repeat with its reference, without its scale, without the reference and without an operand | The angle reading, participation in fitting and availability of a grade change independently. A missing operand blocks measurement. |
| Supply the missing arm and then roll it back, keeping the opposite partner fixed | Reassess the attachment and any new contact explanation. Neither a trial-only reference nor a vanished defect survives as credit. |
| Change the parent frame of a supplied D while leaving another H frame intact; repeat with the D fixed or its parent ambiguous | Under a heavy-only goal, check the dependent pose, isotope, fields and parent, and exact preservation of the unaffected H. No guessed attachment or silent removal. |
| Replace the typed link with an untyped declaration; add or remove contrary charge or H/D/T | Eligibility after heavy completion and actual topology after replanning. Include a case where filling the gap really should enable resolution. |
| Set charge to absent, zero or nonzero; repeat with an applied site choice different from the input | Current charge, written charge and subsequent H inventory in memory and after PDB and mmCIF readback. Include substitution away and back. |
| Permute unrelated rows with unequal occupancy, B and altloc while keeping the selected atoms identical | Per-site fields for heavy-only and H-only additions, retained isotopes and re-entry with zero-occupancy omission. [PDB blanks altloc](../ingress-policy.md#model-and-variant-selection); compare labels in memory and mmCIF. |
| Refuse a join beside supplied D/T, with an independent gap elsewhere | Original isotope sites, bonds and fields, no false success event, independent repair retained. Repeat with a contact that appears only after rollback. |

For the [scope comparison](#which-changes-stand-together), run all eight
subsets of X, Y and Z from S. Hold the donor, H and acceptor positions
fixed when switching between `{X, Z}` and `{Z}`. The contact should lose
its exemption without a change in distance. Test placement separately:

- In the [two-chain example](../../tests/unit/test_hydrogen_orientation_scoring.py),
  vary whether the rotor sees a generated amide H, a supplied D or a
  zero-occupancy D. Repeat without the backbone repair history.
- To distinguish a missed orientation from an impossible fit, use
  `nondegenerate_search(bond_length=1.0)` from the same file. Its H
  traces a circle of radius 1 angstrom. Put six non-accepting carbon
  markers on the six sampled rays at radius R from the donor. Test only
  the 2 angstrom H-C cutoff. At R = 2.95, all six samples clash but
  rotating the scan by 30 degrees clears all six. At R = 2.70, even
  halfway between markers the nearest is only 1.901 angstroms away.
  That midpoint maximizes the nearest distance,
  `sqrt(R^2 + 1 - 2 R cos(30 degrees))`, so the entire circle is blocked.
  The initial scan alone cannot distinguish the cases.
- In the same file use `nondegenerate_search(bond_length=0.96)` and
  `minimal_environment(1, marker=1.0)`. Replace the single site with O
  at (1.30, 1.00, 2.66) angstroms and set its partial charge to -0.1.
  Switch only its acceptor flag from false to true. Of the six ranks,
  only the first changes. The first position now beats the second,
  moving H by 0.96 angstrom even though the old winner's score is
  unchanged. Checking only the old winner misses this change.

Test [joint preparation](#which-poses-can-a-local-preparation-reopen)
against full enumeration on a small example. Give four branches two
choices each, initially pinning B0, C0 and D0. A0 hits a fixed atom.
A1 hits B0. B1 clashes with C0 only through a generated H. D is remote.
Both its poses include a newly placed, supplied zero-occupancy deuterium.
With just those conflicts, the 16 combinations admit `1110` and `1111`
in ABCD order. With enough trials the selective search should find
`1110` without reopening D. Reverse A's trial order. Repeat with both
choices pruned before assembly: require the same recovery when the
generator identifies B and an explicit gap when it gives no evidence.
Finally, put an unknown H requirement beside a solvable pair. Check
independent progress separately from readiness for refinement.

Compare each fresh trial with the reuse path for the same scope. Visit
sibling scopes in both orders, then return to the original scope. At
equal budget compare atom fields and positions, topology, choices,
coverage, witnesses, ordered events, refusals and errors. Check the next
decision too: identical coordinates can hide stale evidence. Include
the cost of building and comparing the inputs when timing reuse.

Compare current preservation and rebuilding with missing-only fitting.
Independently enable dependent H adjustment and coordinated heavy motion,
including both together. Apply the old and proposed selection rules to
the same admissible candidates to isolate the effect of selection.

Record missing proposals, failed checks, missing evidence, budget limits
and the selected outcome separately. Use paired cases on independent
structures, including intact controls. Report recovery, refusals, masked
coordinate errors, drift of unmasked atoms, new or worsened contacts
before and after H preparation, assessment coverage and runtime.
Reserve hidden coordinates for scoring. The fitting method, field defaults
and production policy remain open.
