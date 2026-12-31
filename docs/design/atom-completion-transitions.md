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

The [validation model](structure-validation.md#a-repair-is-a-transition)
distinguishes the run input **I**, the parent **S** before the operation
hides any atoms, and the assembled candidate **T**. The
[ingress observation](../ingress-policy.md#original-chemistry-observations)
can predate I or be absent. Passing a repaired structure to a new run
makes it the new I without turning computed coordinates into observations.

A trial view can omit H, a disconnected fragment, other chains or
retained compounds. A reference can suggest positions. Neither supplies
the inventory or topology to publish.

One **operation** can try several sets of targets. Search proposes
a set U. If edit policy grants a scope for U, a **trial** starts
from S. For example, a trial can add three H atoms and then turn
the group. The positions before the turn need not pass the final
contact check.

    search(operation, search feedback, budget, search policy) -> next targets and choices or stop
    permit(operation, targets, edit policy) -> EditScope, Blocked or Interrupted
    solve(trial, trial view, choices) -> solve run
    assemble(trial, alternative, chemical edits, assignment rules)
        -> proposal or failure
    bind(trial, proposal) -> extended trial or binding failure
    assess(trial or transition, reached checkpoints, queries and criteria) -> evaluation
    checkpoint(phase, trial evaluation, checkpoint policy) -> proceed or stop this attempt
    compare(cleared pocket, turn options, scoring profile, turn policy) -> turn comparison
    finish(trial, target outcomes) -> transition or incomplete trial
    admit(transition evaluation, admission policy) -> admit, refuse or withhold
    rank(admissions with decision Admit, preference policy) -> ranking

The workflow fixes the [operation and its scope](#operation-and-scope)
before the solver acts. Repeat assembly and [binding](#the-edit-account)
for each selected step. Check permission at each write. Run a
[checkpoint](structure-validation.md#checks-on-a-candidate) as soon
as the next step depends on it. For example, check the turned H group
in its pocket before starting refinement. Only a finished trial can
enter admission.

Only a selected, admissible T can replace S. A rejected trial can
still guide the next attempt. For example, a failed H placement can
point to a turn worth reopening. Publishing the H-free intermediate
would let the planner interpret an omission as a chemical fact.

### Operation and scope

These are private record shapes for the comparison. Brackets indicate
which objects a value is bound to. A [snapshot](structure-validation.md#a-small-algebra-for-the-results)
includes its [atom evidence](#python-representation). Reuse the
operation's existing request, action and chemistry types.

```text
Operation   = { input: Snapshot, parent: Snapshot, input_matches: Matches[I,S],
                request: Request, action: Action, bindings: Bindings }
Bindings    = { components: ComponentLibrary, restraints: Optional RestraintLibrary,
                reference: Optional Snapshot, polymer: PolymerChemistryBindings,
                retained: partial map ResidueId -> SelectedRetainedChemistry }
Target      = { task: RepairKind, subject: Site | AtomRole | Link }
Blocked     = { obstacles: NonemptySet ScopeObstacle }
ScopeObstacle = { applies_to: Together(nonempty subset of U) | Unlocalized,
                  cause: Refusal(reason) | EvidenceGap(gap) }
EditScope   = { operation: Operation, targets: Set Target,
                grants: Set Grant, requirements: Set Requirement }
Grant       = { target: Target, write: AllowedWrite, conditions: Set Precondition }
AllowedWrite = MayAdd(role) | MayRemove(selector) | MayRename(selector, role)
             | MayPlace(selector) | MayTransport(selector) | MayChange(key, decision)
Selector    = Existing(ref in S) | Introduced(role)
Requirement = { applies_to: Target | Grant | WholeTrial,
                when: AtPhase(Phase) | AtFinish, check: CheckRule }
```

| Field | Owner and lifetime |
| --- | --- |
| `input`, `parent`, `input_matches` | The workflow supplies I, S and their [correspondence](#carry-matches-between-steps). A standalone call starts at I = S with identity matches. |
| `request`, `action` | The caller's normalized intent and the particular transformation being tried. Withdrawing a heavy rebuild need not withdraw H preparation on the same residue. Neither changes the request. |
| `bindings` | Retain the [execution inputs](../../src/protrepair/workflow/actions/context.py) and [polymer bindings](../../src/protrepair/chemistry/microstate/context.py) for backbone availability, peptide ports and protonation. Re-evaluate their consequences on each actual snapshot. Changing a fixed input starts another operation. |
| `targets` | The set U selected for this trial. A site or role includes its residue and variant. A link identifies both roles. An omitted target can still affect a check. |
| `grants` | Each grant cites a target in U. Its subject can be a dependent atom outside the target. A role specifies the residue, variant, component and atom role, including parent and isotope where applicable. A chemical key identifies a charge, edge, component or site choice. |
| `requirements` | Bind each check to its subject at the specified [checkpoint](structure-validation.md#checks-on-a-candidate) or at completion. A rule for a particular grant applies when a write uses that grant. Checking a neighbor grants no write to it. |

Resolve library defaults before binding. An absent reference supplies
no donor. Without a restraint library, no grade can rely on that
library. Bind [retained selections](../../src/protrepair/chemistry/retained_non_polymer/evidence.py)
once per residue, rejecting duplicate keys. A refusal differs from a
missing entry. Bind each policy at its decision point, outside the
snapshot. Changing admission policy alone leaves measurements intact.

When edit policy reaches a decision, issue a scope for exactly U or
return `Blocked`. A refusal rules out U as proposed. With gaps alone,
withhold judgment. Keep both when, for example, one target requires
moving a protected D and another lacks the source occupancy needed
to decide whether its D may move.

`Together({X,Y})` concerns the combination. It says nothing about X
or Y alone. Use a singleton for a known individual cause and
`Unlocalized` if the affected targets cannot be identified. A target
omitted from the reasons has no implicit grant. Return the
[result to search](#feedback-to-search) before trying a smaller U.

A selector names what a grant can cover. Bind it to a particular
occurrence at the write. `Existing` follows a continuing atom of S.
`Introduced` requires a [trace to the actual addition](#carry-matches-between-steps)
in this trial. Permission to add an H alone does not authorize a
later turn. If grants overlap, edit policy must resolve which authority
and obligations apply. The materializer cannot pick the first match
or drop joint constraints. Derive a fresh scope on S for a different U.

For example, [standalone heavy completion](../concepts.md#planning-and-transformation)
keeps a supplied D fixed. [Refinement preparation](#which-poses-can-a-local-preparation-reopen)
can permit `Place` on that occurrence conditional on restoring its
supporting branch. Check the source facts before placement and require
the branch and attachment in the finished product. Withdrawing the
branch removes the justification for moving D.

### Atom correspondence

An `AtomRef` addresses an atom within a snapshot. Identify continuing atoms
as the operation assembles T, before indexing the result by name. Require
the same residue occurrence, selected variant, atom role, element and
isotope. A recorded rename can preserve a role. A
[component substitution](../faspr-runtime-policy.md) replaces the side
chain even when both components have a CB. It can preserve the backbone
atoms while superseding their previous chemistry.

For H, D and T, check the parent role too. A supplied DB1 can continue
even if CB is missing in S. The applicable template and attachment
evidence must identify CB uniquely, with no conflicting bonds. Check
the new CB-DB1 bond in T.

The continuing pairs form a partial bijection `m` from atoms of S to
atoms of T. Each atom can belong to at most one pair. An untouched
occurrence continues with `Keep` even if its attachment or a field was
already uncertain. Include these implicit pairs when checking for
collisions.

    Continue(s, t)   m(s) = t
    Remove(s)        s outside the domain of m, with an explicit removal
    Add(t)           t outside the image of m, with identity, pose and field sources

Account for every input and output once. Record unresolved matches
separately: neither an uncertain match nor a missing solver output
authorizes removal or replacement. Withhold edits that need the missing
fact. An ambiguous attachment at A:10 need not block a repair at A:50.
It matters if a required contact check at A:50 needs that attachment.

Check every edit against the scope. A trial mask contributes no step.
Rejecting a candidate leaves both atoms and provenance on S unchanged.

For accepted steps S to T to U, a site continues from S to U exactly
when the two matches meet at the same occurrence in T. The identity
step matches every atom to itself. Across any number of steps, continuity
depends only on an unbroken chain of matches. An addition to T
can continue into U and still be new relative to S. Removal followed
by addition under the same name breaks the chain. Neither permissions
nor verdicts carry over by composition.

### What each match carries

The [snapshot](structure-validation.md#a-small-algebra-for-the-results)
retains sequence context and [provenance](../../src/protrepair/structure/provenance.py).
Some evidence concerns an absent atom, an omitted cap or a residue's
selected microstate. It cannot live solely on the current atoms.
For each affected atom the next operation needs three distinct answers:

| Question | Continue | Add |
| --- | --- | --- |
| Which source facts still apply? | Retain each claim while its role and chemical prerequisites hold. Retire superseded claims without rewriting the observation. | Establish a match for each fact used. Restoring an absent isotope can use source evidence without reviving the removed occurrence. |
| Did this workflow create this occurrence? | Preserve existing evidence. Recalculating XYZ cannot supply it. | Credit creation only when the operation establishes it. The workflow can also receive an atom from a caller. |
| Where did this position come from? | Apply the pose edit below. | Identify the applicable source position or the placement that supplied the coordinates. |

Consider HA on a substituted lysine. Replacing H with D and then D
with H cannot restore the first H's creation evidence, even at identical
coordinates. [Bonded motion](../../src/protrepair/workflow/actions/bonded_geometry_motion.py)
needs evidence for the last H before treating it as locally generated.
Without that evidence its origin may be unknown.

Keep the **current** charge, distinguishing unspecified, explicit zero
and nonzero. Only a chemical edit can change it. Apply that edit with its
bond orders, H inventory and site choice. Map surviving bond endpoints
and account for changes in relationship, order and evidence under the
[topology rules](../topology-bond-policy.md#source-bond-preservation).

For example, hiding lysine CE and NZ to fill CD cannot erase an effective
neutral NZ charge. The original file might have left the charge blank.
Replaying that file over a selected microstate would lose the same fact
as rebuilding from the pruned residue.

### Coordinate changes

The basis of a position identifies the source observation or the
computation that supplied it. Leave the origin unknown if neither
can be established. A rigid change of frame preserves the basis.

| Pose edit | Effect on the position's origin |
| --- | --- |
| Keep | Retain the position and its derivation. |
| Transport(group, position) | Keep the basis and apply the group's rigid motion. Record the resulting XYZ for this atom. |
| Place(position, basis) | Establish a new basis even if XYZ is unchanged. A fit is computed. Reusing a source H position requires a [matching frame](#follow-the-hydrogens-actual-dependencies). |

To establish a common change of frame since a snapshot, follow each
operand through the matches and compose its motions in order (`Keep`
contributes the identity). Require the same net rigid motion. A broken
match, an intervening `Place` or an unknown motion breaks that proof.

For example, CA and a fitted CB can move together **since the fit**.
CB stays computed. If only CB and SG move together next, CA and CB
no longer share that motion. Group membership lasts one step.

Frame evidence cannot certify a numerical result. The
[alignment](../../src/protrepair/geometry/rigid.py) evaluates
`(x - c) @ R + d`. Evaluating `x @ R + (d - c @ R)` can round
differently. Even an internal bond can cross a grading threshold.
For the comparison, remeasure and regrade affected terms on the
assembled XYZ, including terms wholly inside the group. Check contacts
across its boundary too. Use the existing diagnostic rules throughout.

Decide [what a position can establish](#what-can-a-position-establish)
at the point of use. A repositioned D can retain its original zero
occupancy and participate in a contact check without supplying an
independent observed direction or permission to move it again.

### Which record supplied this atom?

Suppose the first model gives NZ an occupancy of `1e-60` and the
second gives it `0`. Both can reach the reader as `0.0`. Keeping the
first position and the second declaration would let the
[side-chain omission rule](../ingress-policy.md#zero-occupancy-side-chains)
delete the wrong atom. Even a unique match on residue, component, name
and altloc within the second model would give the wrong answer.

Distinguish three occurrences within **one read**:

| Occurrence | Address | Question |
| --- | --- | --- |
| Record R | PDB entry and coordinate line, or mmCIF block, coordinate table and row | What did this record declare? |
| Parsed atom N | Model occurrence and atom slot in the native parse, before variant selection | Which coordinate did the reader supply? |
| Observation slot O | Slot in the selected observation | Which parsed atom survived selection, renaming and omission? |

    coverage : Population -> Closed | Open(nonempty gaps)
    binding  : MatchingGroup -> Bound(nonempty set of full pairings) | Unbound(reason)
    records  : N -> One(R) | Alternatives(Rs) | Unbound(reason)
    group    : NormalizedIdentity -> Population(R)
    chosen   : O -> N

    evidence(o, field) = interpret(records(chosen(o)), field)
    duplicates(o) = group(normalize(identity(chosen(o))))

Carry the chosen N through selection. Each surviving O points back
to one N and no two slots claim the same N. A
[terminal rename](../ingress-policy.md#terminal-oxygen-names) changes
the address, not that choice. Filtering the observation restricts this
map to the survivors. A later edit of the current structure uses
[atom correspondence](#atom-correspondence) instead.

**Establish the population first.** The
[format adapter](../../src/protrepair/io/gemmi_ingress.py) must account
for the records of the first model the reader actually parsed.
The model token on a record and membership in that model are different
facts. A missing token cannot promote the next numbered model. Nor does
the first change of number necessarily end the population.

- In PDB, the record named `END` closes the entry. `ENDMDL` closes a
  model. A new `MODEL` cannot extend a preceding model, even if its
  coordinates had no `MODEL` header. Keep native parse refusals. Use
  the same coordinate population for serial lookup and atom annotations.
  A `CONECT` after `ENDMDL` but before `END` still has its own scope.
- In mmCIF, take coordinates, model tokens, identity columns and atom
  declarations from one coordinate table in one block. This includes
  a single row written as tag-value pairs. Apply author and label name
  rules within that row. A separate loop of equal length supplies
  neither a preferred name nor a missing field.

Check record and field boundaries on the text the parser received.
Splitting PDB text at a bare carriage return can expose an `ENDMDL`
that the coordinate reader never saw. Both scans can report one NZ
with the same serial, XYZ and converted occupancy from different
lines. Use the same boundaries or verify agreement. Otherwise leave
each affected population open, including any later records whose
model membership is uncertain. A file read that translated newlines
cannot certify a separate string read.

Check [numeric domains](../ingress-policy.md#numeric-atom-values) on
the declared numbers before narrowing them. Keep the declaration,
the result of that check and the converted value distinct. For example,
`-1e-60`, `0` and `1e-60` can all compare equal to zero after conversion.
Only the first violates the occupancy range. Only the second declares
zero. Neither a discarded alternate nor a failed match can erase a
required input check.

**Bind before discarding alternatives.** Group first-model records
and parsed atoms by the reader's pre-rename identity (chain, residue
number, insertion code, component, atom name and altloc). Preserve
case where the reader does. Use a record kind such as `HETATM` to
distinguish atoms only if the reader establishes it for that atom.
A residue flag alone can describe a mixture of record kinds. A population
is [closed](structure-validation.md#a-small-algebra-for-the-results)
when its members are known and fully enumerated. A row of uncertain
membership leaves each population it could affect open.

Closure does not prove correspondence. Ask which R could have produced
each N under the format adapter's decoding rules. Use direct links
and guarantees about **native** fields, before annotations and variant
selection. For example, where a blank charge decodes to 0 and `1+` to
1, a native charge of 1 excludes the blank. A native 0 cannot distinguish
blank from `0+`. Do not invert a lossy conversion by proximity or use
an annotation copied from R to prove that R supplied N.

Form **matching groups** by native identity on both sides. Join groups
if a match or constraint crosses them. Require a one-to-one pairing
covering both sides and satisfying all constraints. Dropping a record
with no compatible slot could turn a count mismatch into a false match.
Even equal counts do not suffice: two slots might require the same record.

- If either side is open or no such pairing exists, return `Unbound`
  with the cause. One visible candidate is not proof. A failed or
  interrupted evaluation cannot establish that no pairing exists.
- Otherwise, `records(n)` projects the full pairings to slot n.
  One possible record gives `One`. Two or more give `Alternatives`.
  Traversal order and reused serials cannot break a tie.

Full pairings specify the answers, not a list to materialize. Share
one candidate set when every permutation is admissible. With only
slot-to-record restrictions, test a compatible partial assignment by
matching the remaining slots to the unused records. If there are joint
constraints, the extension must satisfy those as well.

For a bound atom, retain each declaration that agrees across its
possible records, including its presence or absence. Two NZ records
can agree on B and disagree on occupancy. Preserve B, report the
occupancy conflict and keep the multiplicity. Agreement does not
identify a particular line. Keep the candidate records for
[questions about their values or relationships](#support-under-uncertain-correspondence).

**Check duplicates separately.** Apply the ingress identity rules to
all records before selection. For example, `nz` and `NZ` can denote
distinct parsed atoms but collide after uppercasing. Even a unique
record for the selected `nz` leaves two records in the normalized
group. This group answers duplicate questions only. If the selected
`HB` declares H and discarded `hb` declares D, the shared key cannot
assign D to `HB`. Resolve every atom annotation through the same
binding. Keep the group's coverage and the declarations together by
record, including element and charge. Two NZ records can both declare
zero occupancy. If only one explicitly declares charge zero, their
annotations disagree. Two absent charge declarations agree. Neither
the count nor the selected occupancy answers that question.

**Choose the population for the question.** A selected side-chain
atom needs its own declaration. To prove a
[whole residue or interval](../ingress-policy.md#whole-zero-occupancy-residues)
has zero occupancy, require a closed, nonempty population at each
residue slot. Every first-model record there must explicitly declare
zero, including discarded alternates. One positive alternate disproves
the claim even if other records are missing. A gap affects only checks
that depend on it. The [ingress policy](../ingress-policy.md) owns
selection, refusals and permission to omit. These rules describe the
evidence for a read, not which irregular files to accept.

### Occupancy, B factor and altloc

An atom can arrive with occupancy 0.43 and no accessible source record.
Preserve the number without claiming to know how it was obtained.
For each field distinguish the applicable source evidence, the value
the structure carries and what a particular consumer needs.

    FieldEvidence = Matched(site, Present(value) | Missing | Unknown(reason))
                  | NoApplicableSite | Unresolved(reason)
    Carried       = Unspecified | Source(present field)
                  | UnverifiedOrigin(value) | AssignedByModel(value, rule)

`Matched` refers to the observation site. Its [record evidence](#which-record-supplied-this-atom)
can establish one field without identifying a unique line. `Missing`
means a known omission on that site. `Present(0)` means an explicit
zero. Use `Unknown` for an indeterminate field on a matched site,
preserving the reason, such as a reader default or an invalid token.
Use `Unresolved` for an `Unbound` record or conflicting assignments.
Neither means that the atom has no applicable source site.

Check direct attributions together. Within one observation, all
per-atom source claims for a current atom must agree on one O.
Two atoms in the same product cannot both claim that site.
This includes implicit copies. Test applicability separately for
each field and for the position. Any number of atoms can still use
the same neighbor as a reference or share a chemical constraint.

**Continue.** Carry each field unchanged, including its origin, explicit
zero or absence. This follows from atom correspondence, whether the
[pose edit](#coordinate-changes) is `Keep`, `Transport` or `Place`.
On an ASP to LYS substitution the continuing backbone N and CA retain
all three fields even though the operation retires old charge and
protonation evidence.

**Add.** Use `Source` only for a specific, present field that applies
unambiguously to this atom. A [restored terminal D](../concepts.md#planning-and-transformation)
can have its original occupancy even with new coordinates. Knowing that
NZ carried one D cannot by itself assign distinct B factors to the new
hydrogen positions. Reserve `UnverifiedOrigin` for values already supplied.
Leave a field unspecified if permitted. If a required assignment lacks
support, withhold the dependent edit.

**Resolve for a purpose.** A consumer might use CB's occupancy for HB2.
Evaluate that rule on the current snapshot. Neither the result nor a
file writer's default changes the carried field. Membership in a modeled
conformer does not establish a source altloc. A new snapshot needs its
own evaluation, including any missing or replaced support.

Reserve `AssignedByModel` for a rule that requires a lasting assignment.
This proposal introduces no such rule. The record explains the assignment
at that time. If a policy requires continued agreement with the parent,
check it afresh. A failed or blocked requirement prevents admission
unless an authorized edit restores it. A consumer fallback cannot
settle a disputed match.

No field value or absence identifies an addition. Permuting rows without
changing the selected input must preserve every assignment. Neither
row one, a donor's metadata nor a zero-occupancy omission receipt supplies
a default.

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
and its H. This fitter excludes zero-occupancy H as direction evidence.

The fitter and the placement check use the same [bound H angles](../../src/protrepair/transformer/completion/shared/peptide_attachment.py).
The fitter tries turns that give an ideal angle, then samples the intervals
between angle limits. The placement check tests the assembled coordinates
against all affected H, bond and stereochemistry constraints and screens
the new atoms for clashes against the input, including other chains and
ligands. The search can miss a narrow opening in the pocket. If no trial
passes, the repair can remain unresolved.

For a missing microstate H, ordinary completion may reuse its recorded
position only if the parent and defining heavy neighbors still match
the source frame. Apply any known common rigid transform to the H too.
A refit landing at the old XYZ cannot prove that match. Without a
matching frame, generate coordinates on the current structure. Retain
the isotope and each [scalar field](#occupancy-b-factor-and-altloc) for
which the input evidence still applies. Explicit site requests have
their own [input and anchor checks](../../src/protrepair/chemistry/microstate/context.py).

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
  supported check or a way to preserve that term. A rule can require
  a common rigid motion without grading the length. If it requires
  unchanged measured length, compare the two readings. Neither test
  establishes that the length is good. Check the angles separately.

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
scores alternatives in the pocket of the first clear fit. Generate
the turns from the [same unturned positions](#alternative-turns-from-one-parent).
Each comparison uses a single capped local model with a 6 angstrom
context. Compare the proposed turn with its first clear turn again in
the assembled structure. If either the model or the improvement
disappears, restore that group's contact fit and recheck the remaining
changes. Never add energies from overlapping models.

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

### What can a position establish?

Consider HB2-CB-CG while fitting a missing CG. To test this angle we
need the proposed CG. To constrain the fit by an observed direction
we need evidence independent of the proposal. Requiring an observed
CG for both questions would prevent testing the repair. Accepting
the fitted CG as evidence for both would let the fit confirm itself.

Start with the term the caller needs, including roles that still lack
an atom. Bind its operands **together** on one pose. For an angle the
center matters. For an observed direction the relative frame matters.
Neither relation follows from per-atom `usable` flags.

For each read, fix the query, term, active bindings and pose. The pose
is a snapshot on a path or a solver view with one choice of positions.
The query specifies the operand roles and the facts it requires.
Resolve them locally:

    occupant   = Occurrence(ref) | IntendedAddition(role) | Absent | Unresolved(gap)
    point      = Stored(ref) | Offered(position, basis) | Unavailable(cause)
    support    = Established(evidence) | Contradicted(reason) | Undetermined(gap)
    resolution = (role -> occupant * point) * (required proposition -> support)

An existing D can take an offered position. The same XYZ could also
be an offer for a new D. Only an `Occurrence` can supply a `Stored`
point, from its own slot. Bind each offer to the occurrence or intended
addition for which it was made. Absent and unresolved occupants leave
the point unavailable for that role. If the atoms are known but their
attachment is uncertain, keep the points and record the gap on the
attachment.

Only a solver view can use an offer or an intended addition. A screen
can use a proxy if its profile allows one. On assembly resolve the
roles again, using only actual occurrences and their stored positions.
Follow the [edit account](#carry-matches-between-steps) to check which
writes supplied them. A pose that lacks a required atom cannot borrow
it from the solver. These views add no fields to the structure.

| Use | What establishes the required relation? |
| --- | --- |
| Test a proposed placement | Match the roles to the proposed product and use the positions under test. After assembly check the realized attachments and read the current XYZ. |
| Use a supplied direction as independent evidence | Match the defining atoms to the observation, check their [common motion](#coordinate-changes) and apply the profile's source requirements. A fit at the same XYZ fails the frame proof. |
| Hold an atom fixed during a search | Establish which occurrence and position will remain in this search's environment. Check the current targets, pending replacements and any required [placement support](#what-does-a-reader-need-at-the-point-of-use). A fixed position can be computed. |
| Check a product contact | Resolve both endpoints and any facts needed for exemptions on that pose. An atom can count here even if the solver could move it. |

Apply the active chemistry and coordinate bindings to the whole term.
Two poses can each supply one arm without either supplying the angle.
Likewise, [uncertain correspondence](#support-under-uncertain-correspondence)
can leave each role individually possible without a joint match.

Measure each term whose own prerequisites hold. A candidate supplies
coordinates **to test**. It need not already have passed that test.
Map the result to the [check's item](structure-validation.md#a-small-algebra-for-the-results):

- A missing arm blocks the angle. A zero-length arm also blocks it,
  but the length itself is measurable.
- Without a reference the measured angle remains ungraded. Only a
  measured comparison can put it outside tolerance.
- A contradicted attachment can independently rule out the repair.
  A geometric angle between three points does not settle their bonds.

The [decision rule](structure-validation.md#who-decides) determines
what to do with each result. After a change, follow occurrences and
resolve the prerequisites again. A continuing atom can lose support
when a neighbor moves. A coordinate computed in a previous operation
can still be measured without recovering the original solver run.

#### Support under uncertain correspondence

**Evaluate the question before taking consensus.** Suppose two records
could have supplied the same DB. Their occupancies can round to the
same native value. A decision about the sign can still be possible.

| Possible declarations | Exact value | Occupancy > 0 |
| --- | --- | --- |
| `1e-60` and `2e-60` | Unresolved | Established |
| `1e-60` and 0.00 | Unresolved | Undetermined |
| `1e-60` and a PDB blank read as zero | Unresolved | Undetermined |
| 0.00 and 0.00 | 0.00 | Contradicted |

For each [matching group](#which-record-supplied-this-atom), let Q
contain the native slots the question can read, including slots
that affect operand selection. Restrict the full solutions to Q:

    views(Bound(P), Q)   = { restrict(p, Q) : p in P }
    views(Unbound(c), Q) = { assign Gap(c) to every slot in Q }

Combine the views of independent groups. An unbound group contributes
one view with gaps, never zero views. A question needing no slots has
one empty view. Neither case supplies any record evidence.

Consider a matching problem with slots A, B and C, two zero records
and one positive. Only C is restricted: it must take a zero.
Even if selection drops C,
exactly one of A and B must take the positive record. Lift the
restriction on C and both can take zeros. A and B have the same
individual candidate lists in both cases. Checking only that they
take distinct records loses the difference.

Fix the pose and claim:

1. **Within one view**, take all declarations for a bound slot from
   the same record. Evaluate the whole claim. One contradiction
   defeats a conjunction. If the rule accepts alternative proofs,
   one complete proof suffices. For instance, a computed position
   rules out a source placeholder even with a gap in the occupancy
   evidence.
2. **Across views**, return `Established` if every view proves the
   claim, `Contradicted` if every view disproves it, and
   `Undetermined` otherwise. Retain the evidence or the cause of the gap.

Check uniqueness and agreement **on the set of views**. Each pairing
selects one record. That alone cannot establish a unique supplier.
For a sign at one slot, one pass over its possible records suffices.
Agreement on positivity cannot supply a
numeric occupancy, identify a record or clear a duplicate check.

For example, two NZ records declare `0` and `1e-60`. Only one declares
`0+`; the other leaves charge blank. Both parse with occupancy and
charge zero. Was a charge declared on the zero-occupancy record?
Swapping the charge fields reverses the answer without changing
either field's set of possible values.

**Using a larger candidate set.** To prove a sign without finding
every exact match, first establish that at least one pairing exists
and that the set covers every possible supplier. A unanimous sign
then holds for the actual slot. A split in the larger set is
inconclusive. To demonstrate ambiguity, exhibit two assignments that
extend to full pairings and give different answers. A failed search
is evidence about the search, not about the declaration.

**Check the same proposed edit in every view.** With C restricted,
each pairing has a zero among A and B. Neither atom is always zero.
A policy requiring an explicit zero on the atom to move cannot
authorize either move from the count.

### Which poses can a local preparation reopen?

A local refinement may require a complete side chain outside the atoms
it can move. Adding CG changes the frame for H on CB, even though CB
stays put. The planner selects the repairs to attempt together (U) and
which trial poses to reconsider. Neither choice expands the set of
atoms the force field may move.

For the comparison, a supplied H, D or T is a **source placeholder**
only if its occupancy declaration is `Matched(site, Present(0))` and
its current position still comes from that same site. Use the
[declaration](#occupancy-b-factor-and-altloc) captured at ingress.
A missing declaration, a reader default and a small positive number
rounded to zero grant no exception. A computed position rules out
this claim even if its occupancy evidence is incomplete.

Apply that fact separately:

- **Contact comparison.** Resolve eligibility on each side under
  the same profile. Only a source placeholder can receive this
  exclusion. Do not derive the mask from the planned or actual moves.
  Keep [coverage changes](structure-validation.md#comparing-contact-coverage)
  separate from changes in overlap.
- **Motion.** Keep existing positions fixed unless the edit scope
  permits placing a source placeholder. Require the source zero on
  the continuing atom, an unambiguous attachment and a frame that
  depends on the branch being restored. Verify the preconditions on
  the position **before** the write. On the product verify that the
  branch survived and the atom kept its identity, parent and fields.
  The fitted position must now participate in checks. It cannot use
  the original exception a second time.

If required evidence is unavailable, retain the gap and withhold the
dependent edit. Failing to prove an exception does not prove that the
coordinate supplies an observed direction.

**Use one rule for fitted operands.** The
[fixed-H fitter](../../src/protrepair/transformer/completion/heavy/hydrogen_fit.py)
and the [joint fitter](../../src/protrepair/transformer/completion/heavy/branch_motion.py)
need a heavy seed. For this comparison require each proposed arm and
distal atom to belong to that fit, match the intended connectivity
and have finite coordinates. Both generators and the frame check can
use these positions without a source occupancy. Permuting unrelated
rows must leave this answer unchanged.

Check the fixed parent, axis, retained directions and generator limits
separately. A turn requires a defined axis. To test the narrower claim
that a retained H constrains the fit by an observed direction, require
positive declarations and a common observation frame for the H and
its parent. Moving both by the same rigid transform preserves that
frame. Refitting either one breaks it, even at identical coordinates.
A fixed modeled H still constrains the product through its position.
Constructing a replacement H cannot rely on its old placeholder direction.

For each alternative, check the [affected terms](../../src/protrepair/transformer/completion/shared/peptide_attachment.py)
against that alternative's positions. Include terms absent from the
seed screen. For example, after adding CG to the [masked aspartate](#what-does-a-reader-need-at-the-point-of-use),
check HB2-CB-CG and HB3-CB-CG whether HB3 stayed fixed or was refitted.
No proxy or abandoned fit can supply CG. If ordinary completion runs
instead, derive its terms from its own edits.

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

The solver can screen out several poses and still offer another. Keep
both kinds of evidence, even when the caller stops at the first offer.

```text
SolveRun    = { events: Sequence SolveEvent, end: SolveEnd }
SolveEvent  = Offer(choices, positions) | Screened(choices, nonempty obstacles)
SolveEnd    = { reason: Exhausted | Stopped(reason) | Failed(error), gaps: Set Gap }
Obstacle    = { cause: Finding | Gap, implicated: Set Choice }
```

Bind the run to its starting trial, view and pins. Report a gap if the
screen cannot explain the rejection or identify its dependencies.
Keep any known clash alongside that gap. A proxy clash explains a
screen decision. It cannot establish a clash on an assembled structure.

Process events as they occur. On early exit keep the evidence already
obtained, including screening in the batch that yielded the offer.
`Exhausted` means the chosen generator ran out of alternatives. A
budget stop, a caller stop and an execution error have different causes.
If the generator cannot explain an empty result, record the gap in
`SolveEnd`, even when there was no choice to screen. None of these
outcomes proves geometric infeasibility.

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
   is available within budget.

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

### Which positions can guide a branch search?

**Proposed comparison.** Start with the coordinates the next assembly
will actually receive. A fixed atom in a search need not stay fixed
through assembly. Conversely, a newly built atom can constrain a search
without any measured occupancy.

In [branch preparation](../../src/protrepair/transformer/refinement/branch_preparation.py),
let **K** be the heavy scaffold with the first isotope placements and
**V** the result of `finish(K)`. If V fails a check, it may guide the
search. For an offer q, build **K(q)** on the same heavy scaffold with
q's branch coordinates and run `finish(K(q))` afresh. Do not patch V.

Bind two facts per operand **for this search**. They belong to the
trial and its choices, not to a permanent classification of the atom.

| Question | Answers for this call |
| --- | --- |
| What is its role? | Free, pinned at a selected pose, held out of this single-branch scan, or part of the surrounding structure. |
| Does this position enter `finish`? | Retained on the scaffold, submitted with the offer, or predicted only. |

The [motion model](../../src/protrepair/transformer/completion/heavy/branch_motion.py)
predicts the new heavy atoms, the repositioned isotope and H riding on
the new atoms. Only the heavy atoms and isotope enter the offer.
Pinning a branch fixes its choice, not the fate of its riders. A
neighbor added or refitted by `finish`, even a heavy atom at unchanged
XYZ, supplies only a prediction from V. Match by the edits from K,
not by a shared name. An unresolved match is a gap.

**Check survival separately.** For each assembled offer, follow its
[edits](#the-edit-account) from K(q) through the remaining prerequisites.
Compare identity, parent where applicable, and exact submitted XYZ.
Report refits even at equal XYZ, replacements, removals and unresolved
matches. The input preservation check requires unchanged coordinates on
supplied sites outside the repositioned isotopes. The frame check needs
the resulting branch and isotope but does not require their XYZ to equal
the offer. Neither submission nor survival in V guarantees survival on
retry. A changed product needs its own checks; it cannot certify the
coordinates it replaced.

#### Compare allocation rules

Preparation binds the snapshots and identifies the writes it will
submit. Search policy chooses which points can influence the
[solver](../../src/protrepair/transformer/refinement/branch_search.py).
Compare three runs at the same [trial limits](#how-should-the-search-spend-its-trials):

| Run | Positions and pair rules |
| --- | --- |
| Current | Use V. Outside the moving and held-out sets, keep pins and sites with positive numeric occupancy. |
| Seed | Use V including predictions. Replace the numeric obstacle test with the eligibility rule below. |
| Scaffold | Bind the contact query on K. Score only retained and submitted points. Record predictions separately. |

The current solver checks the availability of every moving site,
including riders absent from K. In Scaffold, select the columns to
submit **before** looking up contact sites. Map contact indices back
to those columns. Preserve the layout needed to generate the motion
itself.

For Seed and Scaffold, use the all-atom contact query on the chosen
snapshot with its active bindings. A missing required pivot blocks
that fit. A gap in the surrounding structure leaves those contacts
unknown, not clear. For available background H, exclude only a
[source placeholder](#which-poses-can-a-local-preparation-reopen).
Missing occupancy grants no exception. Keep gaps in that evidence.
Do not extend the H exception to heavy atoms. Take submitted coordinates
from the current trial or pin, never from a displaced input H. In a
single-branch scan leave the other branches out. Rebind them as free
or pinned when coupling branches. Search roles grant no motion permission.

Use one pair rule for moving against background, moving against moving,
cross-branch conflicts and moving against pins. Bind topology and polar
chemistry to the run's snapshot. A fixed oxygen and an unchanged H-O
distance do not settle the [donor angle](../../src/protrepair/diagnostics/clash_topology_rules.py)
or [acceptor role](#which-changes-stand-together). Absence from the
[supported acceptors](../../src/protrepair/chemistry/polar_contacts.py)
does not establish a non-acceptor. Keep the current search cutoff
without a polar relaxation when support is missing, and record the
missing support separately from a known exclusion.

All three screens allocate work. Even Scaffold can skip a viable offer
if `finish` changes one of its submitted points. To prove that an offer
must fail would require the conflict to survive **every** permitted
completion, including changes to eligibility, exemptions and the
[baseline comparison](structure-validation.md#comparing-contact-coverage).
Only the [assembled check](#what-must-survive-preparation) judges the product.

In Scaffold, dropping a prediction only at the last filter is too late.
A predicted clash can remove a grid row, change which branches reopen,
displace a start or consume the last assembly attempt. Exclude predicted
points from **all** pair reads that influence offers, including reach
filters, margins, fit steps and ties. In Seed they may influence all
of these. Neither run can transfer a passing pair or a refusal to the
next product. If the motion model itself changes, compare it separately:
for example, the number of riders can change which pivots allow a bend.

#### Isolate the effect of predictions

Seed and Scaffold can differ in chemistry, not just positions. V may
even have failed input preservation. To isolate prediction use, replay
one Seed search twice on **the same V**. Hold the initial choices,
motion layout, axes, angle terms, topology, chemistry, pair rules,
ordering and remaining budget fixed. On the second replay remove a
pair term exactly when at least one endpoint is a prediction, everywhere
it influences allocation. If an endpoint cannot be classified, leave
that comparison unresolved. A K versus V difference cannot fill the gap.

On matched calls, compare actual pairs and cutoffs after spatial
and topology filtering, not just the site sets. Retain the operands,
their roles and the reason a queried pair contributed, was exempt,
was out of reach or lacked support. Compare each batch's selections,
reopened choices, starts, offers and [charged work](#feedback-to-search)
in order. Stream these comparisons rather than saving every grid pose.
When runs diverge, let each continue from its own state. A budget stop
does not establish that an untried assembly would have failed.

- Permute unrelated input rows without changing the selected atoms.
  Compare by corresponding atom roles, preserving multiplicity. Use a
  stable order for pair reductions and ties in the proposed runs.
- At fixed motion layout, change only a predicted rider position, first
  free and then pinned. Scaffold must offer the same edits in the same
  order at equal budget. In a separate control, move a submitted point
  across a non-exempt pair's cutoff and require its margin to change sign.
- Replace a submitted position during `finish`. A surviving atom name
  must not hide the new position basis. A rejected trial must not supply
  that position to its successor.
- Hold both endpoints fixed and move the donor. The search cutoff can
  stay fixed while the assembled H-bond exemption changes. Separately
  compare a bonded pair and a non-exempt neighbor. Rebind after refusal
  and on ordinary completion fallback.

Scaffold may spend trials on conflicts with H that reliably return.
Seed can miss a fit because a provisional H moves or disappears.
Replay a disputed complete choice from the same scaffold outside the
decision budget. A passing replay establishes one viable choice, not
that the bounded run would otherwise have failed. Compare actual
outcomes, coverage and cost on independent targets before choosing
a default.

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
outliers and stereochemical violations individually against S. Give
no credit for clearing a clash with an excluded placeholder. Compare
[stationary water contacts](structure-validation.md#a-repair-is-a-transition)
against both I and S. A failure elsewhere in the product can block
the combination without implicating every restored branch. Keep the
failing term and its participants when deciding what to retry.

Pass the checked structure and its specific H-frame checks to
[refinement](validation-consumers.md#which-refinement-moves-can-compete).
Keep the identities of the restored arms, H/D/T atoms, parents and
defining neighbors. Carry the obligations from the accepted preparation,
not the provisional fit or a set of names marked as modeled. Rebind
those roles and remeasure on each endpoint, shortened step and
H-refreshed alternative. A report that H moved cannot reconstruct
this information.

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

1. Request permission for U on S. Without a scope, skip assembly.
   Search can stop or propose another set within budget. Otherwise
   keep alternative poses for the same target in separate candidates.
   Reject conflicting writes unless the owning operation resolves
   them together.
2. Check each finished candidate, including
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

### Python representation

[`AtomGeometry`](../../src/protrepair/structure/geometry.py) carries XYZ and
optional fields. Occupancy is `float | None`. A site can carry 0.43
even when its source is unknown. An atom with no occupancy can continue
through the next edit. Neither value identifies an addition.

The [public constructor](../public-api.md#structure-io) still gives
`AtomGeometry(p)` the same value as `AtomGeometry(p, occupancy=1.0)`.
Completion uses `AtomGeometry.unmeasured(p)` for a new site without
applicable values. A coordinate edit uses the continuing atom's
`with_position` to keep its fields, including zero and `None`. This
records a placement even at the original XYZ. A copy retains the basis.
`transported` composes a known rigid motion with the input frame;
it cannot turn a supplied or fitted point into an input observation.

Bind evidence to [`ProteinStructure`](../../src/protrepair/structure/aggregate.py).
For example, `with_position` can move a continuing atom or copy a parent's
fields onto a new H. Only the operation assembling the candidate knows
which atom continues.

This is a proposed private representation. The two tables have different
indices:

- The [ingress observation](../../src/protrepair/structure/observation.py)
  holds the selected source rows. A `SourceRow` addresses an observation
  slot O, not a file record R. Retain the [binding result](#which-record-supplied-this-atom)
  for each field, including unresolved matches, and the basis of each
  initial carried value. Retain access to the normalized group and its
  coverage for duplicate checks. Keep exact declarations for range
  and sign checks. Share the normalized [matching constraints](#support-under-uncertain-correspondence)
  across affected slots, including constraints from unselected atoms.
  Raw file text stays at ingress.
- The structure owns a tuple indexed by **current** atom slot. Each
  entry refers to an unchanged source row or specifies the evidence
  for that atom. All entries share the structure's constitution and
  its observation, if present.

```python
from dataclasses import dataclass
from typing import Literal

from protrepair.geometry import Vec3


@dataclass(frozen=True, slots=True)
class SourceRow:
    ordinal: int


@dataclass(frozen=True, slots=True)
class Gap:
    reason: str


@dataclass(frozen=True, slots=True)
class FieldBinding:
    match: SourceRow | Literal["no_site"] | Gap
    origin: Literal["source", "unverified", "unspecified"]


@dataclass(frozen=True, slots=True)
class SourcePose:
    row: SourceRow
    motion: Literal["identity"] | tuple[Vec3, Vec3, Vec3, Vec3] = "identity"


@dataclass(frozen=True, slots=True)
class Computed:
    operation: str


@dataclass(frozen=True, slots=True)
class AtomEvidence:
    occupancy: FieldBinding
    b_factor: FieldBinding
    altloc: FieldBinding
    position_basis: SourcePose | Computed | Gap
    creation: Literal["local", "unknown"]


EvidenceRows = tuple[SourceRow | AtomEvidence, ...]
```

The observation issues one private `SourceRow` handle per row. It can
identify the observed position even when the source occupancy is in
dispute. Unlike an `AtomIndex`, it cannot index a geometry tuple.
Handles from different tables can compare equal by ordinal. Before
comparing, deduplicating or remapping references, the aggregate checks
the type, the bounds and
`table.handles[row.ordinal] is row`. Apply that check inside fields and
poses too. It establishes table membership. The operation must still
establish which facts apply to this atom.

Build the evidence and geometry together. Check the proposed edits
against the parent before choosing the compact representation:

- Resolve a matched field through the source table. Use `"source"` only
  for a present, applicable declaration and its normalized value.
  Retain a supplied value of uncertain origin as `"unverified"`.
  Use `"unspecified"` for no carried value. In particular,
  `altloc=None` can carry an explicit absence of a label (PDB blank or
  mmCIF `.`, `Present(None)` with origin `"source"`) or no value at all
  (for example, mmCIF `?`). Read the binding to tell them apart.
  If the current atom matches O, keep `SourceRow(o)` even when the
  records for O conflict or cannot be bound. Use `Gap` when the match
  to O itself is unresolved, and `"no_site"` for a known lack of a
  source site.
  No lasting modeling rule applies here.
- Only `SourcePose` can supply a source frame for H placement. Start
  with `"identity"`. Compose known rigid motions in order, using three
  rotation rows and a translation in the
  [rigid fit](../../src/protrepair/geometry/rigid.py) convention. Before
  compacting a source pose, normalize an exact identity rotation with
  zero translation to `"identity"`. Use `Computed` for a fit, including
  a refit at identical XYZ. Moving the fitted atoms together preserves
  that basis. Use `Gap` if the derivation cannot be established.
- Store just the handle if and only if all three bindings match that
  row's initial bindings, the pose is that row in its original frame
  and there is no local creation credit. Use the same rule after every
  merge so equivalent encodings cannot change
  [retry decisions](../../src/protrepair/workflow/planning/action/attempt.py).
  Never infer this form from the coordinates or scalar values alone.

The stored motion relates frames for [source H placement](#follow-the-hydrogens-actual-dependencies).
It cannot reproduce the rounding of earlier steps. To establish shared
motion since a particular snapshot, follow the [edits](#coordinate-changes)
of all operands, including computed atoms. Equal operation names or
transform values alone cannot rule out an intervening placement.

### When source rows change

The operation accounts for two different maps. Atom correspondence
relates current occurrences. A source projection relates rows of two
observations. Neither map supplies the other.

| Operation | Effect on source references |
| --- | --- |
| Delete a current atom only | An atom that shifts from slot 8 to 7 still points to source row 12 if that was its source. |
| [Filter the observation](../../src/protrepair/io/zero_occupancy.py), including a deferred side-chain omission after backbone repair | Build the new table from the **original** retained rows. Use the same retained indices to map old handles to new ones. If row 12 becomes 10, rebind every surviving reference to it, including field matches and transported poses. Preserve any computed backbone pose. |
| Restore [ligand facets](../../src/protrepair/structure/aggregate.py) or merge a region | Bind contributions to the full parent. Reuse handles only from the same table or through a checked projection. Equal names, row numbers or values in another observation do not suffice. |

Build the projection from the filter's retained sequence. If it keeps
rows `[0, 2, 3]`, new row 1 must come from old row 2. A one-to-one map
that swaps 2 and 3 still fails. Check both table bindings and reject
missing, duplicate or misassigned rows before publishing the observation
and structure together. Omission records cannot supply replacement fields.

Filtering leaves the original matching constraints intact. For a
comparison across snapshots of one read, trace all operands back to
their original slots. In **each** [view](#support-under-uncertain-correspondence)
use the same record for a slot on both sides. Its declaration might
be zero or positive, but it cannot change sign on filtering. This
also applies if an addition independently establishes a field match
to that slot. Neither a reused name nor an equal ordinal in a new
read establishes the match.

If the observation becomes unavailable, invalidate only claims that
need it. Replace lost row matches and source poses with `Gap`. An
explicitly blank altloc becomes `"unverified"` like any other carried
source value. An unspecified altloc stays `"unspecified"`, even though
both read as `None`. Keep independent computed poses, known absence of a
source site and creation evidence for continuing occurrences.
Reconstructing an observation from current coordinates cannot certify
original tokens. Keep facts about absent sites and residue chemistry in
[provenance](../../src/protrepair/structure/provenance.py).

### Building a snapshot

Use one checked constructor inside the [aggregate](../../src/protrepair/structure/aggregate.py).
Account for every current slot, including ligands and waters.

| Entry point | How to build the rows |
| --- | --- |
| Fresh file read | Use the selected observation slots and their declarations. Issue the handles once. A source position can be known even if the occupancy record is disputed. |
| Independent payload | Keep supplied values as unverified. A bare `altloc=None` cannot establish an explicit blank. Use gaps for unknown source matches and pose bases. A provenance object alone proves neither correspondence nor local creation. |
| Edit of a known parent | Use the actual contributions and any [source projection](#when-source-rows-change). Copy continuing fields by occurrence. Resolve each [applicable claim](#occupancy-b-factor-and-altloc) for an addition. Derive the pose basis and creation credit separately. |

**Fresh read.** Keep the [numeric checks](../ingress-policy.md#numeric-atom-values)
and variant selection on their current inputs. Decide what to carry
after selection, before reducing the record alternatives to a single
field status. In the [mmCIF NZ fixture](../../tests/unit/test_zero_occupancy_ingress.py),
duplicate the NZ row with a different serial to try the last two cases.
Gemmi supplies a selection score of 1.0 in every case. Only the
first and last cases below carry that number into the structure.

| Possible occupancy declarations | Record evidence | Carried occupancy |
| --- | --- | --- |
| `1` | Present | Source 1.0 |
| `?`, `.` or a missing column, tested separately | Unknown, inapplicable or missing, respectively | Unspecified |
| `?` and `.` | Conflicting reasons for absence | Unspecified |
| `?` and `1` | Conflict about whether a number was present | Unverified 1.0 |

[Ingress](../../src/protrepair/io/atom_declarations.py) discards an occupancy
default only when **every** [admissible binding](#support-under-uncertain-correspondence)
establishes that the parser supplied it. The pair `?` and `.` meets
that condition. The pair `?` and `1` does not, nor does an unbound
group. Check each field separately: `.` in the altloc column explicitly
declares no label.

A rename preserves the selected atom's fields. The original declaration
table still identifies the full duplicate group.
For example, the [ILE test](../../tests/unit/test_completion_positions.py)
renames CD to CD1. Changing the discarded record's occupancy changes
the group but leaves the selected CD's fields alone. A new atom with
no applicable source carries three unspecified fields.

**Workflow edit.** Keep construction and selection checks in order:

1. The materializer takes the full parent and its contributions. It
   identifies copies and placements before reducing the update to
   [coordinate differences](../../src/protrepair/structure/snapshot.py).
2. The aggregate builds the candidate. It checks slot alignment,
   handle ownership, unique claims and field origins together. It
   retains the current rows, not a chain of parent structures.
3. The operation [checks the candidate and contributions](#bind-once-on-the-full-parent)
   against its original selection and write permissions. An omitted
   placement can leave a perfectly consistent candidate. It still
   fails binding. Keep the parent on failure. Never retry the edit as
   an independent import.

If a patch fits CG at its old XYZ and copies CA, CG becomes computed
and CA keeps its basis. If an external caller supplies replacement
coordinates without a derivation, use a gap for those positions.
Preserve the basis of slots the operation copies by construction.

### The edit account

Consider two repairs that add CB to cysteine. Both try fitting SG.
One discards the fit and copies SG from the parent. The other uses
the fit, which happens to reproduce the old coordinates. Only the
second needs permission to place SG. The solver's movable set and the
final coordinate differences are identical in both repairs.

Keep one ordered sequence of **selected batches** for the life of a
trial. Within a batch all edits apply to the same full snapshot A
and produce B. A selector can also read a competing pose to compare
alternatives. A later batch may write the same atom again. A single
map of final writes would lose the first placement. A log of every
solver pose would include alternatives that never contributed.

```text
Trial       = { scope: EditScope, current: Snapshot, prefix: Prefix }
Prefix      = { root: PathRef, batches: Sequence Batch }
Proposal    = { base: Trial, result: Snapshot, phase: Phase,
                selected: Sequence SelectedWrite, contributions: Sequence Unit,
                unresolved: Sequence Unresolved }
SelectedWrite = { targets: NonemptySet Target, choice: AtomEdit | ChemicalEdit }
EditAccount = { prefix: Prefix, outcomes: (t in scope.targets) -> Outcome }
Outcome     = Supplied | AlreadyMet(evidence) | Incomplete(nonempty causes)
Batch       = { exit: PathRef, phase: Phase, units: Sequence Unit,
                unresolved: Sequence Unresolved, permissions: WriteKey -> Permission }
Unit        = { targets: NonemptySet Target, atoms: Sequence AtomEdit,
                chemistry: Sequence ChemicalEdit }
AtomEdit    = Continue(old, new, PoseEdit) | Remove(old, reason)
            | Add(new, element, Place, fields, creation)
PoseEdit    = Keep | Transport(group: RigidGroup, position: Vec3) | Place(position, basis)
RigidGroup  = { operands: NonemptySequence old, motion: RigidMap }
ChemicalEdit = { key: ChemicalKey, before: Absent | Present(value),
                 after: Absent | Present(value), decision: ChemicalDecision }
Unresolved  = { old: Set AtomRef, new: Set AtomRef, cause: MatchGap }
WriteKey    = (unit index, atom or chemical edit index, change kind) within this batch
Permission  = Covered(grant) | Denied(reason) | Undetermined(gap)
```

- **Trial.** Start at S with an empty prefix. Each successful `bind`
  extends that prefix and sets `current` to B. The binder issues a
  fresh operation-local `PathRef` at the root and at each batch exit.
  Each exit reference identifies its root as well as the unique exit.
  The last exit identifies the prefix, or the root for an empty one.
  Alternatives share these references only up to the fork. Equal batch
  counts or snapshots cannot identify a path. `finish` keeps this prefix
  and takes T from `current`. A path reference alone retains no snapshots.
  During comparison a snapshot pairs a live structure with proposed
  fields and evidence. The same live structure can represent both SG results.
- **Proposal.** Bind to the exact trial prefix the selected edits act on.
  A scoring context need not be the parent of those edits.
  The `selected` entries express the choices **before** the merge
  in the full structure's addresses. Compare them with the
  materializer's contributions and actual result. Reconstructing the
  selection from those contributions would make a missing write
  invisible. Drop this temporary input after checking the batch.
- **Batch.** The operation identifies the phase, such as heavy placement,
  microstate application, fixed H placement or group orientation.
  The position in the sequence distinguishes repeated phases. Check
  contributions for collisions **before** constructing sets or maps.
  The sequence preserves multiplicity. Read slot order from the
  snapshot, not from the order of writes.
- **Unit.** Group [edits that stand together](#which-changes-stand-together).
  Cite the targets in U that justify them. If a later batch depends on
  that group, withdrawing it requires [replay](#what-survives-a-change-of-scope),
  not deletion of a row from the sequence.
- **Atom edits.** `old` addresses A and `new` addresses B. A rename
  needs the decision establishing the continuing role. Each transported
  atom refers to a shared group in this batch. An addition gives
  the element including isotope, [position basis](#coordinate-changes),
  [three carried fields](#occupancy-b-factor-and-altloc) with their
  bindings, and creation evidence. Continuing atoms follow the
  [carry rules](#what-each-match-carries).
- **Chemical edits.** Use the chemistry owner's typed values for that
  key. Record an inserted or deleted fact separately from a present
  fact with an unspecified value, such as an atom's unknown charge.
  Use A's addresses for the old endpoints and B's for the new ones.
  Include the decision authorizing a role change. An H inventory
  change refers to the same atom edits, not a second list of writes.
- **Unresolved.** Reserve the possible sites on each side, at least
  one in total. A known edit with an unknown occupancy still has an
  atom edit. Only a gap in correspondence goes here.
- **Permissions.** For each actual write, key the check by its unit,
  edit and change kind. A rename with a refit needs both permissions.
  An addition includes its initial placement. A plain copy needs no
  grant. Apply the [edit policy](#operation-and-scope) to the exact
  occurrences while A and B are available. `Covered` cites the resolved
  grant with all write preconditions met. No applicable grant means
  denial. Missing evidence for an applicable precondition leaves a gap.
  Check product requirements on their specified subjects later.
  Keep the cause of a denial or gap even if a later edit would erase
  its effect.

#### Capture the selected writes

Have the operation pass the selected edits to assembly. During the
comparison, feed the same selection to the legacy merge and the edit
recorder. Capture each alternative before a patch or slot delta loses
the distinction. Bind each batch as soon as B exists, before the next
batch reads it. Keep competing alternatives in separate trials.

| Selection point | What the operation must retain |
| --- | --- |
| [Heavy placement](../../src/protrepair/transformer/completion/heavy/placement.py) | Use the unpruned residue even when the H-free path skips the merge. For a retained [fragment alignment](../../src/protrepair/transformer/completion/heavy/orphan_fragments.py), capture the transform, ordered operands and selected positions together. A separately refitted SG gets `Place`. |
| [Fixed H](../../src/protrepair/transformer/completion/hydrogen/core.py) and [microstate assembly](../../src/protrepair/transformer/polymer_microstate.py) | Record which supplied, restored or generated position survives the merge. Bind it to the chosen isotope and parent before comparing payloads. A temporary H-free view contributes no removal. An actual protonation change includes the H inventory, charge, bond orders and choice together. |
| [Capped refinement](../../src/protrepair/transformer/continuous/peptide_caps.py) and [bonded repair](../../src/protrepair/workflow/actions/bonded_geometry.py) | Lift the selected writes through the region's parent mapping before filtering by XYZ change. Exclude calculation-only caps. Check the lifted writes against the full parent, including protected atoms. |

For `Transport`, take the positions directly from the rigid operation
on A, before the merge. Bind each output to its input occurrence in
the actual evaluation order. Require one output per operand and exactly
those operands in the group's edits. Without this link, the comparison
cannot establish transport. Do not infer it from a fit to B.

#### Alternative turns from one parent

When a selector revises a choice among alternatives computed on A,
bind each complete selection as a child of A. When it actually moves
the result B, bind the new edit on B. The operands used to generate
the coordinates decide which happened.

For [H orientation](../../src/protrepair/transformer/completion/hydrogen/group_orientation.py),
let P2 be the trial after the H additions. Keep the coordinates live
while choosing turns:

```text
TurnRef     = (P2 path, ordered H refs, parent, anchor, signed angle in degrees)
Turn[P2]    = { ref: TurnRef, group: RigidGroup, positions: one Vec3 per operand in order }
Fit[P2]     = { first: NonemptySequence Turn[P2], contact: Cleared }
Round[fit]  = { replacements: NonemptySequence Turn[P2], candidate: Cleared }
Cleared     = checkpoint with result Proceed for this selection's pre-ranking checks
```

1. Key a group by its H occurrences on P2. Check the unique parent,
   axis and ordered H identities there. Reject duplicate or overlapping
   groups before indexing. Bind the first clear turns on P2 and check
   the contact fit C, including the water comparison. Without a turn,
   check P2 and skip ranking. If C fails, there is no fit to rank against.
2. If ranking is disabled, keep C. Otherwise score each group's
   options in C's pocket, starting with its first turn. All options use
   the same ordered operands on P2. Propose at most one replacement
   per group.
3. If no replacements remain, keep C. Otherwise screen them together.
   Two turns can each clear the other's first turn yet clash with each
   other. The current search drops every turn in a conflicting pair
   and repeats this step. Record the [joint screen](#feedback-to-search)
   on P2 before assembly. A rejected combination has no Q.
   For a clear combination, bind the replacements and every unchanged
   first turn on P2 as a sibling Q of C. Check Q's own permissions and
   contacts. Only `Proceed` on Q opens a confirmation round. If Q
   fails its checks, C remains available.
4. Compare each replacement with its first turn in **Q's** pocket.
   A score in C cannot confirm Q. Finish the round in that pocket
   before withdrawing any replacements. If all are confirmed, keep
   Q. Otherwise repeat step 3 with just the survivors. Each withdrawal
   strictly reduces the set. Even an unchanged group needs a fresh
   comparison in the new pocket.

These checkpoints establish eligibility for comparison. They require
no energy result and confer no permission to publish the selected pose.

Record the scoring outcome before the turn policy chooses a provisional
turn. Preference among admitted products comes later.

```text
TurnComparison = { clearedBy: checkpoint attempt, use: Propose | Confirm(proposal attempt),
                   options: NonemptySequence TurnRef, profile: ScoringProfile,
                   scoring: Scoring, rule: TurnPolicy, decision: TurnDecision }
Scoring        = OnlyOption | Measured(one finite energy per option, in order)
               | Unavailable(cause) | Failed(error) | Stopped(reason)
TurnDecision   = Pick(option index) | NoDecision(InterruptedAt)
```

Bind each reference when generating the turn on P2. For the current
grid, record the signed angle about the axis from parent to anchor.
Check the operands and the actual output of that rotation before
releasing the positions. The angle identifies the choice, not its
rounded XYZ. Keep the scorer's input order. Swapping two tied turns
can preserve both the energy vector and the winning index while
selecting a different pose.

The attempt's path identifies the pocket. Cite the `Proceed` that
opened this comparison on C or Q. A path can have several checks.
Confirmation compares the first turn and the replacement from the
cited proposal, in that order. Require that replacement on Q.
A singleton proposal uses `OnlyOption`: no scorer ran.

For the [local model](../../src/protrepair/transformer/continuous/pose_energy.py),
compare MMFF94s energies in kcal/mol only within one call. Pair each
energy with the input turn at that index. A partial or nonfinite
vector cannot rank the options. Record an unmet prerequisite reported
without a call as `Unavailable`. If the scorer raises, keep the error.

The current rule takes the first index satisfying
`energies[i] <= min(energies) + 1e-5`. Preserve that arithmetic:
subtracting first can change the decision at the boundary. On
`RefinementError` or `RdkitUnavailableError`, the current fallback picks
the first turn. Keep the failure alongside that pick. If no choice was
made, cite the scoring call or the later interruption in
[feedback](#feedback-to-search). A stop before the comparison starts
is a search stop, with no score or pick.

The [current merge](../../src/protrepair/transformer/completion/hydrogen/group_orientation.py)
patches C with just the replacements. During comparison, check those
patch contributions against the replacements before combining them
with the verified, untouched contributions of C. Check the full
result against the independent selection on P2. This shortcut requires
disjoint coordinate-only groups from the exact same prefix, with no
other edits. A missing write cannot pass by matching XYZ. Never infer
a second rotation from C to Q or copy C's checkpoint to Q.

#### Bind once on the full parent

1. **Collect writes.** Require `proposal.base` to be this immutable
   trial with its exact current snapshot A and bindings. A shared
   anchor can have many readers. Each old atom, new atom and chemical
   fact has at most one writer on its respective side. Check before
   building dictionaries. If two proposals write the same fact, the
   owner must supply a joint decision or try them separately. Equal
   values do not settle ownership.
2. **Complete the correspondence.** Check every selected output before
   taking any implicit copies. For example, the heavy selector knows
   which of its target atoms the chosen proposal supplied. Require an
   edit of the selected kind for each. A patch can include anchors as
   well as fitted atoms. Omitting a selected refit or recording it as
   `Keep` fails this check even if XYZ agrees.

   Resolve old and new addresses separately. Reserve both sides of
   each `Unresolved` group. Keep groups disjoint from one another and
   from the resolved edits. After removing all claims and reservations,
   the remaining address sets must agree. Include identity pairs only
   where assembly copies the remaining sites by construction. Check the
   [role and attachment rules](#atom-correspondence) on B, including
   neighbors affected by a chemical edit. A rename cannot displace
   an implicit copy. A final payload alone cannot establish these
   copies, even at identical XYZ.
3. **Check the step.** Derive expected identities, positions and
   evidence from A and the edits. Check each resolved result against B,
   including the implicit copies. For transported atoms compare B
   directly with the selected XYZ. Reapplying a composed transform
   could reject a faithful copy or miss a changed coordinate.
   Record [field differences](#migration-order)
   separately during comparison. Map edges through the continuing
   pairs, then apply the declared chemical changes. Compare the full
   topology, including cross-region edges, bond metadata and formal
   charges. Check the resulting provenance and sequence blueprint.
   A [name-based remap](../../src/protrepair/structure/topology.py)
   alone would reconnect an old bond to a replacement at the same
   address. Account for the old edge and any new edge separately.
4. **Bind the batch.** Duplicate claims, an unexplained
   inventory change or a result contradicting the selected writes
   fail binding. Report the affected facts. If the selection itself
   leaves a correspondence uncertain, keep the affected sites and
   cause in the account. Transfer no evidence across that gap. Mark
   dependent checks, including incident bond comparisons, unresolved.
   If the producer cannot bound the gap, leave the comparison unavailable.
   A complete account can still describe an unauthorized write.
   Record permission separately. A denied write disqualifies the trial;
   missing proof withholds the dependent edit. Neither can become
   authorized by rolling forward.

Use temporary indices for the batch. Scan A and B once for coverage
and remapping. Keep untouched pairs implicit. Freeze only the selected
changes and their checks. A batch must not retain the proposal or its
base trial: doing so would keep every intermediate structure alive.

#### Carry matches between steps

The operation's input matches describe I to S. Start with identity on I.
Keep only exceptions to identity: renamed pairs, known breaks on
either side and gaps. Look up an atom present on the specified side:

    follow(side, ref) -> Paired(other_ref) | Break | Gap(reason)

For an input atom, follow I to S and then each batch in order.
For a parent atom, start at S instead. For a lookup from T, reverse
the order and direction. Only `Paired` proceeds to
the next lookup. Stop at the first break or gap. For example, replacing
H with a new H at the same address records a break on **both** sides.
Changing its position records none. A new run starts its own identity
map, even if it inherits an older observation.

For an `Introduced` selector, trace back **only to S**. Inspect the
batch at the first break. The selected `Add` and its output address
identify the occurrence within this trial. Reaching S means the atom
was already present, even if locally generated. A gap proves neither case.
A removal followed by a new addition cannot revive the earlier claim.
An addition followed by removal has no final atom. Both writes still
need permission.

Compose the matches, not the permissions or verdicts. Check
[common motion and numerical readings](#coordinate-changes) separately.
After selection, carry I-to-T matches and the accepted snapshot's
evidence into the next operation. Discard private batches after their
last check or report. The structure needs no history of steps or
intermediate snapshots.

#### Finish the trial

Keep I, S and the current snapshot. Hold an intermediate snapshot only
while a check, a competing alternative or a later calculation needs it.
For example, [H completion](../../src/protrepair/transformer/completion/hydrogen/repair.py)
can have these boundaries:

| Point | What becomes known | What can use it |
| --- | --- | --- |
| S | Unpruned input, including supplied isotopes | Scope, original attachments and the outer water comparison |
| P1 after heavy and terminal preparation | The scaffold on which H placement starts | H placement and its own water baseline |
| P2 after the H additions | Which H occurrences this pass actually generated | [Group orientation](../../src/protrepair/transformer/completion/hydrogen/group_orientation.py), subject to its own restrictions |
| P3 after orientation | The selected [orientation](#alternative-turns-from-one-parent), possibly unchanged from P2 | H product checks against P1 and I before any refinement |
| T after any later edits | The proposed return value | Final checks against S and I, including contacts after cleanup |

The points can span several batches or coincide. A methyl H that
clashes at P2 can clear the water at P3. The operation records the
three additions and the selected turn. The endpoint comparison sees
three new atoms at their final positions. It must neither reject the
candidate for the provisional clash nor count its removal as an
improvement over S.

If the water check from P1 to P3 fails, record the failure **on the
attempted path** before discarding the H edits. The scaffold at P1
can still stand if the heavy repair is independent and partial results
are allowed. Close that prefix separately, with the affected H target
`Incomplete` citing the failed attempt. Check the surviving product
against S and I. Comparing P1 with itself cannot recover the H failure.
If retaining the scaffold requires a different target set, restart
[from S](#what-survives-a-change-of-scope) under the new scope.

For a turn, follow each H back to the selected addition in the H
pass. Check how the position was supplied, the input inventories and
the actual parent, isotope and bonds at the turn. In particular, the
[current H pass](../../src/protrepair/transformer/completion/hydrogen/core.py)
excludes names present on its entry scaffold or the supplied pre-repair
structure. Neither `creation = local` nor an absent name alone grants
motion. If a later batch replaces one H, the old group's checks cannot
certify the replacement.

`finish` closes the selected sequence with one outcome per target in U.
`Supplied` requires the selected units to supply the intended change
in T. `AlreadyMet` cites evidence that no edit was needed.
`Incomplete` records what prevented completion, distinguishing a target
never reached from a failed attempt. It can coexist with useful edits
but cannot waive a required check on them.
Derive the contributions from each unit's targets. A target outside
U has no slot. Missing an outcome **inside** U leaves
the trial unfinished. None of these outcomes establishes goal coverage.

Check the whole chemical unit, including dependencies across batches.
Withholding one target cannot leave its dependent writes in the result.
An independent partial repair can still compete under the
[rollback rules](#which-changes-stand-together). An empty sequence
leaves S unchanged.

The resulting [transition](structure-validation.md#a-small-algebra-for-the-results)
is a candidate. Bind proposed repair events to the writes that produced
them. On rollback discard the abandoned suffix's edits, matches, creation
credit and success events. Keep its feedback separate from the surviving
product. Only selection publishes T, its evidence and the corresponding
repairs.

#### Feedback to search

Keep an ordered sequence for one operation. An attempt can fail
before it has a trial path.

```text
SearchFeedback = ScopeAttempt | OnTrial
ScopeAttempt  = { targets: Set Target, choices: Sequence Choice, rule: EditPolicy,
                  result: Opened(root: PathRef) | Blocked | Interrupted,
                  spent: BudgetUse }
Interrupted   = { cause: Failed(error) | Stopped(reason), observed: Set ScopeObstacle }
OnTrial       = { path: PathRef, phase: Phase,
                  choices: Sequence Choice, result: AttemptResult, spent: BudgetUse }
AttemptResult = Pruned(nonempty obstacles) | SolverEnd(SolveEnd)
              | Compared(TurnComparison) | JointScreen(Set Obstacle, Finished | Halt)
              | Checked(checkpoint rule, CheckTrace, Proceed | Stop(nonempty reasons) | InterruptedAt)
              | Assessed(admission rule, CheckTrace, Decision | InterruptedAt)
              | Failed(stage, error) | Stopped(stage, reason)
InterruptedAt = DuringWork(work index) | Between(reason) | DuringDecision(Halt)
CheckTrace    = one Evaluation projected as below
Coverage[v]   = { domain: SelectedDomain[v], enumeration: Enumeration[v],
                  applicable: Participation, assessed: Participation }
Participation = Count(nonnegative integer) | NonemptyWithoutCount | Unknown
```

Record one `ScopeAttempt` per call to `permit`, including the cost
of deciding permission. On success start the trial and record
`Opened` with its fresh root, even if search stops before solving.
An interrupted call preserves the obstacles it observed without
claiming a policy decision. Neither `Blocked` nor `Interrupted` has a
root, solver work, check slots or target outcomes. Retry from S with
a fresh permission check.

Each `OnTrial` refers to exactly one earlier `Opened` by the root of
its path. Take U from that record. Even a trial with no edits can
report checks on S. A denied write or an unmet condition during
assembly belongs to this trial.

For each [solver rejection](#which-poses-can-a-local-preparation-reopen),
`Pruned` carries the obstacles at the starting prefix. A failed proposal
also cites its base. For a checkpoint or admission, cite the path and
phase actually checked. Repeating a choice creates another attempt.

For a turn comparison, use the pocket's path and derive `choices`
from its ordered options. For `JointScreen`, cite the proposed picks
on P2 and identify each conflicting pair by its turn references.
Retain known conflicts on interruption. Only a finished screen with
no obstacles clears that combination for assembly.

Project each [evaluation](structure-validation.md#checks-on-a-candidate)
for reporting and retry before releasing the trial:

- Resolve each `After(k)` to its path reference. A water comparison
  identifies both the scaffold and the turned pose. Keep the request
  set even on early exit, including requests with no calls.
- Keep the obligations and ordered work. `DuringWork` cites a halted
  call or preparation. For a turn comparison the only call is the
  scorer. `Between` means search stopped outside a call, possibly
  before the first dispatch. `DuringDecision` requires that the rule
  started. None supplies a decision. Reserve the separate stage-level
  failure and stop cases for work without its own result record.
- Keep the cause of an unavailable answer. Project each examination
  to [coverage](structure-validation.md#coverage), findings, item
  gaps and implicated choices. Count terms against the requested
  criterion. For a tolerance question, a measured but ungraded term
  cannot count as graded. Use `Count(0)` only for a known empty set.
  A sparse search may prove a pair eligible without counting every
  pair. An empty hit list alone cannot establish eligibility or emptiness.
  When comparing like terms retain their matched keys; equal counts
  cannot establish that the same bonds survived.

Use positions in this operation's feedback sequence and within each
evaluation to cite attempts and calls. A path alone cannot distinguish
retries. Keep references and error details without retaining trials,
tracebacks or unused pose grids. An `Incomplete` cause can cite a failed
comparison. This summary cannot certify another candidate.

Search policy uses the choices implicated by screens, failed assemblies
and checks together. A solver can fail after offering a pose. Preserve
the error alongside the results already obtained. Accumulate witnesses,
gaps and choice sets as events arrive instead of retaining a grid of
rejected positions.

Charge work as it runs. Each `spent` reports only new costs. Count the
solver's work once at `SolverEnd`, including work on unused offers.
A `Pruned` entry for that work adds no cost. Charge each `JointScreen`
even if search stops before assembly. Count a shared prefix
once and each actual replay separately. Rollback refunds nothing.
The [planner's attempt](structure-validation.md#which-equality-does-the-caller-need)
concerns the action as a whole, not each internal turn.

### What does a reader need at the point of use?

Compare **one question at one invocation**. A changed decision can
leave both the reported fields and the final structure unchanged.
Start by specifying [what the coordinates must establish](#what-can-a-position-establish).

**Same field, different evidence.** Take the ATOM rows for A:6-10 in
[1AHO](../../tests/fixtures/pdb/1aho.pdb). Keep only N, CA, C, O, CB,
HB2 and HB3 at ASP A:8. Vary just the occupancy of HB3. Both PDB
`0.00` and `1e-60` yield a carried occupancy of 0.0. The no-CONECT text
and atom correspondence agree, but the declarations differ.

Request local UFF refinement of A:8. Look for `HYDROGEN_REPOSITIONED`
from [preparation](../../src/protrepair/transformer/refinement/branch_preparation.py),
since the subsequent FF step can move HB3 independently. For mmCIF,
convert the excerpt with Gemmi before setting `_atom_site.occupancy`.
These are reader controls, including deliberately malformed input.

| Input occupancy | Numeric value | Preparation moved HB3 | Explicit source zero |
| --- | --- | --- | --- |
| PDB `0.00` or mmCIF `0` | 0 | Yes | Yes |
| PDB or mmCIF `1e-60` | 0 | Yes | No, positive |
| PDB blank or `0.bad` | 0 | Yes | Missing or invalid, respectively |
| mmCIF `?` or `.` | 1 | No | Unknown or inapplicable, respectively |
| PDB or mmCIF `0.43` | 0.43 | No | No, positive |

For the [proposed exception](#which-poses-can-a-local-preparation-reopen),
read the declaration in the atom's own table. A `Place` at identical
XYZ keeps that declaration but loses the source position. Even an
explicit zero then grants neither exclusion nor permission to move.

**Contact comparison and motion.** In the same PDB excerpt, put HB3
at `(6.958, -2.733, -1.404)` angstrom. Its clash with A:8 N disappears
from the preparation baseline for all four tokens read as numeric
zero: the current mask is the set of H selected for repositioning.

For a separate control, restore the original HB3 coordinates, set its
occupancy to zero and retain HA at `(6.400, -3.350, 0.060)` with zero
occupancy. Restoring CG changes the frame of HB3, not HA. Preparation
moves HB3 alone. A:8 HA and A:7 O have the same 1.339 angstrom overlap
before and after assembly. Excluding HA only from the baseline makes
[the comparison](../../src/protrepair/transformer/refinement/acceptance.py)
report a new clash. Keeping the pair on both sides or excluding it
on both avoids that false change, but only the former reports the
overlap. Compare eligibility on each pose and record any change in
coverage separately from a change in overlap.

**Row-order failure before the fix.** The following comparisons through
the UFF replay describe the former first-row rule. The
[current workflow](#migration-order) checks fitted positions directly.

Repeat the ASP test with the original XYZ, zero occupancy on HB3 and backbone
O, and all target B factors set to 10. Repeat at GLU A:32 using A:30-34
and the same seven atom names at A:32. In each pair, move just the O
record to the front of its residue. The candidate heavy positions
match exactly. With N first, both branches survive and UFF runs. With
O first, both products lack CG and neither run records a UFF execution.
Setting O occupancy to 0.43 restores both branches in either order.

The [ordered patch](../../src/protrepair/transformer/completion/shared/patch.py)
used to copy the first atom's occupancy onto every new heavy atom.
Swapping only those copied occupancies between 0 and 1 reversed both
outcomes in a diagnostic replay. Two checks read them:

1. [Branch selection](../../src/protrepair/transformer/completion/heavy/branch_motion.py)
   requires positive occupancy on the new atoms. Letting this check alone
   see 1 on the O-first inputs admitted the seeds but saved neither branch.
2. [H-frame validation](../../src/protrepair/transformer/completion/shared/peptide_attachment.py)
   reported an incompatible HB2-CB-CG angle when CG carried zero,
   before measuring that angle. On the same coordinates the angle test
   passed for all five ASP trials and the four GLU alternatives. The
   initial GLU angle was 9.95 degrees against a 109.47 degree reference.
   Letting the frame check use the fitted CG as well kept that
   failure and restored both branches. CG still carried zero in both
   products.

Repeat with HB3 occupancy 1. Now both H atoms stay fixed during
preparation. With O first, [ordinary completion](../../src/protrepair/transformer/completion/heavy/placement.py)
also loses CG at both sites. In the replay, give just the
[turn generator](../../src/protrepair/transformer/completion/heavy/hydrogen_fit.py)
positive branch occupancies and restore the copied values on each
returned turn. Independently let the frame check test the fitted CG:

| Generator sees positive values | Frame check tests CG | Result at both sites |
| --- | --- | --- |
| No | Either | No turns offered |
| Yes | No | Turns offered, all rejected |
| Yes | Yes | CG restored with occupancy zero; UFF runs |

At ASP the first seed fails the HB3 angle. The original refusal
names HB2. At GLU the refusal names HB2 either way. Comparing just
the messages would miss the change in what was checked.

**Reselect without changing the numbers.** Run [preparation](#migration-order)
from each row order above with HB3 set to `0.00`, `1.00`, `1e-60`,
blank or `0.bad`. These are 20 variations of two sites, including
malformed controls. Each row below starts from those same inputs.
Count a restored CG by whether it survived preparation. The next two
columns split that count by whether preparation moved HB3.

| Reads changed | CG restored | HB3 moved | HB3 fixed |
| --- | ---: | ---: | ---: |
| Neither | 10 | 8 | 2 |
| Require explicit source zero | 4 | 2 | 2 |
| Use fitted heavy positions | 20 | 16 | 4 |
| Both | 8 | 4 | 4 |

With both changes, the [fixed and joint fits](../../tests/unit/test_completion_positions.py)
restored CG in either row order for `1.00` and `0.00`, respectively.
CG remained missing in the other 12 inputs. HB3 had no permission to
move, and the fixed-H fitter still required a positive numeric occupancy. In the
mmCIF version, it used a reader-supplied 1 for `?` and `.` but rejected
`1e-60` converted to zero. Neither outcome establishes how much to
trust a supplied direction. These runs stop before force-field binding.

**Fixed positions and observed directions.** Repeat the last row with
the direction restricted to observed pairs. HB2 and CB have explicit positive occupancies,
so their direction can guide a turn even when HB3 has a blank or malformed
field. Both fixed H positions still limit the allowed angles. Preparation
restored CG in all 20 PDB inputs. It moved HB3 only in the four with
explicit zero.

For mmCIF, start CB, HB2 and HB3 at `1`. At each site in each row order,
vary HB3 alone over `0`, `0.43`, `1e-20`, `1e-60`, `?` and `.`; vary CB alone
over `?` and `1e-60`; then try (HB2, HB3) pairs `(?, .)`, `(?, 0)`,
`(1e-60, 0)` and `(?, 1)`. Both rules restored CG in 36 of 48 inputs,
but they disagreed on 24. Requiring observed directions gained 12
restorations where a positive declaration rounded to zero and lost 12
where reader defaults had supplied a direction. Swapping the row order
preserved atom names and positions at the target site under each rule.
These two sites distinguish the rules without establishing a confidence
threshold for small occupancies.

**Recheck before moving anything.** For each of the 20 PDB and 48 mmCIF
inputs, use fitted heavy positions and require explicit zero. Run once
with observed directions enabled and once without. Of 136 preparations,
100 restored CG and supplied an H frame. The other 36 had no such frame
to check. On the 100 unchanged products, the former frame check refused
62. Binding the check with the same reads as preparation refused none.
Putting CG on the CB-HB2 ray still failed the
[angle check](../../tests/unit/test_completion_positions.py). This
comparison ends before force-field execution.

**UFF execution and acceptance differ.** In a separate replay, run the
whole local refinement stage for both sites with HB3 occupancy 0 and 1.
With O first, changing the generator and preparation frame reads as above
let UFF run in all four cases. None of the four runs accepted a move.
In each run, three candidates reached the
[bound H-frame check](../../src/protrepair/transformer/refinement/acceptance.py).
It rejected all three at HB2-CB-CG even though the measured angles fit.

Let that check also use the fitted heavy atoms of the missing branch,
without changing their stored occupancies or the permitted moves.
All four O-first runs then accepted half the UFF displacement, as did
their unmodified N-first controls. The largest distance between matching
final positions was below 3.2e-12 angstrom in this replay. This comparison
isolates the repeated occupancy test on these fits. It does not establish
that every fitted position is usable.

The [angle predicate](../../src/protrepair/transformer/completion/shared/peptide_attachment.py)
also returns false for a missing reference or a zero-length arm. To
distinguish the three outcomes, keep the operands, measurement and
grade until the caller decides whether to try another pose. A missing
reference cannot be recovered by turning CG.

**Same structure, different obstacles.** In the
[rebuilt THR A:9 example](../../tests/workflow/test_zero_backbone_rebuild.py),
hold the refitted HA and all other positions fixed. Ask which H atoms
are stationary for the rotor. Target just this residue in the current
H pass. Each run selects the same six fixed-template H identities
and parents.

| Backbone binding | Rebuild existing H | HA reaches the rotor as an obstacle |
| --- | --- | --- |
| Absent | No | Yes |
| Active, fit still valid | No | Yes |
| Active, fit still valid | Yes | No |
| Active, fit invalidated by a changed CA | No | No |

Leaving the run does not turn HA back into a placeholder. In the two
runs with a valid fit, `matches_chemistry` accepts the same preparation
for identity selection. Only one run keeps HA fixed.

Read the [stationary positions](../../src/protrepair/transformer/completion/hydrogen/stationary.py)
after both microstate passes and after staging the fixed-template patches
on every target chain, before scoring any rotor.
At that point:

- Match the H placements settled in **this call** to the current
  occurrences. A new call must establish its own placements.
- Recheck the [backbone binding](../../src/protrepair/structure/backbone_availability.py)
  on this branch. Check attached H across chains, whether or not the
  residue has a backbone repair record.
- Exclude each H that a successful patch removes or repositions.
  If placement fails, the retained H can still constrain a rotor on
  another chain.

Compare contributing occurrences before discarding their names, then
the ordered positions supplied to the search. Two atoms can share XYZ.
Stationarity is not an atom field.

#### Which answers can be shared?

Apply the [factorization test](structure-validation.md#when-is-a-summary-sufficient)
to each shortcut. A view is sufficient for a question if fixing the
view and the other inputs available at the read fixes the answer.
For a shared view this must hold for each reader separately. To carry
the view across a step, also check the question **after** the step.
For example, withdrawing a heavy repair can change which H atoms need
rebuilding. Recompute from the new inputs unless the view supports
that update.

| Question | Compare with a fresh read | Distinguishing cases |
| --- | --- | --- |
| What supports the [backbone fit](../../src/protrepair/transformer/completion/backbone_rebuild.py)? | Distinguish heavy anchors, H positions checked against the fit and authority to place or withhold H. | Reverse a new amide H on rebuilt N and recheck the fit. Restore D with its own occupancy after refitting its parent. The scalar cannot prove the direction. |
| Which [chemistry](../../src/protrepair/chemistry/microstate/preparation.py) applies? | Selected sites, identities and reasons for gaps under the current requests, library and bindings. | Hold XYZ fixed and change the bound protonation. |
| What does the [scoped projection](../../src/protrepair/state/structure_projection.py) report? | Derive each requested fact on the actual carrier and scope. | Move a polymer partner of a [retained ligand](../../src/protrepair/state/hydrogen_expectation.py). Agreement on polymer identity cannot certify ligand coverage. |
| Which [contacts](../../src/protrepair/diagnostics/clashes.py) count? | Usable sites, unavailable sites and reported pairs under the same domain and profile. | Invalidate a placement from another residue. Keep the tested endpoints fixed and change an acceptor or a dependent H. |
| Can the [PDB projector](../../src/protrepair/io/pdb_projection.py) patch coordinates? | Whole parser input and atom correspondence or the projection failure. Fix the profile and check every unpatched field. | Change B alone, then move a connection endpoint. A fallback to the full writer tests recovery, not reuse. |
| Does an [attempt](structure-validation.md#which-equality-does-the-caller-need) block this action? | The action's reapplication decision against the actual branch history. | Retain a refusal without an edit. Repeat with equal keyed atoms in a different slot order. |

**Retry after a refit.** Record an H completion attempt on A:8 with
HB3 at explicit zero. In the comparison, refit HB3 at the same XYZ.
The position no longer comes from the source, but the
[planner](../../src/protrepair/workflow/planning/planner.py) sees equal
structures. It blocks a second attempt and folds both records into one.
Shift HB3 by 0.01 angstrom instead and it allows the attempt and keeps
both records. This constructed edit changes only the comparison
evidence. A live `with_position` refit changes the basis in the
structure itself, so a copy and a refit no longer compare equal.

#### How to compare the reads

Locate each request within its operation, attempt, path and phase.
Keep repeated requests distinct. Bind the subject, arguments and
context at the read, respecting the original bindings of a deferred
request. Across runs, match the question, corresponding inputs and
selected edits. Ordinals alone cannot identify a call, atom or path.

Run two comparisons:

- **Interpretation.** Evaluate the live and proposed rules afresh on
  the same invocation, varying only the facts or rules under study.
  Check each against independent evidence such as the fixture's token
  and the selected pose edit. If no rule settles the proposed decision,
  report the facts and the open choice.
- **Reuse.** Compare a reused answer with a fresh evaluation that
  bypasses the shortcut under **the same interpretation**. Apply the
  [reuse rule](workflow-observations.md#the-reuse-rule). Repeat a read,
  change the binding or scope, then restore it. Record actual hits,
  fallbacks and errors. Two fresh computations cannot test a cache hit.

Keep reference work out of live caches, decisions and budgets. Check
that enabling comparison preserves the live requests and outcomes.
Use the [check record](structure-validation.md#checks-on-a-candidate) for
checks. Distinguish a returned gap, an uncalled reader, an execution
failure and a comparison that could not bind its inputs. For example,
if a restored D lacks a verified per-atom match, report the binding
failure on that path. Do not infer missing evidence for D from the
comparison's inability to track it.

At the first difference that can change what runs next, report the
affected decision. Later reads on the live path describe only that
path. To compare outcomes, restart from the last common inputs with
the same remaining budget and let each policy choose its own steps.
Without that run, leave the alternative outcome open.

### Reading a field at cutover

Start with the [snapshot](#building-a-snapshot) at the read, the
operands and the question. Combine cases only in a view
[sufficient for that question](#which-answers-can-be-shared).
For example, a count of sites without an occupancy number includes
both a site whose PDB field was blank and a new atom with no assigned
occupancy or source site. Only the first has a blank input field.

| Question | Read | Example |
| --- | --- | --- |
| What does the structure carry? | The value and its origin, or `Unspecified`. | A newly built CG with no applicable scalar claims carries no occupancy, even on the next H pass. |
| What does the evidence establish? | Evaluate the [required relation](#what-can-a-position-establish) under the current bindings, including any [joint record constraints](#support-under-uncertain-correspondence). | A fitted CG can supply a point for the HB2-CB-CG angle without supplying an observed direction. A positive declaration alone sets no threshold for using an anchor. |
| What can this consumer represent? | Resolve the requested fields on this snapshot under its profile. | A PDB writer can blank an altloc that [native export](../public-api.md#native-rdkit-export) retains. Neither changes the atom. |

Check present numbers for finiteness and range. Check the prerequisites
for a [span anchor](../../src/protrepair/transformer/completion/span_reconstruction.py),
[cap](../../src/protrepair/transformer/completion/terminal/cap_product.py)
or [retained H frame](../../src/protrepair/chemistry/retained_non_polymer/tetrahedral_hydrogen.py)
separately. Where a rule requires a positive occupancy, absence alone
cannot establish it. Where a rule needs only the fitted point, a
missing occupancy cannot stand in for a failed measurement.

The live [position queries](../../src/protrepair/structure/positions.py)
bind the current point to the input observation and the active backbone
fit. The observation keeps the sign of the declared occupancy, or the
gap in that evidence, in input slot order. A numeric edit on the current
structure does not rewrite the declaration. For example, a caller can
set C to zero and request a backbone rebuild. A reader rounding a small
positive value to zero does not make the same request.

For a retained H direction, require positive declarations and the
original positions of both H and its parent in the same frame. Compare
the recorded net motions, not object identities or distances. A held
H can still constrain an angle without supplying that direction.
When HA moves, recheck all its angles, including HA-CA-N even if only
CB was missing. The placement step selects its own fixed obstacles
after accounting for active fits, exclusions and pending writes.

For a projection, distinguish using a carried value, deriving a value
under a named rule, omitting a field and being unable to represent it.
An explicit blank is a value. Resolve dependent fields together. For
example, if a profile uses the parent's occupancy for an H, follow the
current attachment. Replacing the parent under the same name can change
the answer. Never write the result back into the snapshot. If a required
field cannot be represented, report that projection's failure to the
caller. Do not drop the atom or interpret failure as a chemical result.

Check all four paths. Internal projections also run without an output
file request.

| Path | What to check with unspecified occupancy |
| --- | --- |
| [PDB and mmCIF](../../src/protrepair/io/gemmi_writer.py) | Check tokens and omissions under each profile. Compare readback separately from the unchanged in-memory fields. |
| [No-CONECT parser input](../../src/protrepair/io/pdb_projection.py) | Compare a coordinate patch with a fresh render, including correspondence and failure. Reuse requires agreement on the resolved fields left in the text. |
| [Native RDKit export](../../src/protrepair/io/rdkit.py) | Check the numeric value and `protrepair_occupancy_known` separately. The flag describes the current structure, not a source declaration. |
| [Retained-compound inference](../../src/protrepair/chemistry/inference/retained_non_polymer_fallback.py) | Exercise its separate heavy-only PDB block with fallback enabled. With fallback disabled the block is unnecessary. |

The [output profiles](../public-api.md#structure-io) resolve missing
occupancy only while exporting. Test `None` against 0, 0.43 and 1.
For example, at ILE A:3 in [1UBQ](../../tests/unit/test_completion_positions.py)
give CG2 zero occupancy and add its three H atoms. Their occupancies
stay unset. Copying zero from CG2 into PDB would declare three additional
zeros. On re-entry without CONECT, side-chain omission would delete the
group. With the numeric output rule, omission refuses to remove the
parent of retained H. With CONECT, deleting the whole group would also
lose an explicit connection.

### Migration order

Steps 1 to 3 compare source evidence and edits outside `ProteinStructure`.
The [field and placement changes](#python-representation) already apply
in the workflow. Other comparisons remain diagnostic. For example,
a blank input field can still produce a numeric selection score. Keep
that score separate from the declaration. A comparison cannot grant
permission or suppress a retry.

1. **Bind the original declarations.** The internal
   [`read_with_atom_declarations`](../../src/protrepair/io/gemmi_ingress.py)
   returns the normal reader result and a separate
   [table](../../src/protrepair/io/atom_declarations.py) for the selected
   source atoms. Both paths use the same [first-model binding](#which-record-supplied-this-atom)
   for charge, isotope and occupancy. Only the comparison read keeps
   the table. Verify the declarations against the input records:
   agreement between the two reads cannot catch a shared binding error.

   Within a closed group of duplicate names, match the decoded charge
   and, where distinguishable, the occupancy the reader stored. Convert
   each numeric declaration to the reader's precision and account for
   each score as many times as it occurs. Rows without a numeric
   declaration can take the remaining score if there is only one.
   If this cannot account for the whole group, omit occupancy from the
   match. Never choose the nearest score. Distinct declarations that
   round to the same score remain tied on that field.

   Each declared element needs a slot with its native element within
   that group of matching scores and charges. A record without an
   element can fill any remaining slot in the group. The
   [candidate sets](#support-under-uncertain-correspondence) do not
   use B factors or coordinates to split a tie. If record and slot
   counts differ, `population.unpaired` gives both counts. Check
   `population.gaps` even for an empty table.

   The native slot follows the atom through
   [variant selection](../../src/protrepair/io/structure_ingress.py).
   Compare `population.groups` (including discarded variants),
   `before_omissions` (the selected atoms) and `rows` (the survivors).
   Checking only survivors would hide a wrong omission. A refusal can
   leave a population without a selection. Immediate and deferred
   omissions use [the same projection](../../src/protrepair/io/zero_occupancy.py)
   from the original observation. A fresh read needs its own table.

   Keep omission and sequence policy separate. For example, a null
   mmCIF model token can belong to the first parsed model and supply
   an atom's occupancy without establishing a deposited sequence path
   for the chain. Keep raw records local to ingress.
2. **Record edits before reducing them to coordinates.** Build the
   [edit account](#the-edit-account) from the selected writes. Neither
   the [ordered patch](../../src/protrepair/transformer/completion/shared/patch.py)
   nor the [numerical delta](../../src/protrepair/structure/snapshot.py)
   contains enough information to reconstruct it.

   Start at a fresh read. Bind the table to its exact observation
   and issue [source handles](#python-representation) in `rows` order.
   Carry the reader's selection into the initial snapshot. Do not
   repeat that join by name on an already edited structure. Compare
   one heavy repair and the subsequent H pass, including the intermediate
   result. Record whether these are separate workflow actions or
   [stages of one call](#finish-the-trial). The former starts the H
   operation on the accepted heavy result. For a single call, capture
   checkpoints before rollback and compare the surviving path separately.
   Every path, including direct `from_payload` construction,
   must establish a match before inheriting evidence. Without a
   record of how the structure was built, apply the
   [rules for independent inputs](#when-source-rows-change).

   Compare each carried field with its own parent at every step. A
   new CB keeps its unspecified fields on the next H pass. Flag reads
   where a differing value could affect selection. An undeclared write
   breaks the binding on that branch without changing the live result.

   [Completion tests](../../tests/unit/test_completion_positions.py)
   exercise both one-call and separate heavy and H repairs. Compare
   the surviving atoms by name, including those kept after a water
   refusal. Restoring a deleted H by name alone cannot establish
   which source fields to carry.

3. **[Check readers at the point of use](#what-does-a-reader-need-at-the-point-of-use).**
   Follow a [backbone repair](../../tests/workflow/test_zero_backbone_rebuild.py)
   through the next H pass. A fit counts as placement even when the
   coordinate stays within the write tolerance. Repeat with the same
   structure outside the repair binding.

   Compare [stationary H](../../src/protrepair/transformer/completion/hydrogen/stationary.py)
   with the directions available to the fitter. For example, two records
   for DB at THR A:7 with occupancies `1e-60` and `2e-60` both read as
   zero but both [declare positive values](#support-under-uncertain-correspondence).
   Their disagreement on the exact value does not prevent a retained
   DB from supplying a direction with a suitable parent. A blank field
   keeps the held DB as an obstacle but gives no such direction.
   Compare a [glycosidic substitution](../../tests/workflow/test_o_glycosidic_links.py)
   that removes a hydroxyl H with a failed rebuild that leaves it in
   place. Only the latter keeps that H as an obstacle.

   For [preparation](#which-poses-can-a-local-preparation-reopen), check
   the actual product before FF execution. The fixed and joint fits
   check the new heavy atoms against the template and local bonds.
   Each fitted group must connect to a retained heavy atom. The final
   H-frame check uses the actual positions, including new H attached
   alongside retained isotopes. All must still pass the geometry checks.

   - Check the source position and declaration of the particular
     isotope before the joint search. Another placeholder can bring
     the residue into scope without authorizing that isotope.
   - Require positive declarations for H and its parent in a shared
     source frame to propose an ideal direction. All held H positions
     still limit the angles. The joint fit needs support for each
     retained H it uses to construct the fourth vertex.
   - Check [seed obstacles](#compare-allocation-rules) on the provisional
     assembly V. Among available background H/D/T, exclude only source
     placeholders. An unknown declaration keeps the site in the search.
     Pins use their selected positions.

   The following [allocation comparison](#compare-allocation-rules)
   predates the field fix. The former search used copied occupancies
   for background sites. At GLU A:32, with explicit zero on HB3, the
   replay measured the first 128 grid rows with each pair set. Count
   distance terms after reach and pair filtering, before testing the
   margins. The last three rows below are fixed-batch comparisons,
   not new end-to-end searches.

   | Pair inputs | Moving to fixed, N first | Moving to fixed, O first | Moving to moving, either order |
   | --- | ---: | ---: | ---: |
   | Former search | 101 | 94 | 9 |
   | Seed | 103 | 103 | 9 |
   | Seed without prediction terms | 60 | 60 | 3 |
   | Scaffold | 60 | 60 | 3 |

   Moving O first hid HA from the former search, removing seven
   terms. Seed also included O itself. Of 65 available points in V,
   20 were absent in K, including CD, CE and NZ at A:30 and OXT at
   A:34. The last two rows matched on all 63 pairs and their cutoffs.
   All four screens cleared all 128 rows. In both original runs the
   rejected seed had three overlaps and the selected assembly had none.

   Running the search with seed obstacles reproduced the Seed
   row above. Both input orders gave identical trial parameters and
   margins across all 129 evaluations, including the check of the
   chosen turn. Both selected the same GLU coordinates. This example
   detects a different screen, not a lost solution.

   To distinguish the screens, freeze those pair lists and substitute
   the first grid row's CG position for HA only in the distance
   calculation. The former screen cleared no rows with N first and
   all 128 with O first. In either order Seed cleared none; removing
   prediction terms from Seed let all 128 through, as did Scaffold.
   This artificial conflict tests the pair calculation, not whether
   H preparation would produce that pose.

   When comparing contacts, distinguish the source placeholders
   on each side from the H selected for motion. Keep availability
   and gaps alongside the hits. At a rejected frame a fresh scan
   can measure contacts the live check never reached. Recheck the
   [retained H angles](../../src/protrepair/transformer/completion/shared/peptide_attachment.py)
   on each trial.
   Test [retry decisions](#which-answers-can-be-shared) separately.

   **Fit after completion.** The [regression tests](../../tests/unit/test_completion_positions.py)
   use the actual fit rules. Earlier experiments varied whether locally
   created positions without source fields could constrain the fit.
   Neither choice assigned occupancy.

   - **New cap.** Check the same flank when building and verifying
     the product. On 1UBQ PRO A:37, remove CD and give O zero
     occupancy. The former rule placed ACE with N first but refused
     the same CD coordinates with O first. The workflow now requires
     a positive occupancy on this anchor and refuses both. The trial
     that includes fitted CD permits both placements. An explicitly
     zero supplied CD remains ineligible in either trial.
   - **Recorded gap.** Bind the source and donor independently. In
     1UBQ A:34-38, omit A:35-36 and rebuild CD on PRO A:37. Both
     following flanks need that N substituent, even though the two
     atoms have the same address. Check eligibility inside the donor
     interval separately. A fit alone cannot authorize insertion into the recorded
     gap.
   - **Backbone.** Check the [backbone fit](../../src/protrepair/transformer/completion/backbone_rebuild.py)
     independently of its physical checks. Excluding a fitted
     CB from the objective leaves its bonds, handedness and contacts
     subject to checks. Keep a newly placed HA fixed and check it against
     the proposed CA in both trials.

   Row order and dependence on the input pose require different controls.
   In 1UBQ A:3-13, take A:5, 7, 9 and 12 one at a time. Set CA occupancy
   to zero, remove that side chain and complete its heavy atoms. Within
   each trial, swapping N and CA rows gave identical backbone proposals.
   Now keep N first and shift only the input CA by +0.10 or -0.10
   angstrom along x before completion. Including the resulting CB moved
   the fitted CA by 0.074-0.090 angstrom relative to the unshifted fit.
   Without CB the fit itself stayed fixed in all eight comparisons, but
   three failed the subsequent CA-CB length check. The fitted CB depends
   on the very position being rebuilt. Neither comparison establishes
   which pose is correct.

4. **Switch producers and consumers together.** Exercise the
   [snapshot constructor](#building-a-snapshot) and [consumers](#reading-a-field-at-cutover)
   on isolated inputs first. Then run from ingress under the proposed
   rules, letting them change the selected edits. Compare each action,
   the next [retry](structure-validation.md#which-equality-does-the-caller-need)
   and the returned structure after final corrections. Replaying the
   old selections alone misses the [lost CG](#what-does-a-reader-need-at-the-point-of-use).
   Bind search scores to the pose that competed. For a final report
   check the [returned pose](structure-validation.md#checks-on-a-candidate):
   a late H-length correction can change its parser input.

   The [ordered patch](../../src/protrepair/transformer/completion/shared/patch.py),
   [microstate H placement](../../src/protrepair/transformer/completion/hydrogen/microstate.py),
   retained compounds, packing, spans and caps now leave the fields
   of additions unset unless the site has its own values. Neither the
   first row nor an H atom's parent supplies these fields.

   On the [1AHO controls](#what-does-a-reader-need-at-the-point-of-use),
   request local UFF refinement at A:8 or A:32. With HB3 occupancy 0
   or 1, both input orders now restore CG and run UFF once. The target
   fields and issues match between orders. The largest difference
   between corresponding target coordinates in this replay was below
   3.2e-12 angstrom. This checks row order, not the accuracy of the pose.

   On a rebuilt backbone, an H attached after the fit stays fixed
   during revalidation. Check its contacts and angles even without
   occupancy. If the parent loses support, exclude the dependent H too.

   Switch substituted-H creation and its
   [motion reader](../../src/protrepair/workflow/actions/bonded_geometry_motion.py)
   together and retire `generated_substitution_hydrogens` without
   widening motion permission. Require an active replacement for the
   current component, local creation evidence for this occurrence and
   element H (neither D nor T). The
   [packing contract](../faspr-runtime-policy.md) drops the old H on
   substitution. A later H of the same name needs its own evidence.

Keep experimental comparisons outside the completion path. Test the
[distinguishing cases](#tests-that-distinguish-the-designs) through
the operations that exchange structures.

## Tests that distinguish the designs

For [ingress](#which-record-supplied-this-atom), set the expected record
and declarations in the input fixture independently of the reader.
Check the chosen position, each field, the binding and coverage gaps,
and the omission decision or refusal.

| Vary the record population | What distinguishes the results |
| --- | --- |
| Give the first mmCIF model `?` or `.` and the next `2`. Swap NZ occupancies `1e-60` and `0` between them. Repeat with explicit first number `0`. | Only the first model can supply NZ. A parser model number of zero does not prove an explicit `0` token. Changing only the second model's occupancy cannot grant or revoke omission. |
| Interleave model numbers `3, 1, 3` with distinct sites. | If the reader groups both runs of 3, account for both. An unresolved grouping must not certify complete coverage. |
| Swap CA and CB in a separate same-length `auth_atom_id` loop, then move that column into the coordinate loop. Give the two atoms different B factors. | Only names in the coordinate loop can move the association. A B column supplied only in a separate loop is missing on the atom rows. |
| Put a second NZ after PDB `END`, then before it in the same model. Give both the same B but one blank and one zero occupancy. | Only the second input has a duplicate. Retain B, report the occupancy conflict and check the existing ambiguous-record refusal with omission enabled. |
| Change only the second of two zero-occupancy NZ records from an omitted charge to `0+`. | Both occupancies still agree. The charge declarations now differ, so the omission check refuses. |
| Select `nz` over `NZ` by occupancy, then reverse the lines. | The selected native atom has one supplying record in both orders. The normalized group still has two. |
| In an LF-delimited PDB string, join CE, NZ, `ENDMDL` and a second `MODEL` with bare carriage returns. Give both NZ lines identical serial and XYZ, one `0` and one `1e-60`. Move each NZ separately to identify the parsed one. | Certify the declaration only after verifying record boundaries. Swap the tokens and repeat with ordinary line endings. |
| Give discarded `hb` an isotope declaration and selected `HB` ordinary H. Reverse the records. | Neither selection nor normalization can transfer the discarded declaration. |
| Compare `-1e-60`, `-0.00`, `1e-60` and occupancy just above 1 that rounds to 1. | Reject out-of-range declarations. Of the two valid values, only signed zero proves zero. |
| Two otherwise indistinguishable NZ records declare `0` and `1e-60`. Give one `1+` and the other blank charge, then change `1+` to `0+`. | With charge decoding as above, the first pair has a unique assignment. In the second both assignments remain possible. Both inputs have duplicates. |
| Require both slots to use the first of two records, then allow just one slot to use it and leave the second record incompatible with both. | Neither group has a full pairing. The one compatible pair in the second case cannot establish a source match. |
| In the [three-slot example](#support-under-uncertain-correspondence), filter out C, then read A and B in reverse order. Compare against a read with no constraint on C. | Only the first read proves exactly one positive among A and B. In either read the sign on each retained slot is stable across the filter. |
| Change a discarded alternate from zero to positive, holding selection fixed. | The selected declaration stays fixed. The whole slot loses its all-zero proof. |
| Compare a genuinely empty population with a nonempty coordinate loop that produced no native atoms. | Both selected tables can be empty. Only the second has unaccounted records. |
| Compare PDB blank, `0` and `1e-60`, and mmCIF missing, unknown and explicit fields. | Only a declared zero counts. Distinguish reader defaults from explicit occupancy `1.0` or B `20.0`, and unknown altloc (`?`) from no label (`.`). |

Run the completion cases below through local and reference completion.
Vary trial pruning, singleton recovery, rigid salvage and fallback. For the same
selected identities and chemical edits, these paths may disagree on XYZ
but must agree on which current facts survive. Compare the structure
before replanning as well as the final result: a later action can mask
an earlier loss.

| Vary one input or operation | Compare |
| --- | --- |
| Rename an atom onto a copied neighbor, then have two contributions claim the same output. Reverse the contributions within one batch. | Both conflicts fail in either order. Independent writes sharing a read-only neighbor give the same [per-atom product](structure-validation.md#which-equality-does-the-caller-need). Check retry separately. |
| Give two distinct H additions the same per-atom source claim. Instead, give each its own match and the same parent. | Only the first duplicates a site. Check against an implicit copy as well as against another addition. |
| Restore a missing CB on one chain and add methyl H beside a [stationary water](../../tests/unit/test_generated_hydrogen_orientation.py) on another. Vary the water position so the turn fails, clears the contact or is unnecessary. | On failure keep the P1-to-P3 refusal even when T = P1 passes the outer check. Retain the independent CB repair but no H edits, credit or success events. Repeat without water and with an obstructed parent. |
| Reach orientation without a turn, then stop just before orientation with the same H coordinates. Try two competing turns from that scaffold. | Only the first run reached the no-turn checkpoint. A check at the same batch count cannot supply a missing stage or certify the other turn. Charge the shared scaffold once. |
| Turn groups A and B by -35 and -5 degrees. Replace only A by +35 degrees from the unturned pose. Then try replacements for both and withdraw one. | Match both groups' selected XYZ from P2, including B's first turn in the first case. A further +70 degrees from C can round differently. In the second case recheck the survivor in the restored pocket. Withdrawing both returns C. |
| Vary A's first confirmation: scoring failure, tie, small gain inside tolerance or loss. | All four can keep just B. Recover A's evidence and B's fresh comparison. Tightening the tolerance can change the small-gain decision, never turn failure into measurement. |
| Swap the first two tied alternatives behind a worse incumbent. Separately try energies `(1.00001, 1.0)` in kcal/mol. | The winning index can stay the same while the signed turn changes. In the boundary case the current rule keeps the first turn. |
| Face two methyl groups toward each other. Force the scorer to prefer two individually clear turns. Vary their joint H-H separation across the clash cutoff. | On conflict, retain both proposals and the joint screen, with no joint assembly or confirmation. On clearance, stop before assembly or continue to check and confirm the joint pose. Both runs pay for the screen. |
| Deny X and Y together, withhold Z for missing evidence, then retry X alone. Compare with denying X and Y individually or interrupting the permission check. | Preserve the joint or individual reasons and Z's gap where observed. No trial path exists. Decide X again on S. |
| Grant the same scope twice. Stop immediately the first time. Fork the second trial after a check on S. | Two permission costs and two roots. Only the second root has the check. Neither fork pays again for permission. |
| Supply one of the three H positions as H, D or T, then repeat with three locally created H already on S. | Neither two new H nor three old local H qualify as three generated in this pass. Keep supplied positions fixed. |
| Try H completion with a site already prepared, then with an unresolved site. Omit that target on a third trial. | The same unchanged inventory can have an `AlreadyMet` outcome, an `Incomplete` outcome or no slot. A missing outcome for a selected target prevents closing the trial. |
| Add then remove an atom, first with both grants and then without the removal grant. Repeat with a refit followed by a return to the original XYZ. | Endpoint equality cannot hide the missing grant or restore the original position basis. |
| Apply two independent lysine patches for backbone H and side-chain H in opposite orders. Vary only the atom slot order, then only the evidence of one H. | Compare the keyed results, the ordered carrier and the planner's answer independently. A changed creation claim can matter to motion at identical XYZ. |
| Omit a selected refit at unchanged XYZ, then misreport it as `Keep`. Repeat with a genuine copy. | Both misreported refits fail binding. Only the copy preserves the old basis. A producer supplying only final values cannot certify either result. |
| Trace three edits in both directions, including a rename, a known replacement and an uncertain match on separate atoms. Repeat with equal-valued intermediate results from different branches. | Both groupings agree with the trace, including the first break or gap. Reject a join across branches. A rolled-back edit leaves the parent's matches intact. |
| Give the first atom a distinctive B factor, add CB, then add H while keeping CB. Reverse the original rows. | CB keeps its own unset fields through the H pass in both orders. H has no B factor either. |
| Mask one or both CB atoms at a declared disulfide; repeat across a chain boundary and with an oxygen linked to a retained ligand | Displacement by role, both joins, crossing angles, stereo and contacts. Include a bad fixed fit that an adjusted pose improves and a torn link that scores fewer clashes. |
| Reverse a link definition or duplicate a symmetric match; then substitute an incompatible group with the same atom names | One contribution per term for equivalent mappings. No transfer by spelling or best geometric fit. |
| Hold the external length fixed and bend one angle. Repeat with its reference, without its scale, without the reference and without an operand | The angle reading, participation in fitting and availability of a grade change independently. A missing operand blocks measurement. |
| Supply the missing arm and then roll it back, keeping the opposite partner fixed | Reassess the attachment and any new contact explanation. Neither a trial-only reference nor a vanished defect survives as credit. |
| Change the parent frame of a supplied D while leaving another H frame intact; repeat with the D fixed or its parent ambiguous | Under a heavy-only goal, check the dependent pose, isotope, fields and parent, and exact preservation of the unaffected H. No guessed attachment or silent removal. |
| Replace the typed link with an untyped declaration; add or remove contrary charge or H/D/T | Eligibility after heavy completion and actual topology after replanning. Include a case where filling the gap really should enable resolution. |
| Set charge to absent, zero or nonzero; repeat with an applied site choice different from the input | Current charge, written charge and subsequent H inventory in memory and after PDB and mmCIF readback. Include substitution away and back. |
| Permute unrelated rows with unequal occupancy, B and altloc while keeping the selected atoms identical | Compare assignments for heavy-only and H-only additions, a bridge with unequal neighbors and retained isotopes. Separately check re-entry with zero-occupancy omission. [PDB blanks altloc](../ingress-policy.md#model-and-variant-selection); compare labels in memory and mmCIF. |
| Swap the first row in the [branch controls](#what-does-a-reader-need-at-the-point-of-use) while holding the fit fixed. Remove the reference, then separately collapse a bond. | The same offered atoms and assembled terms must give the same readings in either order. Distinguish an outlier, an ungraded angle and an undefined angle. Withhold the arm on replay: no previous reading can supply it. |
| Keep a placeholder fixed, place it at the same XYZ, then introduce a clash at a fitted position | Check coverage on each pose, the product finding and the comparable changes separately. Neither an exclusion nor the surviving source zero grants another move. |
| Continue a site with omitted occupancy, an explicit zero or a zero the reader cannot distinguish from a default. Repeat with a supplied 0.43 but no source record, then with a new site without a source match | Preserve the carried value and distinguish all five evidence cases. Only the explicit zero can support the placeholder exception, and only while the position still comes from that site. |
| Add HB2 without an occupancy number beside a supplied HB3 carrying 0.43. Continue both through an authorized coordinate change. Then change the support for a consumer's parent rule. | HB2 still carries no number and counts as continuing in the second step. HB3 retains 0.43. Resolve the rule again on the current parent without writing either result back. |
| Remove a side-chain atom from the current structure only, then repeat with a [deferred omission](../../tests/workflow/test_zero_backbone_rebuild.py) that filters the observation too | Check a later atom's distinct occupancy and B factor by source identity. Only the second case changes its source index. Keep the rebuilt backbone computed. Reject duplicate or swapped projection targets without changing S. |
| Restore a ligand from the same parent, then from another observation with matching ordinals | Only the bound rows can supply evidence. Reject foreign handles even inside a pose or a single field. Compare batch and regional assembly against the full-parent result. |
| Fit at unchanged XYZ in a capped calculation. Repeat with a genuine Keep and with a second fit by the same operation | Only Keep continues the earlier position basis. Reject unauthorized placements. Expanding and compacting the same evidence must not change retry behavior. |
| Keep a [locally generated HA](../../tests/workflow/test_polymer_mutation_hydrogens.py), replace it with identical supplied HA, or change H to D and back | Only the first path retains the original creation evidence. Refit at identical XYZ to check placement without granting new creation evidence. |
| Transport input CA, fitted CB and SG together, then only CB and SG | Compare internal and crossing terms with fresh measurements at each step. CB remains fitted. Renew motion permission separately. |
| Align a detached lysine CE-NZ pair near a bond threshold. Compare the selected centered calculation with one using a combined translation. | Bind the exact selected positions. Grade the assembled distance afresh even for a shared motion. If the two calculations differ, substituting the other pair at merge must fail binding regardless of the grade. |
| Leave an ambiguous H attachment untouched. Repair a remote gap, then repeat with a contact that needs that attachment | Match the same H both times. Only the dependent check lacks the required evidence. |
| Refuse a join beside supplied D/T, with an independent gap elsewhere | Original isotope sites, bonds and fields, no false success event, independent repair retained. Repeat with a contact that appears only after rollback. |

For the [scope comparison](#which-changes-stand-together), run all eight
subsets of X, Y and Z from S. Hold the donor, H and acceptor positions
fixed when switching between `{X, Z}` and `{Z}`. The contact should lose
its exemption without a change in distance. Test placement separately:

- In the [two-chain example](../../tests/unit/test_hydrogen_orientation_scoring.py),
  compare a generated amide H, a supplied D with or without occupancy
  and a D at explicit zero before and after a refit. Only the unfitted
  zero is excluded. Removing the backbone repair history leaves each
  decision unchanged.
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

Test a **mixed screen** with three binary choices A, B and C. Pin B0
and C0. In one run A0 conflicts with B0, in another with C0. Both
offer only `100`, which hits a fixed atom after H assembly because of
A1. With no other conflicts, reopening just B finds `010` only in the
first run. Reopening just C finds `001` only in the second. Enumerate
all eight choices to check the result. Repeat with the generator
stopped after its offer and with a later execution error. Keep the
screening evidence already obtained and distinguish both endings
from exhaustion.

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
Reserve hidden coordinates for scoring. The fitting method, consumer
defaults and production policy remain open.
