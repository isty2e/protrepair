# Workflow Concepts

ProtRepair plans from the state you want rather than running a fixed list of
repair commands. The workflow observes the structure, selects a transformation,
and evaluates the new result before deciding what to do next.

## From Source To Canonical Structure

PDB and mmCIF files can contain multiple models, alternate locations,
microheterogeneous residues, format-specific connectivity, and ambiguous
polymer labels. ProtRepair resolves those source concerns once at ingress:

```text
source file -> normalization -> canonical structure -> workflow -> egress
```

Downstream code does not reinterpret raw records. The canonical structure keeps
four distinct parts of the model together:

- **Constitution** identifies chains, residues, atoms, and retained components.
- **Geometry** stores atom coordinates and residue-local geometric facts.
- **Topology** stores bonds and their physical relationship and provenance.
- **Provenance** records where the structure came from and how it was selected.

Keeping these axes separate prevents coordinates, bond inference, and source
records from becoming competing descriptions of the same structure.

## Observation Is Not Execution

State values describe what is currently true. Examples include backbone
heavy-atom completeness, hydrogen coverage, clash presence, and topology
availability. Observation derives those values from the canonical structure;
it does not modify the structure.

A requested goal pairs one state value with a scope. The same whole-structure
scope can carry separate goals for backbone atoms, side-chain atoms, and
hydrogens because those are independent state axes.

`ScopedState` equality and hashing include the concrete Python type of the value,
so equal string codes on different state axes remain distinct. For example,
backbone and hydrogen `COMPLETE` goals do not merge in a set or report lookup.
`CarrierScopedState` follows the same rule and also compares its carrier. This
type distinction applies to generic payloads too: a raw string differs from an
enum member, and `1`, `1.0` and `True` are distinct scoped values.
Hash values and set iteration order are process-local; reports retain requested
goal order independently of them.

## Goals And Transform Requests

Goals express desired end states. Transform requests name method choices that
cannot be inferred from a state alone. Histidine protonation, an explicit FASPR
packing request, and a particular refinement specification belong to the second
category.

This distinction keeps the workflow from treating implementation choices as
facts about the protein. A caller can request complete hydrogens without naming
the transformer that should achieve them, while still explicitly selecting a
protonation or packing method when that choice carries scientific meaning.

## Planning And Transformation

The planner compares requested goals with observed state and available
chemistry. It selects transformers that are admissible for the current
structure and can reconsider the plan after each result.

Transformers own structure changes. A transformer that adds or removes atoms
must update topology with the same change or report incomplete topology. A
continuous relaxation backend may move coordinates, but it does not silently
create a separate bond graph. FASPR may alter side-chain heavy atoms, but
hydrogen completion remains a separate transformer responsibility.

Partial standard-residue completion keeps connected atoms already present in
the source and places only missing atoms. Available side-chain anchors guide
the missing branches; otherwise the standard recipe supplies a fallback.
Ring closure uses available component dictionary targets; partial HIS rings have
no state-independent closure target. If the observed anchors cannot accommodate
a closure, completion leaves those atoms absent and reports a placement warning
rather than moving the anchors. The workflow may keep the unchanged source
instead; a complete-atom goal then remains unmet, with no automatic packing rescue.

When a missing atom disconnects part of a residue, heavy-atom completion may
temporarily remove the fragment to rebuild it. Before doing so, it checks
the original connections across the whole structure. If a fragment still
has an external attachment or carries a hydrogen, completion keeps the
disconnected atoms in that residue fixed. For example, when a cysteine
lacks CB, completion can place CB without moving either sulfur of its
disulfide bond.

Standalone heavy-atom placement preserves existing H, D and T. It checks the bond
length to a newly placed hydrogen parent and the angles that the placement
creates around that parent. For example, if a proposed CG would overlap
an observed HB2, completion can rotate the new branch about CA-CB while
keeping HB2 fixed. This constrains the direction of CG but leaves the
torsions farther down the side chain undetermined.

An H can rule out a pose without telling the fitter which way to turn.
For example, an attached HB2 with a finite, fixed position still limits
the HB2-CB-CG angle and can clash with CG when the file omits its
occupancy. To use CB-HB2 as an observed direction, both atoms must have
positive occupancy declarations and retain their input positions in
the same frame. Moving both together by a known rigid transform preserves
that direction. Fitting either point anew does not, even at identical
XYZ. The same distinction applies to D and T. An unfitted input H with
an explicit zero is a placeholder. A fitted H can participate in checks
even when it still carries zero.

Each placement determines which H atoms are stationary. An H that the
next step will replace does not block its own replacement. A fixed,
attached H on another chain can block a new placement even if it has
no occupancy value or history of backbone repair. A retained heavy atom,
such as a zinc ion, can obstruct backbone reconstruction even at zero
occupancy. That does not make it a fit anchor.

Local refinement can require a complete side chain on a neighboring
residue that the force field must leave fixed. When a missing branch
defines the position of one zero-occupancy H, D or T on a tetrahedral
carbon, preparation can fit them together. For example, restoring CG
can place a zero-occupancy HB3 while leaving an observed HB2 fixed.
The parent must be unambiguous. Preparation preserves the atom name,
isotope, occupancy, B factor and alternate location. It moves no
positive-occupancy input atom.

The [branch search](design/atom-completion-transitions.md#which-poses-can-a-local-preparation-reopen)
tries torsions first. It can adjust angles with restraint targets and
uncertainties if torsions alone do not yield a pose. A passing pose
need not match the original rotamer. Failure to find one within the
search budget leaves the ordinary completion rules in effect.

A reference can supply coordinates, but atoms already present keep their
own charge, occupancy, B factor and altloc. When hydrogen preparation
rebuilds the scaffold and its dependent hydrogens together, it checks
the resulting hydrogen positions before refinement. If a microstate H
survives only in the input record, its old position may no longer fit.
For example, after rebuilding a lysine side chain, completion places
a missing terminal D relative to the new NZ and keeps the isotope and
its original occupancy.

If a fragment rebuild fails, the residue keeps its original heavy atoms.
Completion discards additions from that attempt, including atoms copied
from a reference. For example, a missing carbonyl C can prevent repair,
but the original O stays in place. The failed attempt does not undo
independent repairs to other residues.

If no fragment was removed, completion can keep atoms it placed before a later
placement failed. A successful fragment rebuild, packing or refinement can
change existing coordinates.

The workflow may evaluate more than one candidate result. Candidate preference
considers requested-goal satisfaction together with hard errors, parser
compatibility, clashes, stereochemistry, geometry, issue burden, and search
depth. The returned structure is the preferred terminal candidate, not merely
the last action executed.

## Local Refinement Assessment

An explicit bonded-geometry goal selects defects in the requested chains or
residues, or across the whole polymer. The planner starts with the defective
term and can enlarge the movable set beyond the target along realized bonds
or observed steric contacts. Atoms included only as force-field context
remain fixed. Input H/D/T and heavy atoms whose attached H cannot move stay
fixed. Candidate selection checks both focus progress and bonded geometry
at the motion boundary, including incident peptide C-N bonds.

The workflow search budget limits the attempts, not which graph distances
are eligible. The workflow can retain a partial repair even if the goal
remains unmet. When higher priority axes and goal statuses tie, the default
requested-goal preference compares reference coverage and excess outside the
diagnostic tolerances across the union of the requested geometry scopes. A
custom branch preference without the requested-goals axis omits that tie-break.

Local refinement measures contacts involving the selected residues, including
contacts with retained ligands and cofactors. Heavy atoms and H/D/T participate;
the default local comparison includes H-H pairs. Low-level callers can
exclude H-H pairs from ranking. In that case relieving only an H-H clash
cannot outweigh an extra geometry outlier. Admission still rejects new
or deeper H-H clashes, regardless of the force field.

The no-CONECT parser probe runs full RDKit sanitation. A successful parse can
still attach H to a different heavy atom, so the probe separately checks
attachments against declared canonical H/D/T parents. It does not guess missing
parents or rewrite the structure's topology.
Observed noncanonical attachments also contribute to the parser deficits used
by correction planning, even when sanitation succeeds.

Local candidate comparison puts confirmed parser failure first, then observed
noncanonical parser bonds, steric clashes and overlap, and soft contact proxies.
Unknown parser status is not evidence of success or failure. Equal quality is
not regression, and a local improvement need not fix a remote parser failure.
The [admission checks](design/validation-consumers.md#which-refinement-moves-can-compete)
compare individual defects across the structure. A candidate cannot
trade one clashing pair for another. If a clash clears or becomes less
severe, a new or worsened restraint-backed bond length outlier can remain
when its absolute deviation is below 0.20 A. The final geometry report
still shows the outlier. A parser improvement alone cannot justify it.

If an RDKit endpoint passes the native geometry checks below but fails local
comparison, ProtRepair tries shorter moves in the same direction. It tests
1/2, 1/4 and 1/8 of the displacement from the prepared start, in that order.
These are new coordinates, not frames from the optimizer. Scoring rebuilds
the same UFF or MMFF94s model once, including restraints and fixed caps,
without another minimization. The first eligible move replaces the rejected
endpoint in candidate selection. If none qualifies, the rejection stands.

A shorter move must lower the energy relative to its own start and pass
the native checks and the same comparison with its fallback as a full
step. An unavailable or nonfinite energy cannot
qualify a move. Energies from different models never rank candidates.
An H-only parser failure can prompt a separate trial with rebuilt H
positions. That trial must pass the checks again. It cannot inherit
the shorter step's energy or displace an acceptable pose if it fails.

When preparation moves atoms but no assessed prepared or seeded endpoint strictly
improves the parent under the common quality order, local refinement retries
from the original input, unless an accepted discrete parser shortcut returns.
This rescue can require one additional FF minimization; equal-quality prepared
outcomes do not suppress it. Improving prepared results keep their existing
paths. The rescue does not compete with an improving endpoint or add seeds to
the original start. Candidate profiles count all constructed starts, while native
records count only observed executions.

The native backend also checks explicit X-H bond lengths, including D and T,
against the selected UFF or MMFF94s equilibrium distances. It discards newly
worsened large distortions, while allowing inherited distortion to remain or
improve. The current allowance is the larger of 0.20 A and the initial deviation;
it is a coarse safeguard, not a universal H-geometry standard. It does not check
every H direction or require native convergence before returning a candidate.

An ideal coordinate can guide atom placement without telling us how far a
bond length or angle may vary. When a dictionary target lacks an estimated
standard deviation (ESD), ProtRepair [reports the measurement](public-api.md#final-geometry-checks)
but does not grade it, add a soft restraint to the force field, or reject a
refined bond based on that target. Even a large deviation from that ideal
can go ungraded. The broad radius and angle checks still apply to terms
with no dictionary target.

For targets with an ESD, the soft window extends four standard deviations
on either side of the target, with a minimum half-width of 0.04 A for bond
lengths and five degrees for angles. These limits guide optimization.
Diagnostics use their own tolerances.

Component-state geometry references are read-only alternatives to a static
dictionary. They apply only when the complete declared heavy scope, charge,
bond orders, aromaticity, H/D/T parent counts and boundary orders match the
current structure. Coordinates do not select the chemical state. Unknown H
parents, incomplete or mismatched chemistry, or external relationships on the
scope retain the static targets without introducing a new input rejection.
Replacing a component's dictionary explicitly removes its automatic references.

References replace existing bond targets and complete angle centres only;
centres touching the declared boundary retain all their static angles. Stereo,
plane targets, restraint coverage, window policy and force constants stay
unchanged. Native constraints, diagnostics and the severe-bond guard use the
same snapshot-bound selection. Loaded monomer references use explicit target
values and ESDs, not distances measured from their coordinates, and retain a
source identity with the supplied text's UTF-8 SHA-256. An upstream raw-file
checksum is a separate boundary provenance check.

This is internal reference-binding infrastructure, not a supported custom
restraint-library input to `process_structure`. Source identities and text
digests remain on the reference objects; they are not serialized into structure
provenance, diagnostics or native records. Static fallback selection is silent.

No additional monomer dataset or phosphate-state default is activated by this
mechanism. In particular, matching a supplied dianion reference does not prepare
that state or bypass the existing H/refinement-readiness checks. State preparation
and reference applicability are separate capabilities; an absent reference does
not imply that the structure is invalid.

The common region result owns structural edits and diagnostics, without depending
on a particular transformation family. A continuous result associates its endpoint
with one native invocation. A local refinement result can instead select a
discrete candidate or the parent while retaining facts from other native attempts.

Local refinement results carry `relaxation_executions`: the actual bound
settings, source atoms allowed to move, native return code and runtime version
for each observed minimization. Rejected and unselected candidates keep their
records too. Separate calls remain distinct even with identical inputs; passing
one record through cap projection or H revalidation does not duplicate it.
These are in-memory return facts, not resumable solver state or accumulated
whole-workflow history. A native status of zero means convergence, not chemical
validity or adoption. An empty record after an exception does not establish that
no native work ran.

When local refinement selects a shorter move, `shortened_step` identifies
the native execution, the fraction of its displacement and the energy change
in kcal/mol. The workflow repair event reports the method, fraction and energy
change. The convergence code still describes the native endpoint.

## Complete, Partial, And Unsupported Outcomes

A processing run can return a useful structure without satisfying every goal.
Each requested goal receives one outcome:

- already satisfied before execution
- satisfied by execution
- unmet after execution
- blocked by current evidence or prerequisites
- unsupported by available capabilities

Warnings and partial repair do not automatically invalidate the whole
structure. `ProcessResult` keeps the selected structure, repair events, issues,
and requested-goal report together so callers can decide what they will accept.
`has_errors()` reports error-severity issues;
`requested_goals_fully_satisfied()` reports whether the requested outcomes were
achieved.

## Where To Read Next

- [Ingress policy](ingress-policy.md) defines source normalization.
- [Topology bond policy](topology-bond-policy.md) defines canonical bond truth
  and egress projection.
- [Retained-ligand policy](retained-ligand-policy.md) defines chemistry evidence
  and fallback behavior.
- [Public API reference](public-api.md) lists the supported request and result
  boundaries.
