# Common Repair Tasks

These recipes cover common `process_structure()` options. Unless a recipe says
otherwise, call it with a `pathlib.Path` source and the request fragment shown.

## Retain Or Reject Ligands

Ligands are dropped by default. Keep retained non-polymers with an ingress
option:

```python
from protrepair.workflow.contracts import LigandPolicy, StructureIngressOptions

ingress = StructureIngressOptions(ligand_policy=LigandPolicy.KEEP)
```

Use `LigandPolicy.REJECT` when any retained non-polymer should make ingress
fail. See the [retained-ligand policy](retained-ligand-policy.md) for chemistry
resolution and scope boundaries.

## Rebuild Zero-Occupancy Backbone Atoms

To rebuild zero-occupancy backbone atoms (`N`, `CA`, `C`, or `O`), the
selected conformer must have at least one positive-occupancy heavy atom in
the same residue. For wholly zero-occupancy residues, see the
[ingress options](ingress-policy.md#whole-zero-occupancy-residues).

```python
from pathlib import Path
from protrepair import process_structure
from protrepair.workflow.contracts import WorkflowTransformRequests

result = process_structure(
    Path("model.cif"),
    transform_requests=WorkflowTransformRequests(rebuild_zero_occupancy_backbone=True),
)
```

The repair fits peptide planes and the geometry around each alpha carbon to
positive-occupancy atoms, which stay fixed. For example, the observed `CA`,
`C`, and next residue's `N` can locate a zero-occupancy carbonyl `O` across
a verified peptide link. When the same template constrains several
zero-occupancy atoms, the repair fits them together, even across residues.
The fit can locate some atoms without locating them all. For example, it
can place a carbonyl carbon while several oxygen positions still fit the
observations. Only the carbon is updated in that case; the oxygen keeps
its input coordinates and is named in a `backbone_rebuild_refused` issue.
An atom with no coordinate row still belongs to ordinary completion.

Inspect a modeled carbonyl when several atoms in its peptide plane needed
repair: even a fit with plausible bond lengths and angles can point the oxygen
in the wrong direction.

Look for `backbone_atoms_rebuilt` in `result.repairs`. The new coordinates
keep their original occupancies and B factors. If the anchors cannot
distinguish two placements, a necessary peptide link is unverified, or the
fit conflicts with the surrounding structure, the affected atoms keep their
coordinates and `result.issues` gives the reason. Independent fits continue.

A nearby hydrogen does not need an explicit bond record if its name and the
residue chemistry identify its parent. For example, a carbonyl C can be close
to the next residue's amide H. The repair checks the N-H length and C-N-H
angle before accepting that contact, even when the file lists the N-H bond.
It uses the same check for D and T and does not add inferred bonds to the output.
For a hydrogen bonded to a different donor, the repair checks the proposed
coordinates against the [polar contact rules](radius-policy.md#polar-contacts).

If you also request side-chain packing, FASPR may move an observed side-chain
atom that helped locate the backbone, such as `CB`. The workflow checks the
original backbone placement against the packed structure. A new clash can
invalidate the placement; moving `CB` alone need not.
If packing removes hydrogens, it reports `packing_invalidated_hydrogens`
separately.

When a fixed neighbor is missing side-chain atoms or a backbone could not be
rebuilt, FASPR can still pack targets that do not depend on that residue. Check
`result.issues` for `packing_region_refused` to see which targets it skipped.
If packing a region invalidates a rebuilt backbone position, the workflow
withholds that region and checks the remaining changes against the restored
atoms.
FASPR needs a complete backbone for each residue it packs, so recovering the
carbon alone does not make that residue eligible.

## Request Only The State Changes You Need

Each goal combines a semantic scope with one target state. This example asks
for hydrogen completion without requesting heavy-atom completion:

```python
from protrepair.scope import WholeStructureScope
from protrepair.state import HydrogenCoverageState
from protrepair.workflow.contracts import requested_process_goal

requested_goals = (
    requested_process_goal(
        scope=WholeStructureScope(),
        value=HydrogenCoverageState.COMPLETE,
    ),
)
```

Hydrogen completion can still be blocked when required heavy atoms or chemistry
are unavailable. Inspect `result.requested_goal_report` rather than assuming
that a requested action succeeded.

### Choose among hydrogen orientations

When three newly built hydrogens on a methyl or ammonium group clash
with their surroundings, polymer hydrogen completion tries turning them
together. It checks nearby atoms, including other H and retained water,
and keeps the smallest clear turn on a 5-degree grid. It leaves groups
with supplied H, D or T out of this search.

To compare the clear orientations by local MMFF94s energy, pass
`WorkflowTransformRequests(prefer_mmff_hydrogen_orientations=True)`
as `transform_requests` alongside the hydrogen goal above. This costs
extra model builds. It does not minimize the structure. If the model
is unavailable or the selected turn loses its advantage after the
groups are placed together, that group keeps its first clear turn.

## Reconstruct A Missing Polymer Span From A Donor

Use an explicit span request when another structure contains the residues that
are absent from the source. The source and donor residue IDs do not need to use
the same chain name, but each list must describe one contiguous chain span.

```python
from pathlib import Path

from protrepair import process_structure
from protrepair.io import read_structure
from protrepair.scope import AbsentResidueSpanScope
from protrepair.structure import ResidueId
from protrepair.workflow.contracts import (
    ExternalSpanReconstructionSpec,
    WorkflowTransformRequests,
)

source = read_structure(Path("source-with-gap.pdb"))
donor = read_structure(Path("donor.pdb"))

reconstruction = ExternalSpanReconstructionSpec(
    scope=AbsentResidueSpanScope(
        preceding_residue_id=ResidueId("A", 41),
        absent_residue_ids=(ResidueId("A", 42), ResidueId("A", 43)),
        following_residue_id=ResidueId("A", 44),
    ),
    donor_structure=donor,
    donor_residue_ids=(ResidueId("X", 42), ResidueId("X", 43)),
)

result = process_structure(
    source,
    transform_requests=WorkflowTransformRequests(
        external_span_reconstructions=(reconstruction,),
    ),
)
```

Internal spans use both flanks and deterministic cyclic coordinate descent.
Terminal spans are opt-in when specifications are built from AlphaFold
coverage gaps. Check `result.issues` before using the reconstructed model; a
failed reconstruction leaves the source span absent. The
[span reconstruction reference](span-reconstruction.md) describes the
acceptance gates and scientific limits.

## Cap An Exposed Peptide Group

When the deposited sequence continues beyond the available coordinates, you
can close the exposed N with an acetyl group (ACE), or the exposed C with
an N-methylamide group (NME). The cap is a separate, bonded residue; it
does not replace the missing biological residue. For example, to consider
only the N on chain A, residue 42:

```python
from protrepair import process_structure
from protrepair.structure import ResidueId
from protrepair.workflow.contracts import (
    LigandPolicy, PeptideCappingRequest, PeptideEnd, PeptidePort,
    StructureIngressOptions, WorkflowTransformRequests,
)

port = PeptidePort(ResidueId("A", 42), PeptideEnd.N)
result = process_structure(
    source,
    ingress=StructureIngressOptions(ligand_policy=LigandPolicy.KEEP),
    transform_requests=WorkflowTransformRequests(
        peptide_capping=PeptideCappingRequest.only((port,)),
    ),
)
for outcome in result.peptide_capping_report.outcomes:
    print(outcome.port, outcome.status.value, outcome.reason, outcome.attachment)
```

Use `PeptideCappingRequest()` to consider all exposed ends. A chain break or
numbering jump alone is not evidence of a missing peptide. Check the outcome
for each end: a requested graft may already have restored it, a deposited
group may occupy it, or no pose may fit without moving existing atoms.
If `status` is `attached_unverified`, the named cap is still bonded but
its final geometry or chemistry failed verification.
Reprocess exported caps with `KEEP` or a retention rule that keeps them.
With `DROP`, the report identifies a recognized omitted cap rather than adding
it back. Capping by itself does not hydrogenate the rest of the structure.

## Disable Retained-Ligand Chemistry Fallback

RDKit fallback is enabled by default for retained components that lack explicit
or bundled chemistry. Disable it when ProtRepair must not infer chemistry for
an unrecognized retained component:

```python
from protrepair.workflow.contracts import WorkflowTransformRequests

transform_requests = WorkflowTransformRequests(
    allow_retained_non_polymer_rdkit_fallback=False,
)
```

If retained-ligand hydrogen completion needs that fallback, the goal remains
blocked and the result contains a structured issue explaining why.

## Pass Prepared Chemistry To RDKit

Use native export when downstream code needs the graph selected by ProtRepair,
rather than bonds and charges inferred from a PDB block:

```python
from protrepair.io import to_rdkit_molecule

molecule = to_rdkit_molecule(result.structure)
```

Request hydrogen completion and inspect the repair result first. Export copies
the selected chemistry and full-precision coordinates; it does not fill missing
atoms, select protonation states or optimize the structure. The returned
molecule is independent of `result.structure`.

Metal charges must already be assigned. Unknown nonmetal charge is represented
as neutral with a flag marking it unknown. Unresolved or reinterpreted chemistry
raises `RdkitProjectionError` rather than returning a repaired guess. See the
[native export reference](public-api.md#native-rdkit-export) for the copied
properties and refusal conditions.

An unavailable RDKit runtime raises `RdkitUnavailableError` at conversion time,
without preventing package imports or non-native I/O. If you serialize the
returned molecule, use explicit RDKit property flags to keep its metadata;
see [native export](public-api.md#native-rdkit-export) for a binary example.

## Set the Protonation of One Site

Use `SiteProtonation` to specify the charge of a standard polymer side chain,
backbone N or backbone C. For example, download [3HTB.cif](https://files.rcsb.org/download/3HTB.cif)
and request cationic histidine at A:31:

```python
from protrepair.api import process_structure
from protrepair.structure import ResidueId
from protrepair.workflow.contracts import (
    PolymerChemicalSite,
    SiteProtonation,
    WorkflowTransformRequests,
)

source = "3HTB.cif"
request = SiteProtonation(ResidueId("A", 31), PolymerChemicalSite.SIDECHAIN, site_charge=1)
requests = WorkflowTransformRequests(site_protonations=(request,))
result = process_structure(source, transform_requests=requests)
row = result.site_protonation_report.outcomes[0]
print(row.status.value)  # applied: His31 has both HD1 and HE2
```

The charge is for the site, not an individual atom. If you want neutral
histidine with a hydrogen on ND1, pass `site_charge=0, parent_hydrogens={"ND1": 1}`.
Counts include D and T. Without that parent count or input evidence that
distinguishes the two ring nitrogens, a neutral request returns `ambiguous`
and lists both alternatives.
A deposited H, charge or bond order that rules out the requested state gives
a conflict. A site request alone does not add OXT or complete the rest of the
residue.

For multiple sites, inspect one outcome per request in input order. The
assessment describes which chemical states are compatible; the status tells
you what happened on the returned structure. When a site is refused, check
`row.reason` and `row.details` to distinguish missing atoms, an incompatible
input or a physical constraint. A new request can change a
previously generated state in memory. If you write the structure to a file and
read it back, the H atoms and charges in that file are now input evidence.

### Check Which State Was Returned

Adding a whole-structure H goal changes the result in this example. The
candidate with cationic His31 satisfies the H goal, but adds a short contact
between His31 HD1 and Asp70 OD2. The default branch policy prefers fewer
clashes. It returns a structure with neither ring H, and the H goal remains
unmet:

```python
from protrepair.scope import WholeStructureScope
from protrepair.state import HydrogenCoverageState
from protrepair.workflow.contracts import requested_process_goal

goals = (requested_process_goal(scope=WholeStructureScope(), value=HydrogenCoverageState.COMPLETE),)
result = process_structure(source, requested_goals=goals, transform_requests=requests)
row = result.site_protonation_report.outcomes[0]
print(row.assessment.value, row.status.value)  # resolved not_retained
```

If you want to inspect the candidate that meets the requested chemistry,
rank goals ahead of clashes for this call. The order below keeps hard errors,
parser compatibility, stereochemistry and severe geometry ahead of goals. It
applies to the whole structure, so inspect the contacts on the returned model.

```python
from protrepair.workflow.contracts import WorkflowPlanningContext
from protrepair.workflow.contracts.planning import (
    WorkflowBranchPreferencePolicy,
    WorkflowBranchQualityAxis as Axis,
)

policy = WorkflowBranchPreferencePolicy(axes=(
    Axis.HARD_ERRORS, Axis.PARSER_COMPATIBILITY, Axis.STEREOCHEMISTRY,
    Axis.SEVERE_GEOMETRY, Axis.REQUESTED_GOALS, Axis.INTRINSIC_CLASH,
    Axis.INTERACTION_CLASH, Axis.ISSUE_BURDEN, Axis.SEARCH_DEPTH,
))
result = process_structure(
    source, requested_goals=goals, transform_requests=requests,
    planning_context=WorkflowPlanningContext(branch_preference_policy=policy),
)
print(result.site_protonation_report.outcomes[0].status.value)  # applied
```

## Request PRAS-Ratio Histidine Protonation

To use the chain-wide PRAS ratio, pass a ratio request and ask for complete
hydrogen coverage:

```python
from protrepair.scope import WholeStructureScope
from protrepair.state import HydrogenCoverageState
from protrepair.workflow.contracts import (
    PrasRatioHistidineProtonationRequest,
    WorkflowTransformRequests,
    requested_process_goal,
)

requested_goals = (
    requested_process_goal(
        scope=WholeStructureScope(),
        value=HydrogenCoverageState.COMPLETE,
    ),
)
transform_requests = WorkflowTransformRequests(
    histidine_protonation=PrasRatioHistidineProtonationRequest(ratio=0.2),
)
```

Pass both values to `process_structure()`. The method is a deterministic
chain-order ratio method, not a pKa or environment model. Read
[histidine protonation](histidine-protonation.md) before changing the ratio.

## Pack Selected Side Chains With FASPR

Name the residues that FASPR may change and use committed packing when the
returned structure should include the result:

```python
from protrepair.structure import ResidueId
from protrepair.workflow.contracts import (
    PackingScope,
    PackingSpec,
    WorkflowTransformRequests,
)

transform_requests = WorkflowTransformRequests(
    committed_sidechain_packing=PackingSpec(
        backend_name="faspr",
        scope=PackingScope.LOCAL,
        mutable_residue_ids=(ResidueId(chain_id="A", seq_num=42),),
    ),
)
```

Replace the example residue ID with a residue present in the input structure.
Without explicit targets, committed packing is limited to residues that are
missing side-chain heavy atoms.

Installed packages include the FASPR executable and rotamer library. Source
build and custom executable requirements are documented in the
[FASPR runtime policy](faspr-runtime-policy.md).

## Attach And Read Analyses

Request analyses independently of repair goals:

```python
from pathlib import Path

from protrepair import process_structure
from protrepair.analysis import AnalysisKind

result = process_structure(
    Path("input.pdb"),
    analyses=(
        AnalysisKind.RAMACHANDRAN,
        AnalysisKind.SECONDARY_STRUCTURE,
    ),
)

if result.analyses is not None:
    ramachandran = result.analyses.ramachandran
    secondary_structure = result.analyses.secondary_structure
```

These analyses describe the final canonical structure and do not direct repair
planning. Their category definitions are in the [analysis policy](analysis-policy.md).

## Convert Between PDB And mmCIF

Use the I/O boundary directly when no repair is needed:

```python
from pathlib import Path

from protrepair.io import read_structure, write_structure

structure = read_structure(Path("input.cif"))
write_structure(structure, Path("output.pdb"))
```

The writer carries coordinates, canonical residue roles, and topology into the
selected format. See the [topology bond policy](topology-bond-policy.md) for
format-specific connectivity rules.
