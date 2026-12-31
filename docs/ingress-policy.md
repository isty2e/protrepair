# Ingress Policy

ProtRepair converts PDB and mmCIF input into one canonical structure
realization before repair begins. Validation, model selection, source-variant
selection, and residue-role classification all belong to this boundary.
Downstream code operates on the normalized structure and must not reinterpret
the source independently.

## Model And Variant Selection

ProtRepair currently reads the first model from a multi-model PDB or mmCIF
file. Select a different model before calling ProtRepair when another
realization is required.

In PDB, `ENDMDL` ends a model. A `CONECT` record can still describe
that model after `ENDMDL`, but records after `END` belong to no part of
the input entry. In mmCIF, the reader takes atom names and declarations
from the coordinate table of the first parsed model. A separate loop
with the same number of rows cannot supply those fields.

Alternate locations and microheterogeneous residue variants are resolved
during ingress. A selected atom cohort is kept consistently for the residue;
discarded source variants and connectivity that points only to them do not
enter canonical topology. When names collide, the selected atom does
not inherit an isotope from a discarded variant. If the reader cannot
distinguish a tritium declaration from another possible element for
the same atom, it raises `StructureNormalizationError`.

PDB output leaves alternate-location labels blank on the selected atoms and
their `LINK` endpoints. It does not combine discarded alternatives with the
selected coordinates. This keeps downstream readers from dropping a selected
atom because it still carries a `B` or lowercase label. Coordinates and
supplied occupancies and B factors are unchanged apart from normal output
rounding. [PDB output](public-api.md#structure-io) fills an unset occupancy
with `1.00`. The structure
object and mmCIF output retain the selected labels; use mmCIF if they matter,
because the PDB alone cannot recover them.

## Terminal Oxygen Names

After selecting atoms and residue variants, ingress normalizes complete terminal
oxygen pairs in recognized peptide residues with canonical backbone templates.
If one alias has a declared charge of `-1` and the other is explicitly `0` or
unspecified, the charged atom becomes `OXT` and its partner becomes `O`. The
charge stays on the same physical atom. Otherwise ingress uses this naming table:

| Source names | Canonical names |
| --- | --- |
| `OT1`, `OT2` | `O`, `OXT` |
| `OC1`, `OC2` | `OXT`, `O` |

The fallback mappings follow the GROMACS v2026.0
[CHARMM27 terminal rules](https://raw.githubusercontent.com/gromacs/gromacs/v2026.0/share/top/charmm27.ff/aminoacids.c.tdb)
and [Amber99SB-ILDN atom renaming table](https://raw.githubusercontent.com/gromacs/gromacs/v2026.0/share/top/amber99sb-ildn.ff/aminoacids.arn).

Both atoms must be oxygen, with no `O` or `OXT` already present. Lone aliases,
mixed families and canonical/alias mixtures raise `StructureNormalizationError`
at read time. Retained ligands and names defined by the component template keep
their identities. Other naming schemes, including `O1`/`O2`, are not reconciled.
The mapping is a naming convention, not a determination of bond order or
protonation from coordinates.

Coordinates, selected atom order, occupancy, B factors, isotopes and reported
charges stay with each physical atom. Surviving source connection endpoints use
the same name mapping and retain their component and altloc matching rules.
Excluded coordination declarations keep their raw endpoint names.
Normalization precedes template bonds and sequence-link inference, so the
resulting `OXT` has the same terminal meaning as an input named `OXT`.

An alias-bearing residue is refused if any source H/D/T name would identify one
of the newly created `O`/`OXT` parents under the existing polymer naming rules,
even when an explicit source bond is also present. These include `HO`, `HXT`
and their isotope variants. Explicit parents of otherwise unrecognized H names
are preserved by the name mapping. Resolving ambiguous source H names is outside
this normalization step.

The original observation is captured after this normalization. Output uses
`O`/`OXT`; the raw alias spelling is not archived. Already constructed
`ProteinStructure` objects apply the same checks to selected recognized peptide
residues. Malformed or H-dependent aliases are refused; otherwise admissible
pairs require re-reading the coordinate input to establish a normalized
observation. Canonical objects already using `O`/`OXT` keep their existing
observation.

## PDB Identifiers And Output Limits

ProtRepair supports Gemmi's two-character chain IDs and uppercase hybrid-36
numbering. Residue numbers can range from `-999` to `1223055`; emitted atom
serials, including numbered `TER` records, cannot exceed `43770015`. Lowercase
hybrid-36 is not supported: Gemmi reads it as a different numbering scheme.
Malformed or unsupported serial fields raise `StructureNormalizationError`
with the field and token, including invalid nonblank `CONECT` fields.
See [Topology Bond Policy](topology-bond-policy.md#source-bond-orders) for
ambiguous and missing connection endpoints.

Public PDB writers keep coordinates at three decimal places when they fit,
or round to two places when needed to stay within eight columns. B factors
use two, one, or zero decimal places within six columns; zero-place fields
retain a decimal point. Values that still do not fit are refused, not
clamped or truncated. These are output-format limits, not ingress validation
or scientific quality thresholds.

PDB cannot preserve component IDs longer than three characters, atom names
longer than four, chains longer than two, or formal charges outside one digit.
Writers raise `StructureSerializationError` instead of changing these facts;
use mmCIF for those cases. Insertion and altloc codes must be a single
printable ASCII character in the current coordinate adapter, so switching
to mmCIF does not resolve that adapter limit. H/D/T and explicit zero charges
are preserved in public PDB output.

PDB extensions are not supported by every downstream tool. RDKit parser
probes and FASPR use internal calculation projections with separate contracts;
successful public serialization does not establish native-tool compatibility.
Both projections use the same blank-altloc policy as public PDB output.

RDKit diagnostics associate parsed atoms with the original canonical atoms by
the serials in the emitted PDB, not RDKit's one-character chain labels or atom
indices. This keeps diagnostic and repair targets distinct for chains such as
`A` and `AA` without renaming chains or renumbering residues, which could change
proximity bonds. Selected altloc labels are omitted. RDKit still requires decimal
atom serials and residue numbers: emitted hybrid-36 fields cause a nonlocalized
parser failure. The serial limit applies
to the emitted records, not just the atom count, since `TER` records consume
serials too. A successful probe describes the atoms RDKit retained; it is not
a guarantee that RDKit read every canonical atom or alternate-location record.
Canonical chain IDs or residue numbers outside Gemmi's PDB capacity cannot reach
that reader unchanged. For hydrogenated structures, ProtRepair keeps the workflow
result and reports the unsupported projection as one structure-level parser
error, with the original field and location. This does not mean the source
chemistry is invalid.

## Numeric Atom Values

Atom coordinates and supplied occupancy and B factors must be finite.

- Occupancy must be in the closed interval `[0.0, 1.0]`.
- B factors must be non-negative. There is no additional upper bound.
- Coordinates outside the canonical geometry model's finite domain are
  rejected.

For residues entering atom selection, ingress checks both the declared
numbers and the parsed values, including alternate locations that lose
the selection. It rejects occupancy `1.00000001` and B factor `-1e-60`
even when the parser rounds them to `1` and `0`. It does not clamp them.

The reader uses the parser's numeric occupancy to rank alternate locations
and residue variants. If every possible source row leaves the field blank
or marks it `?` or `.` in mmCIF, the selected atom carries `None`.
The selection score establishes neither a positive declaration nor a zero.

### Zero-Occupancy Side Chains

By default the reader keeps selected coordinates with zero occupancy. Set
`omit_zero_occupancy_sidechain_heavy_atoms=True` on `StructureIngressOptions`
for `process_structure()` to treat eligible positions as missing.

The option runs after alternate-location and residue-variant selection. It
checks for an explicit zero in the input field, even when the atom has no
alternate location. Blank or unspecified fields and nonzero values that round
to zero are not declarations of zero. The reader does not fall back to another
alternate when it withholds the selected coordinate.

The option covers standard polymer side chains attached to the backbone only
at `CA`, with `N`, `CA`, `C` and `O` present and none declared zero. A hydrogen
is withheld only if it is also explicitly zero and its parent is withheld.
Whole-zero residues, backbone and terminal atoms, Pro rings, and retained
non-polymers are outside this option's scope.

Ingress refuses ambiguous source records rather than guessing which coordinate
carried a zero. It also refuses a projection that would remove a declared connection
(including `CONECT`) or charge, affect a declared side-chain link or nonzero
side-chain charge, leave a retained hydrogen without its parent, or disconnect
a retained template fragment. Applying the option does not request repair.

The withheld coordinates are excluded from the active source observation.
Inspect their history in `structure.provenance.ingress.zero_occupancy_omissions`:
`None` means the option was not applied, and an empty tuple means it was
applied without omissions. This history describes the original source, not
the current atom inventory. A canonical structure without that history
requires re-reading the original input to apply the option. Reusing a
structure with a receipt never removes a rebuilt atom a second time.

If you also [request backbone reconstruction](how-to.md#rebuild-zero-occupancy-backbone-atoms),
a successful backbone fit lets the workflow reconsider that residue's zero
side-chain atoms. A formal charge, retained bond or dependent atom that rules
out removal leaves the side chain in place. The issue names the residue; the
successful backbone repair is retained.

### Whole Zero-Occupancy Residues

Set `omit_zero_occupancy_polymer_residues=True` on `StructureIngressOptions`
to withhold isolated, internal standard polymer residues with only explicit
zero occupancies. This is independent of the side-chain option. All atom
records at the slot in the first model must declare zero, including H/D/T and
discarded alternate locations. Both flanks must have positively declared
`N`, `CA`, `C` and `O` and follow the source polymer sequence through the
slot. This option leaves terminal residues and consecutive zero-occupancy
residues in place. It also keeps coordinates if the path contains an
insertion code or the sequence evidence is ambiguous or conflicting.
An otherwise eligible omission that would discard a declared connection or
formal charge is refused.

The reader does not align incomplete PDB coordinate records to `SEQRES`.
An unmodeled residue or an extra record in the same chain, such as water,
can prevent an exact match and leave a zero-occupancy residue in place.
For mmCIF, the reader checks the declared sequence position, subchain and
entity labels on the original atom rows for agreement with the polymer path.

Inspect the original residue ID, component, flanks and withheld coordinates
in `structure.provenance.ingress.zero_occupancy_residue_omissions`. An empty
tuple means the policy ran without omissions; `None` means it did not run.
The original coordinates are not used for repair. To fill a recorded gap,
request an explicit span reconstruction matching its slot and flanks and
provide a donor of the same component with positive occupancy on the heavy
positions used for the insertion and the backbone fit.

The in-memory record prevents geometrical peptide adjacency across the
recorded gap. Coordinate exports contain neither the withheld atoms nor that
history. A fresh read can still treat unusually close flanks as geometrical
neighbors even without a C-N topology bond. To retain the source gap
semantics, continue with the returned structure or reread the original input
with the option enabled.

To withhold two or more consecutive residues, set
`omit_consecutive_zero_occupancy_polymer_residues=True`. The reader checks
the whole interval between residues with positive backbone occupancies.
A single deposited atom can identify a residue if its component and place
in the polymer are unambiguous. Every deposited atom in the interval must
explicitly report zero occupancy. If any atom fails that test, all the
residues stay in place. The reader also keeps them if an attachment is
uncertain within the interval or at either end. A decoded connection or
explicit charge on an otherwise eligible residue fails the read. Without
PDB SEQRES, the reader checks the original consecutive slots, ordinary residue
numbers and chain breaks; when sequence labels are available they must agree.

For each omitted interval, `consecutive_zero_occupancy_residue_omissions`
records both flanking residues and the original atoms in residue order.
`None` means the option was off; an empty tuple means no interval qualified.
Enable both whole-residue options to cover isolated and consecutive residues.
Neither creates an unobserved-sequence declaration or requests a peptide cap.

To restore the omitted residues, request the entire interval with its original
flanks and a donor of the same residue sequence. All inserted heavy atoms and coordinates
used in the fit must have positive occupancy. A donor can still lack a
side-chain atom. A successful fit connects the peptide; it does not establish
the conformation of the unobserved loop or exclude clashes with its surroundings.

If a chain carries a generated peptide cap and an unrestored omission, PDB
and mmCIF export raise `StructureSerializationError` rather than publish the
withheld residues as missing from the deposition. Restore the interval before
exporting that chain, or keep working with the in-memory structure. An open
interval on a different chain does not prevent export of the cap.

## Original Chemistry Observations

The selected input is retained at `structure.provenance.ingress.observation`.
It keeps normalized selected atom identities, coordinates, reported charges, and
explicit connections, including observed H, D, and T. Repair can remove or recreate an
atom without erasing that observation. Original labels stay original even if
the current structure renames an atom.

An explicitly reported charge of zero differs from an unspecified charge.
PDB output uses `0+` for an explicit zero. For example, if two rows for
the same atom report occupancy 0.40 with a blank charge and 0.60 with
charge zero, selecting the higher occupancy preserves zero. Selecting
the lower occupancy leaves the charge unspecified.

If both rows in this example have the same altloc, element and parsed
occupancy, the reader cannot tell which charge field belongs to the
selected atom. The topology leaves its charge unset and the source
observation lists it in `ambiguous_formal_charges`. Two blank charges
leave it off that list; two explicit zeros establish neutrality.

When a run fills an unset charge at one of these ambiguous sites,
`process_structure` adds an `AMBIGUOUS_SOURCE_CHARGE_ASSIGNED` info
issue to the final result. It names the atom and reports the assigned
charge, including zero. The notice does not affect branch ranking.
Passing the result back in with that charge still assigned does not
repeat the notice.

Missing source hydrogens do not show that a residue is neutral or
deprotonated. Connections and their reported semantics are evidence,
not a guarantee that the source chemistry is valid.
See [Topology Bond Policy](topology-bond-policy.md#source-bond-orders).

Passing a repaired `ProteinStructure` back into the workflow keeps its original
observation; generated atoms do not become source observations. Manually built
structures may have no observation. Output files describe the current structure,
not the original snapshot. Reading an exported file starts a new observation;
PDB and mmCIF output do not archive the processing history.

### Deposited Peptide Boundaries

`observation.deposited_peptide_boundaries` distinguishes an end of the declared
construct from a peptide N or C where the declared sequence continues through
missing coordinates. In mmCIF the residue must have a consistent position in its
deposited polypeptide instance. In PDB every alignment of the observed residues
to the chain's complete SEQRES must agree. A numbering jump, a TER record, or a
coordinate removed by a retention or occupancy policy does not establish a gap.
An unclassified port has no entry.

PDB SEQRES has no residue addresses. For a repeated segment, a file with
explicit mmCIF sequence positions can therefore establish a gap that its PDB
counterpart cannot. REMARK 465 is not used for this classification.

These entries describe the input sequence, not the current bonds or terminal
chemistry. For example, a port at a sequence gap can still have a declared
attachment. If a PDB CONECT row mentions that port but its partner cannot be
identified, the observation records it in `unresolved_conect_ports`. Neither
observation adds atoms or changes how termini are repaired.

## Canonical Residue Roles

Each source residue slot receives one canonical role before
`StructureConstitution` is constructed:

- polymer
- retained non-polymer
- water

The polymer, ligand and water collections and `ResidueSite.is_hetero` reflect this
decision. Completion, topology, diagnostics, and ligand handling must not
reclassify residues independently.

For structures built through the Python API, `StructureConstitution` takes
membership in `chains`, `ligands` or `waters` as the role and normalizes `is_hetero`
accordingly. Supplied member objects are not mutated. This does not classify
components chemically or infer missing connections.

### Keeping Selected Waters, Cofactors and Ions

By default both readers and workflows discard water. Direct readers keep other
non-polymers by default; workflows drop them. To change either default or select
individual sites, pass the same retention policy to the reader or workflow:

```python
from protrepair.io import NonPolymerRetentionPolicy, ResidueRole, RetentionAction, RetentionRule
from protrepair.io.ingress_policy import StructureNormalizationPolicy
from protrepair.structure import ResidueId
from protrepair.workflow.contracts import StructureIngressOptions

keep, drop = RetentionAction.KEEP, RetentionAction.DROP
retention = NonPolymerRetentionPolicy(
    water_default=drop, other_default=drop,
    rules=(
        RetentionRule(keep, role=ResidueRole.WATER, chain_ids=("A",)),
        RetentionRule(drop, role=ResidueRole.WATER, residue_ids=(ResidueId("A", 301),)),
        RetentionRule(keep, component_ids=("HEM", "ZN")),
    ),
)
reader_policy = StructureNormalizationPolicy(non_polymer_retention=retention)
workflow_ingress = StructureIngressOptions(non_polymer_retention=retention)
```

This example keeps chain A waters except A:301, plus heme and zinc. Rules see
the residue selected after alternate-location and component selection. All
selectors on a rule must match; the last matching rule wins. A final
`REJECT` stops the read. A rule cannot change polymer membership.

Kept waters have their own `constitution.waters` collection. Reading an
export again requires the retention policy again. If mmCIF identifies water
by entity but PDB cannot identify it by component name, use mmCIF for output.

During repair, retained waters stay at their input coordinates and outside
the protein force field. A candidate that introduces a water clash or
increases penetration for the same atom pair relative to the input or the
preceding structure is withheld. The comparison allows 0.000001 angstrom
of numerical noise. Improving a different pair cannot offset the clash.
This stationary check does not jointly refine water or prepare solvent boxes.

### Evidence Precedence

Ingress applies evidence in this order:

1. Water identity is excluded from both polymer and retained-ligand buckets.
2. A residue `entity_id` that resolves to a declared mmCIF/Gemmi entity is
   authoritative. Polymer entities remain polymer even when `group_PDB` is
   `HETATM`; non-polymer and branched entities remain retained non-polymers even
   when the component is chemically peptide-compatible.
3. Without a declared entity, an `ATOM` residue is a polymer anchor. If one
   microheterogeneous slot mixes that anchor with an unsupported `HETATM`
   component, ingress rejects the contradictory role instead of selecting a
   role by occupancy.
4. An entity-less `HETATM` slot is a polymer candidate only when every
   component variant is a standard residue or a bundled peptide-linking
   nonstandard component. It becomes polymer only when residue numbering
   places it next to known polymer context in the observed chain-slot order or
   a source-explicit inter-residue covalent/unknown C-N connection links it
   into that context. Insertion-code adjacency is conservative: blank-to-`A`
   and immediately successive one-character codes are neighbors, while
   distant codes are not. Resolution is transitive across consecutive
   candidates. A source-explicit C-N link between two candidates is sufficient
   linkage evidence even when no `ATOM` anchor survives; an intra-residue C-N
   record is not polymer evidence.
5. Unsupported, isolated, or otherwise unresolved `HETATM` slots remain
   retained non-polymers.

Gemmi's residue-level `entity_type` is not authoritative by itself when no
declared entity exists. PDB parsing derives that value from `ATOM`/`HETATM`, so
treating it as independent evidence would reproduce the ambiguity this policy
removes.

An entity-less PDB chain made entirely of peptide-compatible `HETATM` residues
without explicit C-N links remains retained non-polymer content. Chemistry
support alone is not evidence that a component occupies a polymer chain slot.

Existing peptide caps supply context only at their open ends: `ACE.C` can
link to the next backbone N, and `NME.N` can link to the preceding carbonyl
C. The NME methyl carbon (`C` or `CH3`) is not an outgoing peptide site.
A cap's closed end cannot promote a neighboring `HETATM` residue into the chain.

On linked NME with a methyl atom named `CH3`, newly placed hydrogens use the
legacy names `H` on the amide nitrogen and `HH31`, `HH32`, and `HH33` on
the methyl carbon. Existing methyl hydrogens may use `H1` through `H3` or
`HH31` through `HH33`, but two names cannot occupy the same methyl position.
Existing atom names are unchanged.

Hydrogen completion supports linked NME with methyl atom `C` or `CH3` in a chain
or under `LigandPolicy.KEEP` with a typed covalent link or an already
resolved bond. It adds one amide H and three methyl H when all four are
missing, without changing existing H/D/T.

Under `KEEP`, hydrogen preparation can also resolve a PDB `CONECT` attachment
from retained ACE or NME to a polymer backbone. The declared atoms must be
the selected endpoints, in consecutive source slots in the same chain
segment without an intervening `TER`. The source C-N distance must be
greater than zero and at most 1.8 angstroms. The attachment must agree with
the cap and backbone chemistry and have no competing source declaration.
A `CONECT` record inside a later model cannot establish first-model chemistry.
`CONECT` does not itself report a single bond. Reading the file retains the
declaration without resolving its chemistry; hydrogen preparation resolves
it only after validation. This does not change residue roles or `DROP`.

## Egress Projection

Canonical role controls the emitted entity type: polymer residues emit polymer
entities, while retained residues emit non-polymer entities. Record spelling is
a separate format projection. Standard polymer components use `ATOM`; bundled
or peptide-linking nonstandard polymer components use `HETATM`; retained
non-polymers use `HETATM`. Unknown polymer components retain the existing
`ATOM` fallback because ingress has no source-record provenance axis for
reconstructing their original spelling.

This preserves the conventional PDB spelling of SEP, TPO, PTR, and MSE without
moving those residues back into the ligand ontology.

Exported PDB files write a `LINK` alongside `CONECT` for retained cap
attachments that hydrogen preparation resolved from the qualified source
records above. This preserves the resolved attachment when PDB export puts
retained residues after the polymer. An unresolved attachment is not promoted
on export; rewriting the source before preparation may lose the original slot
order needed to resolve it.

When an attached ACE or NME is retained, the writer can preserve the flank's
deposited polymer sequence across a second write and read. The cap stays
outside the biological sequence. mmCIF also retains the assigned sequence
positions and author numbers for missing residues when the address table
agrees with the deposited sequence. If filtering
removed an originally observed polymer residue, a deposited cap does not
cause that residue to be reported as a gap in the exported sequence.

Dropping an attached cap removes its atoms and bond. The in-memory result
remembers which cap occupied the port when the input identifies a single
local attachment. Proximity alone, a link to a different crystal image, or a
conflicting connection cannot identify the omitted cap.
