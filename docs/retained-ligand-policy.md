# Retained-Ligand Chemistry Policy

Retained non-polymers include ligands, cofactors, and other non-polymer
components that remain in the canonical structure. Their coordinates are
preserved unless a selected transformation has explicit authority to change
them.

## Chemistry Resolution

ProtRepair resolves retained-ligand chemistry in this order:

1. explicit chemistry evidence supplied at ingress
2. an active component template that supports the requested preparation
3. a registered coordination family, when its scaffold and site are supported
4. RDKit fallback inference for components without a full active chemical
   reference, when fallback is allowed

A named SMILES override must match the retained heavy atoms before workflow
execution. Invalid SMILES or atom mappings raise `ValueError`. A named
dictionary assignment has separate file, address and chemistry checks.

Retained templates include their declared H on atoms named `N` or `OXT`.
Those names do not make a cofactor part of a polymer backbone. Polymer H
preparation applies its own backbone and terminal rules; retained preparation
uses the selected component state and its existing connection checks. This is
dictionary-backed preparation, not pKa prediction.

### Named Component Dictionaries

A caller-supplied PDBx CCD definition describes one connected, closed-shell
covalent molecule with at least two heavy atoms and its full hydrogen inventory.
The reader checks named elements, charges, bond orders, aromaticity and declared
R/S and E/Z stereo. An absent atom-charge column defaults to zero; an unknown
atom charge is an error. Ideal coordinates are not placement targets.
Supply a local file; ProtRepair does not fetch dictionaries.

Assign the definition to one retained occurrence using the
[ingress API](public-api.md#ingress-options). A missing target or a different
component at that address is a request error. Once the address matches, an
incompatible heavy scaffold, source or current attachment, observed H/D/T, charge
or pose leaves that site unprepared. The issue identifies the selected chemistry
and the cause. Other sites can still be prepared. A declared external chemical
partner rules out the isolated model even if ingress excluded the partner.

On a compatible site the hydrogen-completion goal adds the missing dictionary
H names and publishes the corresponding bonds and charges. Observed H/D/T
keep their coordinates and names. The repair event identifies model-assigned H
and their parents. A complete H count alone does not establish that the selected
graph was accepted. Supplying a graph does not make the ligand movable in a
force field. Reapply the assignment when processing an exported structure.

### Matching a SMILES to a Residue

Use [`SmilesAssignment`](public-api.md#ingress-options) when you know the
protonation state of one retained molecule but do not have its atom-name
correspondence. It accepts a complete, isolated, connected, closed-shell
nonmetal molecule. The assignment does not select a residue for retention or
grant permission to move its heavy atoms.

Several mappings are harmless if they give the same chemistry on the deposited
atoms. For instance, exchanging the two ends of glycerol does not change which
named atoms should bear H. Exchanging the two oxygens of a carboxylic acid
*does* change which atom gets the proton. A reported carbonyl bond order or a
distance-compatible, explicitly bonded H can distinguish them. Proximity alone
does not pick the protonation site. Existing H/D/T must each have a compatible
parent and keep their names and coordinates during hydrogen completion.

For terminal, unprotonated oxygens on the same center, exchanging a single
bond to O(-1) with a double bond to neutral O is an allowed resonance
convention when it preserves stereo. ProtRepair uses one reproducible,
model-assigned localization that respects declared charges and bond orders.
A SMILES assignment can replace a template-inferred order between the same
two heavy atoms. For example, a reported negative charge on a sulfate oxygen
takes precedence over the template's double bond. A reported double bond
does not change. If a stored order differs from the assignment, the site must
be prepared before it can serve as fixed context for force-field refinement.

Malformed SMILES and a missing or dropped target are request errors. A
chemical mismatch, ambiguous mapping, unsupported notation (including atom
maps or isotope-labelled query atoms), or incomplete search leaves the site
unchanged. Other sites can still be prepared. If the issue reports ambiguity
or a search limit, supply an ordered atom-name override or a named CCD.
Component-dictionary rows in a coordinate mmCIF are not treated as deposited
site bond orders.

### Retained Amino Acids

Retained standard amino acids and the H-capable CSO, HYP, MSE, PTR, SEP and TPO
components share polymer free-terminal and standard side-chain catalogs and
preparation defaults.
Membership does not change. Both current and original N/C boundaries must permit
free termini; unexplained relationships are not treated as missing peptide bonds.
Explicit chemistry and caller-supplied templates keep their existing precedence.
SAH, SAM and other cofactors do not enter this path merely because their atom
names or a substructure resemble an amino acid.

A missing connection record alone does not establish a free terminus. If a
current N or C lies within the existing 1.8 angstrom peptide C-N maximum of
another residue's named heavy C or N, respectively, that terminal site remains
unresolved. This withdraws an isolation assumption without adding a bond or
changing membership. Other admitted sites may still be prepared; current
coordinates are reassessed after geometry changes.

In both polymer and retained amino acids, an existing H-bearing site prefers
compatible catalog states with the same per-parent H counts before preparation
defaults. A valid neutral amine is not protonated merely because another H could
be missing. Source constraints, known charges and physical requirements still
take precedence, and compatible applied choices keep their existing authority.
This is a state-selection preference, not a declaration that missing source
charges were explicit zero. H generated by an applied choice does not become
new source evidence for a different state after an H is removed.

When no valid H-bearing match supplies a preference, the shared convention selects
protonated free N and deprotonated free carboxyl termini, charged ARG/LYS,
deprotonated ASP/GLU, and the existing neutral-HIS environmental preference.
PRO/HYP use generated N-H names H1/H2, while compatible source aliases and H/D/T
identities survive. Existing H, explicit neutral charges and reported bond orders
constrain selection; original atom identities and coordinates remain protected.
HIS environmental selection considers admitted retained sites, but a requested
polymer HIS ratio remains chain-scoped. KEEP workflows can therefore select a
different neighboring HIS tautomer.

The selected site graphs drive H inventory, generation, charges, topology and
readiness. RDKit supplies only H coordinates on fixed heavy atoms, not a new
chemical graph. Nonstandard ionizable body groups retain their component state;
for example, the phosphate state of SEP/TPO/PTR is not predicted from pH.
This is a preparation convention, not a general pKa or solvent model.

Missing heavy atoms or unresolved sites do not suppress independent admitted
updates. Such a residue still has indeterminate whole H coverage and an
`unresolved_retained_hydrogen` reason; it is not ready for local refinement.
After the admitted updates have been consumed, indeterminate coverage does not
request another identical H action. H generation does not reconstruct missing
heavy atoms. Wider nonstandard graph preparation and arbitrary retained peptide
products remain unsupported by this path.

### Known References Without Preparation

The same read-only comparison also covers polymer components with a full active
reference but no admitted H preparation. Their coverage is indeterminate unless
existing H match the reference body and allowed terminal states under the actual
peptide boundaries. A linked C terminus may omit the reference acid OXT and its H;
an ester OXT is not omitted. Supported terminal sites are checked by exact H
parent counts, known charges and bond orders, not by a preparation default.
Unknown boundaries, unexplained external links and source conflicts remain
indeterminate. Missing H do not select the dictionary's protonation state.
Independent admitted backbone updates remain available, but cannot certify the
whole residue. Unmet requested H goals report one current
`unresolved_polymer_hydrogen` warning per such residue with blocking scopes and
reasons. Read-only completeness does not admit topology completion or refinement.

A full component reference is chemical knowledge, not permission to infer a
replacement graph or a promise that H coordinates can be generated. If the
active reference has no admitted preparation, ProtRepair preserves the residue
and blocks coordinate/proximity inference for H completion and H expectations.
This restriction applies even when fallback is enabled. Compatible explicit
chemistry evidence and caller-supplied H-capable templates remain available.

H need comes from the active reference, not from whether inference succeeds.
An isolated component can be checked against that reference without adding
H to the structure or publishing chemistry. Validation requires a complete named
heavy scaffold, matching elements, compatibility with known source/current
charges and connectivity, a supported reference graph, and compatible declared
pose stereo. Original external links
and excluded coordination cannot be hidden by removing their current endpoints.

Every H/D/T must have an interpreted local heavy parent. Source connectivity
takes precedence; a connectivity-only CONECT constrains the parent but does not
declare a chemical order. Without a connection, a reference H name can identify
its parent if that parent is among the nearest heavy atoms of the same residue,
with finite comparison distances. Exact distance ties including the named
parent are allowed.

Different or exchanged H names need not block an otherwise compatible input.
When naming cannot establish a parent, ProtRepair can interpret a unique nearest
local heavy atom using temporary H prepared from the same reference graph on
fixed current heavy coordinates. The source H-parent length must agree with a
prepared H length under the retained source-H compatibility tolerance (0.35 A
length deviation). This is not a radius-sum distance limit or heavy-graph
inference. Ambiguous parents and incompatible lengths remain indeterminate;
parents are never chosen merely to fill the reference's H counts. H/D/T identity
comes from the atom element, not a guessed name prefix. Source atoms, names,
coordinates and bonds are unchanged; geometric correspondence does not assert
an original connection.

There is no global H-parent distance bound: an already accepted name- or
connection-based parent is not subjected to the prepared-length check. A remote
H whose reference-name parent remains nearest can still pass naming validation.
An absolute distance bound is deferred until actual source-input distributions
support a generally applicable rule; this is not H-geometry validation. Per-parent
multiplicities determine `NONE`, `PARTIAL` or `COMPLETE` only after these checks.
Missing heavy atoms, ambiguous parents, unsupported references or different
source states leave coverage indeterminate (`None`) when H are present. A
reference declaring H still establishes `NONE` when no H are present. If that
H-free input cannot be validated, its diagnostic retains the unavailable
preparation reason; completing heavy atoms alone does not enable H generation.

Original atoms, coordinates and topology remain unchanged. This check does not
select another protonation state, repair H geometry or certify FF readiness.
Declared stereo uses the existing pose policy: unassigned geometry is not
opposite stereo, and the check is not an independent H-orientation test.
Indeterminate H coverage is not itself a chemistry contradiction. The separate
source-charge and bond diagnostic still compares against the literal template.
It can flag an alternative protonation state, including a zwitterion, as well as
a real charge conflict. State-aware validation of those differences is not
supported by this safeguard.

Requested H completion reports one current `unresolved_retained_hydrogen`
warning per incomplete or unverifiable residue, including when no transformer
runs. Verified complete inventories need no H-preparation warning. Whole-structure
H goal outcomes include blocking residue scopes and the reason; repeated
prerequisites do not increase this diagnostic's branch-score burden. Read-only
verification does not admit H generation, topology repair or local refinement;
these require their existing preparation and realization support.

This reduces automatic preparation relative to 0.2.0, including some components
whose inferred body chemistry happened to match the reference. In 3CF, for
example, proximity inference could add four H to an already complete ten-H
input by missing its nitrile bond. A compatible complete input can now satisfy
the H goal unchanged; missing H remain ungenerated with an explained unmet goal.
Wider dictionary-graph preparation and alternative-state selection remain
unsupported rather than delegated to a geometric fallback.

## Connectivity And Existing Hydrogens

A source CONECT record can identify two connected atoms without declaring a bond
order. After validating the ligand chemistry, ProtRepair fills missing bond
attributes from the selected template, override or RDKit inference. The source
record and its reported attributes remain separate from the resolved graph.
An explicitly reported order or relationship is not silently replaced.

A complete H inventory does not necessarily have a complete bond graph. In that
case, the planner can select a topology-only transformer. It checks H attachment
against the admitted chemistry and publishes compatible bonds without moving,
renaming or replacing atoms, including source H isotopes. Matching the total H
count is not enough: each H needs a compatible local heavy-atom anchor, without
extra covalent attachments to another H or another residue. Source hydrogen bonds
and metal coordination records remain separate from covalent H attachments.

Hydrogen correspondence uses compatible local parent groups before comparing
coordinates. This preserves existing H/D/T identities without considering every
hydrogen pair in a large ligand. Ambiguous attachments do not become evidence
of chemical completeness. If a required correspondence cannot be found within
the per-residue resource bound, the attempt reports the reason and leaves the
residue unchanged; it does not discard source hydrogens to continue.

Declared source H attachments remain preservation constraints. Model-derived
parents can guide correspondence when their H counts fit the admitted chemistry;
incompatible model groups can be reassigned without replacing source atoms. If
nearest-pair matching is incomplete, bounded augmenting paths look for a complete
compatible assignment before refusing the residue. This is identity matching,
not a protonation selector or a global geometry optimization.

If the proposed graph contradicts a source connection, that ligand stays
unchanged and receives a chemistry diagnostic. Other ligands can still be
prepared. Local FF readiness reports unresolved chemistry, missing heavy-atom
topology and missing H topology separately.

### Connected Components

An isolated template or residue-local SMILES does not describe a covalent
adduct. Every external covalent-like or untyped edge must be explained by
the selected chemistry, regardless of its provenance. Unsupported attachments
leave the residue unchanged with a diagnostic rather than adding the isolated
component's H inventory. Typed hydrogen bonds and metal coordination are not
covalent substitutions; preserving them does not certify a coordination site.
These connection checks inspect relationships already present in canonical
topology; they do not infer missing external bonds from spatial proximity.

An HET-only peptide without declared entity or linkage evidence can remain
retained under the [ingress policy](ingress-policy.md#canonical-residue-roles).
Its template H follows that declared graph; completion does not recover the
missing peptide links. RDKit readability alone does not establish that those
links are present. Retained contacts require the ligand-inclusive clash scope;
the default clash scope excludes them.

For a complete neutral aldehyde scaffold, one deposited carbonyl `C`--polymer
backbone `N` single link can select an acyl-amide application. The carbonyl H
is absent from that application; the methyl H inventory is retained. Existing
carbonyl H, conflicting charges, ambiguous links or unsupported partners are
not removed to make it fit. The original isolated template remains available
when there is no covalent attachment.
The polymer N must have no other external covalent or untyped attachment;
an existing peptide bond is not displaced to admit a cap.

The topology/H transformer realizes the admitted external order and preserves
the source link metadata. Readiness requires that realized graph, and polymer
N chemistry recognizes the cap only after its neutral acyl-amide graph exists.
An unresolved deposited link alone is not enough. Canonical CYS SG--SG
disulfides retain their no-thiol-H inventory; mapped evidence must describe a
compatible neutral terminal-thiol precursor.
Both sulfur endpoints must have compatible source charges and no competing
external covalent or untyped attachment at SG. Links at another atom on the
partner residue do not consume the sulfur's attachment site.

### Explicit Coordination Chemistry

Mapped SMILES can describe covalent bonds and directed donor-to-metal bonds in
the same component. ProtRepair keeps those relationships separate: a dative
bond does not consume the donor's covalent valence. An untyped source connection
can acquire a compatible selected relationship while retaining its original
metadata. An explicitly covalent declaration is not silently changed to dative.

Retained nitrogen preparation supports unprotonated aromatic N with two carbon
neighbors for Fe, Zn, Cu, Co, Ni, Mn, Cd and Hg, and primary sulfonamidate
`NH(-1)` for Zn. These are bounded preparation capabilities, not a complete
catalogue of chemically possible donors. Active templates, mapped overrides and
fallback inference must fit the admitted donor chemistry and preserve current
and original H/D/T, known charges and declared partners. Unsupported donors or
missing original partners leave that residue unchanged. Generated donor H can
use a validated partner position as a placement anchor; this does not move the
heavy atoms or authorize moving deposited H.

Standard polymer sites have their own rules. Typed HIS coordination excludes H
on the donating ring N. Supported ASP/GLU oxygen and linked peptide carbonyl
coordination do not select an acid/anion state. Coordinated CYS can retain
source-supported thiol or thiolate chemistry. With one typed `SG--HEM.FE` link,
polymer preparation prefers thiolate (`SG -1`, no sulfur H) when the active HEM
template is stock-compatible and its complete heavy scaffold preserves the
original atom identities. Source H/D/T or a known neutral sulfur charge instead
selects neutral thiol. Other admitted metal partners, incomplete or custom HEM
chemistry supply no default; without source evidence or an explicit choice,
sulfur protonation remains unresolved.

This removes the neutral thiol default at non-heme metal sites, including Zn--CYS.
With neither source H nor known SG charge, preparation adds no HG, leaves SG
charge unknown and warns for each unresolved residue. Unresolved sites do not
contribute an expected H inventory, so the H goal can still be satisfied; that
does not certify their protonation. Local refinement refuses an execution region
containing an unresolved polymer microstate, including fixed context residues.
For example, in 6NBB, selecting A:46 also includes unresolved A:174 and is refused.

For a standard polymer CYS you can [request a side-chain charge](how-to.md#set-the-protonation-of-one-site):
`-1` for thiolate or `0` for thiol. The request must agree with source
evidence and the site's attachments. Without a request, input declarations
can also determine the chemistry:
`SG -1` selects thiolate, while `SG 0` or source H selects neutral thiol.
For PDB input, charge columns 79 and 80 accept `1-` for thiolate and `0+` or
`0-` for explicit zero; a blank field is unknown, not neutral. Supplying HG is
another way to specify a thiol. In mmCIF, use `-1` or `0` in
`_atom_site.pdbx_formal_charge`.
Contradictory charge and H are reported as conflicts.
Resolving protonation alone does not establish metal-site force-field support.

This is a preparation convention, not a universal rule for heme proteins:
[neutral thiol ligation has experimental support](https://doi.org/10.1073/pnas.0737142100).
Saved compatible choices retain their authority; resetting a choice reconsiders
the original evidence and current preparation preferences. Ordinary uncoordinated
CYS keeps its existing H placement path. None of these rules estimates pKa or
metal oxidation state.
Multiple HIS ring donors or unsupported donor/partner combinations remain
unresolved rather than forcing the standard site into a different chemistry.

Readiness checks the selected coordination relationships even when all H are
already present. The H or topology-only transformer publishes the admitted graph
without losing source connection metadata. This does not establish metal-site
force-field support.

### Automatic Coordinated-Component Preparation

For components without an active template or explicit override, a packaged
catalogue supplies finite mapped alternatives for IMD, PIM, CPZ, HME and AZM.
Component codes select chemical data; the same scaffold, donor and source checks
apply to each family. External donors need a supported typed coordination
relationship. The process does not infer missing partners from distance.
This preparation also applies when organic RDKit fallback is disabled.

The complete heavy scaffold, elements, declared stereo, original and current
H/D/T attachments, known charges and reported bond orders must agree with an
alternative. Other registered site members and supported polymer partners also
constrain that choice. A contradictory or unsupported recognized site stays
unchanged with a diagnostic; it does not fall through to organic inference.
Explicit mapped evidence and active component templates retain precedence.

Preparation first prefers compatible neutral bound imidazoles and deprotonated
HME propionates. These are preparation defaults, not pKa predictions. It then
publishes the H inventory, bonds and atom charges shared by the remaining
metal-state alternatives for that ligand chemistry, not the intersection of
every catalogue state. In particular, HME's Fe(II)/Fe(III) alternatives do not
assign an unknown Fe charge. A source-assigned charge is retained when
compatible, and a native H-placement representative cannot publish its
otherwise unresolved metal state. The result carries a coordinated-preparation
informational diagnostic, not an external-override or organic-fallback label.

The HME catalogue fixes negative pyrrole charges at `NA` and `NC`. Other
placements, including `NB`/`ND`, are not normalized and may be refused even when
they describe chemically equivalent forms. Carboxylate alternatives do not
extend that coverage to macrocycle resonance representations.

The ligand catalogue and the polymer heme--CYS preference are separate chemistry
decisions. A complete H inventory does not validate the metal site's protonation,
oxidation state or potential; a source-supported neutral heme-bound CYS may still
retain its sulfur H.

Fresh readiness checks the realized H, charges and typed relationships, including
when no new H is needed. Supported ligands can supply a fixed passive calculation
graph even with organic fallback disabled; coordination is not converted to a
covalent FF bond. This path does not authorize movable template-less ligands,
metal optimization, or oxidation/spin-state prediction. A broader predictor or
metal potential would need a separate chemistry and execution contract.

H completion does not guarantee that a proximity-only PDB parser will infer the
same graph: it can still misread heme N--Fe relationships as covalent bonds.
Topology-preserving RDKit export also requires an assigned metal charge; this
preparation does not invent one to make export succeed.

### Atomic Ions

A retained single metal or halogen atom has a zero-H inventory, even when organic
RDKit fallback is disabled. Its charge stays as supplied, including unknown;
zero-H applicability is not an oxidation-state assignment. If H/D/T accompanies
that heavy atom, a molecular template or mapped evidence is needed. The atomic
rule does not invent a hydride or hydrogen halide, or hide source atoms removed
from the current inventory.

### Glycosidic Links

An explicit single covalent link can select a pyranose product inventory.
The selected component graph must contain one saturated six-membered sugar
ring and an aldose-like anomeric carbon with declared stereochemistry.
The donor's leaving hydroxyl is replaced by the deposited partner: a neutral
aliphatic alcohol oxygen on another supported pyranose or on a polymer residue
(for example Ser OG or Thr OG1), or polymer ASN ND2. An occupied
acceptor oxygen receives no hydroxyl H; linked ASN receives one amide H rather
than two. Methyl glycosides can act as acceptors, but not as donors through
their anomeric O--methyl group.

Sugar roles come from the selected graph, not the component ID or atom names.
An alcohol acceptor must have its carbon neighbor in the structure, and the
donor must retain the two ring neighbors of its anomeric carbon. Neither
proximity nor an untyped connection establishes substitution. N-linked
preparation uses the standard ASN ND2 carboxamide.
The bundle includes NAG, MAN, BMA, FUC, FUL, GAL, GNX and IDY; a compatible
user template uses the same path. FUC and GAL use their
[CCD](https://www.wwpdb.org/data/ccd) graphs and ideal coordinates, without
component-specific placement rules. Isolated templates retain their original inventories.
The active library supplies the precursor graphs. A CCD explicitly assigned to
one occurrence selects an isolated molecule: if it conflicts with an O-link,
neither end uses the library to bypass that choice. BGC and A2G precursors are
not included in the bundle.
Both preparation and readiness use the linked product's heavy atoms, H,
charges and bonds. Local FF context retains covalently connected partners as
fixed atoms even when they lie outside the spatial shell; it does not enlarge
the requested motion. This rule also applies to disulfides and other admitted
non-peptide covalent links, so local refinement that previously failed at such
a boundary can now run.

Admission is residue-local. It checks the residue's scaffold and actual 3D
orientation, including the donor's substituted partner, and the chemistry and
exclusive occupancy of both ends of each incident link. New stereocenter H is
checked before publication. A stereo error or unrelated missing substituent in
another residue does not veto an otherwise supported product. An ambiguous
link, incompatible endpoint or unknown partner role still blocks preparation
at that link.

If the donor's anomeric hand is inverted or indeterminate, preparation of the
donor is refused. When the bond and both endpoint inventories are established,
the acceptor oxygen still has zero hydroxyl H: either hand occupies the same
oxygen valence. This alone cannot make the donor ready for refinement.

Original leaving atoms, excess source H/D/T, incompatible charges or
contradictory geometry are not removed or moved to make a link fit.
On a newly occupied hydroxyl, only neutral, non-source protium can be removed.
D and T are preserved even if the caller added them after reading the structure.
If an ASN link cannot be interpreted, its ND2 H inventory stays unresolved;
independently known CA/CB hydrogens can still be added. Readiness remains
partial rather than treating that known subset as complete.

This is not general carbohydrate reconstruction. Missing heavy atoms, absent
or untyped links, furanose/ketose donors, ambiguous rings and other acceptor
families remain unsupported. Proximity alone does not establish a glycosidic
link. Covalent-adduct preparation also remains unsupported by this resolver.
The link admission checks above remain stricter than isolated-template H
placement. For the latter, see [Carbon with one missing H](#carbon-with-one-missing-h).

### Carbon with one missing H

For a neutral carbon with one template H and three single bonds to observed
heavy atoms in the same residue, ProtRepair places H on the open side of all
three bonds. The direction makes equal angles with the three bonds; the C-H
length comes from the selected template. If the named heavy neighbors of a
declared stereocenter have the opposite hand to the template coordinates,
the H goal reports a `chemistry_contradiction` warning. It keeps the heavy
coordinates and component name. For example, it does not rename MAN to BMA.

For file input, all four heavy sites need positive occupancy declarations.
Clearing the input observation does not turn the remaining numbers into
declarations. For a ligand constructed directly in memory without an
input observation, the caller can instead supply the four heavy positions
with positive occupancies. A computed point alone does not qualify.

ProtRepair compares the three unit bond vectors with the template, allowing
either hand. It chooses a side only if the fit error is smaller than the
smallest perturbation that would make the observed directions coplanar.
When the frame does not distinguish the two sides, ProtRepair reports the
missing C-H and places the other supported hydrogens on the same ligand.
For example, the neutral CMP template calls for 12 hydrogens. In each of
the three CMP molecules in 1HW5, the bonds at `C1'` do not determine a
side for `H1'`, so ProtRepair places the other 11.
H coverage stays incomplete and blocks force-field refinement of that
ligand. Repeating completion on unchanged coordinates leaves the site alone.

A compatible H/D/T already identified on the carbon keeps its coordinates
and isotope. When no attachment is recorded, a matching template atom name
can identify the H. A matching name cannot override contradictory bonds.
H coverage measures inventory, not ligand identity or absolute stereochemistry.

### Unresolved Polymer H At External Links

A polymer template describes an isolated residue's fixed H inventory. It does
not explain every substituent in a deposited structure. If a fixed H parent
has an external covalent, disulfide or untyped heavy-atom connection that no
supported product model explains, ProtRepair leaves that parent's H inventory
unresolved. Other parents in the same residue can still receive H. Existing
H/D/T, coordinates, known charges and source connections are preserved; the
unresolved H is not rotated by rotatable-H cleanup.

An H-completion goal remains unmet at these sites, with a warning on the final
result, even when there is no further supported H to add. The
`unresolved_polymer_hydrogen` warning describes the current residue, not a failed
attempt. Branch scores and final output include it once per affected residue
within the requested H or local preparation scope; repeated H preparation does
not add copies, and resolving the site removes the warning. Other execution
warnings keep their existing counts. Local refinement
including the unresolved site is not ready. This prevents an isolated hydroxyl
H from being added to an oxygen already linked to another heavy atom; it does
not infer the product's charge or remove an H already present in the input.

This also applies to metal connections recorded only as untyped PDB `CONECT`.
A metal element or a short distance does not turn an untyped edge into
coordination. A chemically appropriate `LINK` or mmCIF `_struct_conn` record can
resolve that relationship ambiguity. Typed metal coordination follows its
existing preparation policy; typing a bond does not by itself add support for
an otherwise unsupported product.

At an O-linked Ser or Thr, a missing sugar precursor leaves the alcohol's H
inventory unknown. With a supported precursor and compatible endpoints the
same oxygen has a known zero inventory. See [Glycosidic links](#glycosidic-links).

### Stereochemistry In RDKit Placement

For mapped SMILES, preparation and readiness compare declared stereochemistry
with the current 3D pose. A confirmed opposite tetrahedral center or double-bond
configuration leaves the ligand unchanged with a diagnostic. Unspecified SMILES
stereo and geometry that RDKit cannot assign are not treated as contradictions.
This check does not choose a protonation state.

RDKit fallback uses stereochemistry observed from the input pose. Both placement
paths recheck the generated coordinates. If a new tetrahedral H is on the wrong
side, ProtRepair tests both normals of the three fixed neighbors' plane and selects
the side consistent with the declaration, retaining the native parent distance.
It does not use an unassigned center's small displacement to choose that side.
A mismatch that cannot be corrected with the original atoms fixed is refused;
the operation does not move source atoms to make them agree with the selected graph.

After correspondence restores original H/D/T names and coordinates, native
configuration is checked again. This is not a separate H-geometry test: when
heavy neighbors already determine the configuration, RDKit may not use the H
position. A displaced or reflected source H can therefore pass this check.
See the [native tetrahedral observer](https://github.com/rdkit/rdkit/blob/Release_2026_03_2/Code/GraphMol/Chirality.cpp#L3282-L3308).

Retained-H completion keeps existing H/D/T fixed during its clash cleanup,
including on the template path, not only with overrides. Newly generated eligible
H can still undergo cleanup.

The final cleanup in `add_hydrogens` also keeps its input ligand H/D/T fixed,
including when retained completion runs as a local-refinement prerequisite.
An explicitly requested FF stage may move those atoms within its declared domain;
cleanup preserves that resulting pose rather than restoring earlier coordinates.

These are placement and source-preservation checks, not an optimized-geometry
certificate or a general validation of template-reference stereochemistry.

### Fixed-Template Aromatic Bond Orders

Fixed-template preparation currently requires reported bond orders to match the
template's particular Kekule form. A chemically equivalent alternative can pass
ingress but still be refused during preparation. For example, FMN with repeated
CONECT records selecting the opposite aromatic-ring double bonds receives
`CHEMISTRY_CONTRADICTION`, even though the difference need not be a chemical
contradiction. The ligand's atoms and bonds remain unchanged.

This also affects inputs with complete hydrogens: topology-only repair cannot
resolve that representation, and local force-field readiness remains blocked.
Connectivity-only records and orders matching the template do not have this
limitation.

Fixed-template resonance selection is deferred rather than handled by ignoring
reported orders. It needs a shared resolution rule for the template graph,
hydrogen inventory, charges and stereochemistry, used by both preparation and
readiness. Revisit this limitation before extending the resolver's support to
alternate fixed-template aromatic forms.

## Cysteine-Linked Terminal Acrylamides

A complete selected terminal acrylamide can describe a product when its beta
carbon has one explicit covalent link to polymer CYS SG. ProtRepair identifies
the neutral N--C(=O)--CH=CH2 motif from the graph, not the component ID or ligand
atom names. A close C--S contact alone does not establish this chemistry.

The product has two methylene carbons, a single alpha--beta bond, and neutral
sulfur with two single heavy bonds and no thiol H. For example, the isolated
[QS7 CCD record](https://files.rcsb.org/ligands/download/QS7.cif) has 23 H; its
Cys552-linked product in [6V9C](https://www.rcsb.org/structure/6V9C) has 24 ligand
H. The covalent modification is reported in the
[FGFR4 study](https://doi.org/10.1021/acsmedchemlett.9b00601).

Reaction-site H are placed against the current carbon and sulfur coordinates.
The all-protium methylene groups introduce no new stereocenter; declared ligand
centers elsewhere must retain their mapped 3D orientation. Deposited atoms, H/D/T,
coordinates, scalar values, known charges and link metadata are preserved.
Only provably generated thiol H can be removed, together with successful ligand
product publication. Unresolved SG chemistry does not suppress independently
known CYS carbon H, but it keeps the residue's H readiness partial.

Readiness includes the partner-local CB--SG bond as well as the ligand graph
and external C--S link. A complete H inventory does not hide a missing bond,
unresolved relationship or unresolved order: the existing topology-only action
can publish the admitted single bond without moving atoms. A noncovalent CB--SG
relationship is a contradiction, regardless of provenance, and is not replaced
silently.

Once the product graph is realized, the matching bundled dictionary excludes
the isolated alkene's reaction-site bond, angle and plane targets. Native FF
parameters act on the product graph; unrelated targets remain in place. A caller
dictionary equal in value to the bundled precursor receives the same projection;
dictionaries with different target values are unchanged. Native parameter coverage
does not establish good optimization or conformational quality.

Missing scaffold atoms, incompatible source H, charges, reported orders or stereo,
and multiple covalent attachments leave preparation unresolved with a diagnostic.
Residue-local SMILES overrides cannot describe this coupled product. Other
electrophiles, substituted reaction-site carbons, other nucleophiles, pKa and
reaction kinetics are outside this support boundary.

## Incomplete Templates

A template can place hydrogens on compatible heavy atoms that are present, even
when part of the component is missing. This applies to templates with nonzero
formal charges as well as neutral templates. Partial placement is not evidence
that the original hydrogens are wrong. If it cannot preserve all of them, ProtRepair
leaves the residue unchanged and reports `UNSUPPORTED_HYDROGENATION`, identifying
the missing heavy atoms and unmatched hydrogens.

Failed hydrogenation leaves the residue out of the subsequent H clash cleanup.
Other retained components can still be completed. This does not certify the
unchanged residue as chemically complete or ready for force-field refinement.
Validated chemistry overrides remain a separate route for changing the selected
chemistry, but they do not authorize silently dropping a source connection.

## Formal Charges And Template Admission

Selected chemistry includes formal-charge requirements as well as bonds and H
inventory. Preparation checks those requirements before publishing a residue's
changes. A known input charge that disagrees with the selected chemistry leaves
the residue unchanged with a diagnostic; an unspecified charge is not evidence
of neutrality. If matching input rows disagree on whether zero was
declared, the workflow [reports any new assignment](ingress-policy.md#original-chemistry-observations).

An explicit mapped SMILES supplies the heavy atoms' formal charges, including
zero. Successful preparation writes missing assignments into canonical topology,
and readiness requires them to be present. Bundled templates fill missing
nonzero charges only when the charged atom and its template heavy-atom neighbors
are present. Other parts of an incomplete component can still receive H. A missing
local neighbor leaves a new charge unassigned; it does not erase a reported charge.
Templates leave unspecified neutral atoms unassigned. A template's
neutral requirement still rejects a contradictory known input charge. PDB and
mmCIF output use the resulting topology, not a separate writer charge policy.

All templates require compatible present heavy-atom names and, where the template
declares elements, matching elements. A partial scaffold can receive supported H
and charge assignments, but is not considered complete or ready for refinement.
Extra heavy names and contradictory declared elements are rejected even when the
template does not declare formal charges. The local-neighbor charge rule is a
structural applicability check, not a protonation prediction or a claim that a
fragment is a complete chemical species.

Retained components use the full component inventory. For example, SAH and SAM
contain an atom named `OXT`; it is not removed by the polymer free-terminal
projection.

The bundle also includes standalone sulfanilamide (`SAN`) and cyclic AMP
(`CMP`), using their neutral CCD graphs and ideal references. These are
preparation defaults, not physiological protonation predictions. Explicit
source-compatible overrides can select other chemistry. Their standalone
support does not imply covalent-adduct or coordination support. CCD `ACE`
is stored as its full isolated acetaldehyde graph; the linked acyl application
above is selected from graph and context, not the component identifier.

The bundle includes sulfate (`SO4`), a zero-H component with a selected -2
graph/charge assignment, not an organic fallback or a generic metal/ion exemption.
Unspecified ionic charges can be resolved without changing its atoms or
coordinates. The isolated zero-H template cannot admit source H, external
covalent attachments or untyped external connections, whether those connections
come from the source or an earlier transformation. Typed hydrogen bonds and
metal coordination are preserved separately. This template does not
admit covalent derivatives, infer pH-dependent populations or validate a metal
potential.

## RDKit Fallback

If neither a usable reference nor an admitted chemistry assignment establishes
the ligand's H requirement, its local applicability is `UNKNOWN` and its
coverage is indeterminate. A rejected assignment describes the caller's
molecule; its H count is not evidence about the deposited ligand. A whole-structure
H goal reports the current reason once per affected ligand, even when
no placement runs. Other ligands and polymer residues can still be prepared.

RDKit fallback is enabled by default for retained components without explicit
chemistry or a full active component reference. A known reference without an
admitted preparation is not eligible for this fallback. A successful fallback
emits the structured
warning `RETAINED_NON_POLYMER_FALLBACK_USED` and records the RDKit backend
version in the resolved chemistry facts.

The fallback is conservative:

- Existing hydrogens are reused only when local anchor geometry and source
  topology are compatible.
- Unsupported hetero multiple-bond inference is rejected.
- Inference that would change retained-ligand stereochemistry is rejected.
- A rejected inference leaves the retained ligand unchanged and reports the
  reason instead of guessing.

Set
`WorkflowTransformRequests(allow_retained_non_polymer_rdkit_fallback=False)`
to require a bundled template or explicit chemistry evidence. If requested
hydrogen completion would otherwise need RDKit, the workflow emits
`RETAINED_NON_POLYMER_FALLBACK_BLOCKED` and leaves that retained component
unchanged. Existing H can still satisfy the public goal. If their bonds are
missing and graph repair also needs fallback, the goal stays satisfied and the
warning reports the blocked repair. If neither H nor bonds need work, fallback
is not reported as blocked.

## Scope Boundaries

The fallback infers chemistry for the heavy atoms already present. It is not a
general heavy-atom completion mechanism for arbitrary nonstandard components.
Single-atom metals and ions are retained as not-applicable chemistry rather
than passed through organic-molecule hydrogenation.

The shared amino-acid path above has explicit component and boundary admission.
A dictionary entry alone does not extend that admission or select a protonation
state for another unsupported component.

## Native RDKit Handoff

`protrepair.io.to_rdkit_molecule()` copies selected canonical chemistry without
PDB parsing. It retains explicit H/D/T, assigned charges and full-precision
coordinates, and directs typed coordination from donor to metal. Unknown metal
charge is refused, not interpreted as a neutral metal.

This is representation, not a method for assigning oxidation, spin or
protonation states, and it does not establish metal-site FF support. Unresolved
chemical bonds, unselected H/radicals and sanitation that changes the selected
chemistry are refused. Noncovalent hydrogen-bond interactions are omitted with
an explicit count. The [API reference](public-api.md#native-rdkit-export)
describes the native properties and provisional representation of unknown
nonmetal charges.

## Component Dictionaries

Coordinate files and chemical-component dictionaries have different roles.
PDB/mmCIF ingress keeps typed source coordination records, including declarations
to partners removed by normalization. The component-dictionary reader instead
builds covalent templates with integer atom charges. It rejects coordination or
metal-pi flags, unresolved metal flags, and incomplete bond columns rather than silently
converting them into ordinary single bonds.

Explicit unknown atom charges (`?` or `.`) are also rejected by that reader. An
absent charge column uses the dictionary's
[default of zero](https://mmcif.wwpdb.org/dictionaries/mmcif_pdbx_v50.dic/Items/_chem_comp_atom.charge.html);
an explicit null cell does not. This is dictionary parsing, not a policy for
assigning charges to atoms in a deposited structure.

## Excluded Coordination Partners

If normalization removes a source-declared partner of a retained metal, the
original observation keeps its identity and connection metadata without adding
an atom or bond to the selected structure. Final processing emits a non-blocking
`SOURCE_COORDINATION_PARTNER_OMITTED` warning while that partner remains absent.

This warning does not restore water, infer oxidation or protonation, or certify
a complete metal site. It covers typed source declarations, not coordination
guessed from distances or untyped CONECT records. A missing endpoint, another
model, or an unchosen alternate location is not reported as a policy exclusion.

Output contains only selected atoms and their topology. Declarations to excluded
partners are not written as dangling bonds, so re-reading the output does not
recover that original off-graph evidence. Keep the processing result and original
input when the warning's source history matters.
