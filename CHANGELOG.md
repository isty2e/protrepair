# Changelog

## 0.3.0 - 2026-12-08

### Added

- request a source-compatible protonation state for an individual standard
  polymer site and check whether the returned structure realizes it
- assign SMILES to one retained residue without an ordered list of atom names;
  leave the residue unprepared when the input cannot distinguish different chemistry
- assign a local PDBx component dictionary to a retained ligand by residue ID
  and prepare its named hydrogens, bonds and charges on the deposited coordinates

- prepare retained inorganic phosphate using the deposited PO4, PI or 2HP
  model when requested, with per-site chemistry overrides taking precedence
- select waters, ions and cofactors with ordered non-polymer retention rules. Keep
  selected waters stationary during protein repair and withhold candidates that
  introduce or worsen a clash at a water contact
- report the outcome of each external span request, including unattempted
  requests, unselected grafts and trial failures
- prepare existing ACE and NME caps retained with `LigandPolicy.KEEP` from
  PDB `CONECT` attachments corroborated by source order and compatible
  chemistry. Preserve the declared connectivity and existing H/D/T; export
  resolved attachments as PDB `LINK` records without changing `DROP`
- attach ACE or NME at a requested peptide end when the deposited sequence
  continues beyond the coordinates. A numbering gap alone does not qualify
- opt in to treating explicitly zero-occupancy coordinates on eligible
  standard polymer side chains as missing during PDB/mmCIF ingress. Keep
  withheld source coordinates in ingress provenance and use existing
  completion goals to request rebuilding
- opt in separately to withholding standard internal residues with exclusively
  zero-occupancy source records and observed backbone flanks. Keep the
  original residue identity in ingress provenance and require a matching
  donor when explicitly reconstructing the recorded gap
- withhold consecutive internal zero-occupancy residues with a separate
  ingress option, then restore the interval from a sequence-matched donor
- rebuild zero-occupancy backbone atoms with `rebuild_zero_occupancy_backbone`.
  The fit keeps observed atoms fixed and can place a carbon even when the
  available coordinates do not determine its oxygen
- report measurable X-H lengths and parent-position conflicts for existing
  H/D/T by default. Grade supported polymer side-chain bonds against optional
  monomer restraints. An explicit repair request with a reference and declared
  coordinate convention can adjust out-of-range lengths without changing the
  assigned parent, chemistry, or bond direction
- report residual bonded geometry across the final polymer, not just rebuilt
  spans. Request `BondedGeometryState.WITHIN_TOLERANCE` to try coordinate-only
  repair for selected residues, selected chains or the whole polymer. Without
  that goal, geometry findings do not trigger new movement or change hydrogen
  goal attainment
- add internal component-state geometry reference support to direct diagnostics
  and local refinement. Match realized chemistry without
  changing H or charge; preserve static fallbacks and caller dictionary overrides.
  Monomer CIF input uses explicit targets and ESDs with content provenance.
  This does not bundle new reference data or activate phosphate state preparation
- expose H-generation support, read-only `reference_hydrogens_verified` and typed
  `chemistry_failure` details on retained chemistry-readiness facts. Isolated
  reference-compatible existing H can satisfy a whole-structure H goal without
  admitted H preparation. Different H names can use unambiguous, reference-backed
  geometric correspondence without moving or renaming source atoms. Naming
  checks have no absolute distance bound; validation does not publish topology
  or admit local refinement
- report assessed terminal and frontier candidates, the search stop reason and
  observed native FF returns on workflow results
- retain actual native FF settings, source motion scope, return status and
  runtime version on local transformation results, including rejected and
  unselected candidates; native convergence does not imply candidate adoption

### Changed

- try distinct spans in request order when a workflow requests only span
  reconstruction and supplies one donor per scope. Continue after a refusal
  and keep its error if that branch is returned
- include the concrete value type in `ScopedState` and `CarrierScopedState`
  equality and hashing. Prevent initially-satisfied, blocked or unsupported
  classifications from leaking between independent goal axes, and return each
  goal's own outcome. Direct generic-model comparisons also distinguish raw strings
  from enum members and numeric types such as `1`, `1.0` and `True`
- normalize complete `OT1`/`OT2` and `OC1`/`OC2` terminal oxygen pairs to
  `O`/`OXT` at peptide ingress, preserving atom data and source connections
  before completion. Assign `OXT` to a uniquely declared `-1` oxygen when its
  partner is zero or unspecified; otherwise use the naming convention.
  Refuse partial or mixed naming and source H/D/T whose
  parent interpretation depends on the new names; retained ligands are unchanged
- prepare retained standard amino acids and the supported CSO/HYP/MSE/PTR/SEP/TPO
  components with shared polymer free-terminal and standard side-chain defaults.
  Prefer valid existing H-bearing site states over those defaults in both
  polymer and retained amino acids, rather than adding H to an already neutral
  amine. H-free inputs keep their preparation defaults.
  Source H, declared charges and explicit chemistry retain
  precedence; cofactors keep their component-specific chemistry. Missing or
  unexplained sites remain indeterminate, while independent admitted sites can
  be prepared without certifying whole-residue or refinement readiness. A nearby
  peptide-like C-N pair withdraws the free-terminal assumption without inferring
  a bond. In the incomplete retained CYS of 3ENJ, this preserves source H,
  assigns the observed three-H N a +1 charge and adds the supported alpha H;
  it does not invent the missing carboxyl scaffold
- block geometry-based H inference for retained bundled components whose active
  reference has no admitted preparation, even with fallback enabled. Preserve
  source atoms and report one current `unresolved_retained_hydrogen` warning
  per incomplete or unverifiable requested residue, with blocking scopes and
  reasons on unmet whole-structure H goals. Local refinement is refused when its
  included region contains such unresolved chemistry.
  This reduces automatic H preparation relative to 0.2.0; compatible explicit
  chemistry and H-capable custom templates remain supported
- allow `hydrogen_coverage_state` to be `None` in `ProteinStructureObservation`,
  `AtomScopeObservation`, `ResidueChemistryReadinessFacts` and
  `RetainedNonPolymerChemistryReadinessFact`, and in the polymer aggregate
  `StructureChemistryReadinessFacts`, when an H inventory cannot be
  verified, instead of manufacturing complete or partial coverage. Check for
  `None` before reading the enum's `.value`
- normalize residue `is_hetero` flags from chain/ligand membership when building
  a constitution, keeping whole and projected observations consistent without
  mutating supplied residue objects. API-created chain residues marked hetero
  now participate as polymer residues in packing, Ramachandran analysis and
  donor validation
- preserve complete sidechains with inter-residue covalent, disulfide,
  coordination or untyped links during FASPR packing. Pack the remaining
  selected residues and report each protected residue with
  `packing_preserved_linked_sidechain`; all-protected requests return unchanged
  without running FASPR. Incomplete linked sidechains may still be rebuilt,
  with `packing_rebuilt_linked_sidechain` reporting unconstrained link geometry
- reject target sequences that mutate linked or explicitly frozen residues with
  `PackingError` before running FASPR
- omit selected alternate-location labels from public and calculation PDB atom
  records and their LINK endpoints, so default RDKit and FASPR readers retain
  those atoms. Keep the existing input conformer selection, coordinates,
  occupancy, B factors and canonical/source metadata. mmCIF retains the selected
  labels; they cannot be recovered from the PDB alone
- refuse PDB output that would shorten identifiers, wrap numbering or lose the
  supported numeric precision, using `StructureSerializationError`. Coordinates
  may round from three to two decimal places; B factors may use fewer decimal
  places instead of being clamped. Use mmCIF for PDB-specific capacity limits.
  Invalid PDB atom serial fields, including blanks, now identify the field and
  token. Malformed nonblank `CONECT` serial fields also raise an error instead of
  being silently skipped
- skip unused orientation searches when scoring workflow branches; correction
  planning and phase reports still evaluate orientation eligibility
- reuse polymer chemistry preparation and complete hydrogen plans within each
  workflow planning pass, and compile immutable component naming rules once
  rather than reinterpreting them for each residue
- return the preferred assessed retained structure with an exhaustion warning
  when workflow search reaches its node limit, rather than raising if no
  terminal branch has been reached; replace terminal-only result reporting with
  `branch_report`, `WorkflowBranchOutcome` and `WorkflowBranchReport`, without a
  `terminal_branch_report` compatibility alias. Terminal and frontier candidates
  share the configured quality ordering; a better-ranked frontier can be returned
  with unmet preparation goals even when a terminal candidate exists
- honor explicit local refinement requests after preparation even without an
  automatic repair burden. Reapply polymer and retained-component H preparation
  on changed canonical inputs; suppress identical-input preparation and repeated
  proposals for the same coordinate action on each branch
- attach parser correction only when current planning selects local refinement,
  and qualify automatic packing separately for each unresolved parser cluster
  using observed native motion scope, including rejected native returns. Multiple
  clusters can cause more FF or packing calls within the same node limit
- use a 0.04 A minimum soft bond-restraint window during local FF optimization,
  retaining four-ESD scaling, the separate five-degree angle minimum and existing
  force constants and iteration limits
- prefer source-compatible thiolate for a single stock-qualified CYS SG--heme
  Fe site, while retaining source thiol H/D/T and neutral sulfur charges;
  remove the neutral thiol default at other coordinated CYS sites. Without
  source evidence or a compatible saved choice, those sites receive no HG,
  retain unknown SG charge and produce warnings. The H-inventory goal can still
  be satisfied, but local refinement including unresolved sites is refused.
  A source SG formal charge or attached H constrains the choice. This
  preparation convention does not change metal charge or force-field support
- prepare registered coordinated components even with organic RDKit fallback
  disabled, when no active template or override applies; first choose
  source-compatible ligand states by the documented preferences, then publish
  H, bond and charge assignments shared across their remaining metal-state
  alternatives. Preserve unknown metal charge and source atoms, and report
  automatic preparation separately from overrides or organic inference without
  enabling metal-site force-field optimization
- prepare explicitly selected retained coordination chemistry with separate
  covalent and dative bonds, source-compatible nitrogen donor checks and
  coordination-aware readiness; validate standard O/HIS/CYS donor contexts
  without predicting metal charge or enabling a metal force field
- prepare graph-qualified terminal-acrylamide/CYS products from explicit covalent
  attachments, with coupled H inventories and product bond orders; add QS7
  precursor data. Keep mapped stereo and source atoms, and omit inapplicable
  isolated alkene restraints only after the product graph is realized
- leave SG H unresolved for unsupported cysteine attachments, including untyped
  links without an admitted disulfide graph, rather than assigning the isolated
  thiol inventory; independently known carbon H remain available
- prepare graph-qualified pyranose links to alcohol acceptors or polymer ASN
  using the coupled product inventory, with source-preserving stereo checks;
  add BMA, FUC, FUL, GAL, GNX and IDY component data. Unsupported residues remain
  unchanged with diagnostics, without vetoing valid neighbors
- require selected chemistry to explain external covalent-like and untyped
  attachments before retained H/topology preparation. Unsupported connected
  components, including glycans without a contextual model, remain unchanged
  with diagnostics rather than receiving an isolated H inventory
- include sulfate chemistry in the retained-component bundle, using the common
  template preparation path
- use local polar contacts by default to choose between source-compatible
  neutral HIS tautomers; epsilon remains the fallback when there is no
  preference. This changes some prepared H positions, not the original
  evidence, and does not estimate pKa
- retain applied default microstate choices separately from explicit overrides;
  defaults remain source-compatible preferences, not replacement authority
- retain fitted spans with residue-local reference outliers and report remaining
  geometry warnings on the selected result, after any follow-up repair
- refuse fixed-template aromatic inputs whose reported orders use a different
  Kekule form, leaving the ligand unchanged. This conservative representation
  limit can reject chemically equivalent inputs; see the retained-ligand policy

### Fixed

- preserve a partial backbone repair when a residue-scoped completion goal
  is unsupported. The workflow now reports the unsupported goal instead of
  aborting the repair
- preserve an explicit `SG=-1` when adding hydrogens to an unlinked polymer
  cysteine. If the input also places H, D or T on that sulfur, keep both
  declarations and report the conflict

- write readable mmCIF for PDB inputs with blank chain IDs by quoting subchain
  declarations without renaming the chains

- complete linked NME caps that use the legacy Amber `CH3` and `HH31` through
  `HH33` atom names. Keep existing atom identities and reject competing names
  for the same methyl position
- complete hydrogens on existing linked NME caps with methyl atom `C`, and
  interpret chain ACE as an acetyl cap instead of reporting a missing carbonyl H.
  This also supports NME retained with a typed covalent link under `KEEP`.
  Existing H/D/T and the ligand `DROP` policy are unchanged

- retry continuous refinement from the original input when preparation moves
  atoms but no prepared candidate strictly improves the parent under the common
  quality order, unless an accepted discrete parser shortcut returns. Keep improving
  prepared results; stalled preparation may require one additional FF minimization
- stop reporting complete H coverage for known polymer components whose body H
  cannot be prepared. Verify existing H against reference chemistry and actual
  peptide boundaries; otherwise report indeterminate coverage, an
  `unresolved_polymer_hydrogen` warning and unmet-goal reasons. Independent
  supported backbone updates remain available without certifying the residue.
  Use reference elements rather than atom-name initials for modified scaffolds
- preserve source terminal H on retained standard amino acids instead of
  silently deleting them and reporting complete H coverage with open valences;
  fully hydrogenated alanine inputs could lose three H in 0.2.0
- avoid replacing known component bonds with proximity-inferred chemistry during
  retained H completion, which could add four extra H to a correctly hydrogenated
  3CF nitrile while reporting completion; known-reference H need no longer
  disappears when inference is unavailable
- retain dictionary H on retained-component atoms named `N` or `OXT`, restoring
  missing amine H in SAH/SAM, carboxyl hydroxyl H in SAH, and declared N/OXT H
  in retained modified amino acids such as MSE and HYP. Polymer backbone and
  terminal H remain selected by polymer chemistry; existing source-charge and
  linked-component checks still apply
- use reversible calculation labels for every FASPR request, restoring original
  chain boundaries and residue identifiers before merging coordinates. This
  prevents adjacent residues in different chains from being combined and allows
  packing with long chain names or residue numbers outside PDB's range. Reject
  unsupported target-sequence codes with `PackingError` before native execution
- attribute RDKit parser failures, inferred bonds and H/D/T attachment warnings
  to the original canonical atoms, including two-character chains and serial
  gaps from `TER` records. Known-bond checks and repair targets use the same
  correspondence, without renaming chains, renumbering residues or changing
  native reader options.
  Keep workflow results when canonical chain IDs or residue numbers exceed the
  internal PDB projection capacity, reporting a structure-level parser error
  with the unsupported field instead of aborting processing
- preserve two-character chain and uppercase hybrid-36 identities across PDB
  input, source-attribute association and CONECT output. Associate emitted
  serials with canonical write order
- leave fixed polymer H unresolved at unexplained external covalent or untyped
  connections, instead of adding an isolated-residue H inventory. Prepare
  independent H in the same residue, preserve existing H/D/T and source
  chemistry, and report the unmet H goal even when no further H action runs.
  Unresolved sites are reported once per residue with an
  `unresolved_polymer_hydrogen` warning.
  This includes unsupported SER/THR O-linked glycans and metal connections
  recorded only by untyped CONECT; typed coordination keeps its existing policy
- preserve current charges, scalar metadata and protected coordinates across
  FASPR packing, instead of treating omitted native PDB fields as chemical edits;
  retain unchanged H/D/T sites and bonds together
- enforce FASPR's requested sequence and fixed-atom boundaries, and rebuild
  intrinsic bonds for authorized component mutations without retaining stale
  charges, H or applied microstate choices; refuse incompatible linked mutations.
  Ordinary H completion cannot yet fully prepare mutations whose original
  input identities remain unreconciled
- reject incomplete fixed FASPR residues before native execution, naming the
  residue and missing heavy atoms with guidance to complete or select it
- supply fixed calculation-only H for admitted omitted amide partners at peptide
  boundaries, without preparing off-scope source residues or exporting cap atoms
- reject newly worsened large covalent X-H length distortions against the
  executing UFF/MMFF targets, while preserving source topology and allowing
  inherited distortions to remain or improve
- realize coupled polymer chemistry before scoring fixed rotatable H, so
  protonation changes cannot leave stale acceptors in the placement environment
- classify supported polar contacts from bonded chemistry rather than element
  or nearest-atom guesses, including intramolecular H bonds, while retaining
  the existing geometric cutoffs and source attachment authority; apply the
  same eligibility to rotatable-H placement, which can change generated H
  positions without changing the force-field terms
- recognize charge-unspecified carboxyl oxygens before H placement and preserve
  branched methylene parents across PDB H naming conventions, without assigning
  charges or renaming deposited atoms
- use full RDKit sanitation for no-CONECT readability and retain unresolved
  failure evidence when localization fails; report H attachments outside
  canonical topology separately, even when sanitation succeeds; this observed
  attachment burden can create parser deficits used by correction planning
- include retained contacts in default local refinement assessment and compare
  actual parser burden, then steric clashes, before soft contact proxies;
  equal quality is not regression, and local improvement need not resolve an
  unrelated remote parser failure
- avoid inferring hydrides or hydrogen halides for retained monatomic metal and
  halogen inventories; preserve unknown charges and require molecular evidence
  when source H/D/T is present
- prevent selected retained chemistry from discarding excess source H or hiding
  original donor charges and coordination partners
- resolve exclusive neutral CYS SG--SG source connections, including CONECT-only
  disulfides, through the topology transformer while retaining source metadata;
  avoid adding thiol H without leaving these supported pairs permanently partial
- publish admitted Michael-product CB--SG context bonds as covalent, including
  API-built UNKNOWN bonds, without losing source connection metadata; reject
  contradictory noncovalent context and include missing or unresolved partner
  bonds in readiness even when the ligand H inventory is complete
- retain the remaining ASN amide H when a custom placement operation has grouped
  outputs, compare glycosidic precursor bonds independently of endpoint order,
  and report invalid native component references as local chemistry failures
- retain non-peptide covalent partners of local FF context as fixed atoms,
  without expanding the requested motion or spatial shell. This also unblocks
  previously refused disulfide boundaries and can change default H completion
- keep independently known ASN sidechain H when a glycosylation link is
  unresolved; withhold uncertain ND2 H and report partial readiness
- use selected component elements, rather than mapped atom-name spelling, for
  generated ideal-geometry hydrogens
- validate both ends of retained covalent preparation: refuse caps on already
  occupied backbone nitrogens and disulfides with charged or multiply attached
  sulfur partners, without changing the source structure
- reuse a topology-local inter-residue bond index instead of scanning the whole
  graph for each retained component's connection checks
- reserve acyl-cap diagnostics for carbonyl C--polymer backbone N candidates;
  other unsupported aldehyde attachments receive the common relationship diagnostic
- bind deposited neutral carbonyl C--polymer N caps through shared contextual
  chemistry, publishing the single bond before polymer N preparation while
  preserving source atoms, H/D/T, charges and link metadata
- preserve tetrahedral stereochemistry during RDKit retained-ligand H placement
  by correcting only newly generated H, without moving original atoms; reject
  confirmed pose conflicts with mapped SMILES in preparation and readiness
- choose a corrected H's side from the declared stereo and fixed-neighbor plane,
  rather than a near-planar center's unassigned signed displacement
- recheck native configuration after retained H/D/T correspondence; this does not
  independently validate each source H's geometry. Keep their coordinates
  fixed during subsequent H clash cleanup, including with chemistry overrides
- retain input ligand H/D/T custody through the final `add_hydrogens` cleanup,
  including after retained prerequisites or rejected local refinement. Explicit
  FF motion is unchanged and its resulting positions are not restored
- report unresolved rotatable-H clashes even when every target is fixed, and
  retain relevant residue-pair warnings in scoped cleanup calls
- check existing external covalent-like and untyped bonds across all provenances
  before preparing an isolated zero-H component; preserve typed noncovalent context
- preserve full retained-component inventories, including SAH/SAM OXT, separately
  from polymer scaffold projections; restore their H placement, topology readiness
  and SAM OXT charge requirements
- retain supported partial H preparation for charged cofactors and assign new
  template charges only at locally complete heavy-atom neighborhoods; incomplete
  components remain unready for refinement
- apply template name/declared-element checks regardless of charge declarations,
  and report scaffold/charge failures without mislabeling them as source connectivity
- publish retained-ligand formal charges with admitted bond chemistry, including
  explicit neutral SMILES assignments; preserve known source charges and reject
  conflicting or incompatible scaffolds before applying residue changes
- distinguish unspecified source charges from declared zero in template
  diagnostics and report charge-only repairs in mixed ligand batches
- distinguish declared H attachments from incompatible model-derived parent
  hints during retained-ligand repair, and complete feasible one-to-one H
  correspondences before refusing a residue. Existing distance and candidate
  limits, source atom payloads and declared-connection guards are unchanged
- report graph-only retained-ligand repairs even when another ligand receives
  hydrogens in the same call, without treating shifted atom slots as bond changes
- match retained H/D/T identities within compatible parent groups before applying
  correspondence limits. Unmatched source hydrogens or an exceeded limit leave
  the residue unchanged with a diagnostic rather than silently replacing them
- resolve retained-ligand bond chemistry while preserving source connectivity
  metadata and explicitly reported attributes. Complete hydrogen inventories can
  receive topology-only repair without atom replacement or hydrogen clash
  cleanup; conflicting source connections leave the ligand unchanged
- restore primed atom coordinates and restraints in the bundled FAD, FMN, SAH and
  SAM templates. FAD hydrogen completion now covers the full template inventory
- preserve retained-ligand source hydrogens when an incomplete template cannot
  reconcile them. Report unsupported placement without committing partial atoms
  or moving the failed residue during hydrogen clash cleanup
- bind shared chemistry observations to the current structure, component library,
  ligand evidence and fallback policy, so readiness and local refinement cannot
  reuse hydrogen expectations from incompatible inputs
- reject supplied residue scaffolds that differ from their context instead of
  silently reporting facts for another atom inventory or component
- use aliphatic LYS dictionary geometry for reconstructed CD-CE and CE-NZ
  bonds and the CD-CE-NZ angle, without changing the fallback torsions
- preserve connected materialized atoms during partial standard-residue completion;
  missing branches follow available anchors, with ring closure where dictionary
  targets are available. Partial HIS rings have no state-independent closure target;
  impossible anchored closures leave atoms absent with a placement warning
- preserve supported donor sidechain charges and bond orders during span grafting,
  adopting donor choices as preferences rather than transferring override authority
- bind HIS ring restraints to the supported realized microstate in geometry
  diagnostics and FF construction, rather than applying one protonation table
- resolve preserved polymer H/D/T attachments without replacing their identity,
  geometry or source evidence, including through a topology-only workflow action
- reconsider stale default microstate choices after site or linkage changes;
  incompatible explicit overrides still require reconciliation
- screen individual unrestrained bond angles with the broad geometry window,
  including unresolved HIS rings, without assigning a protonation state
- preserve retained non-polymers on chains with no polymer residues
- decode quoted CCD atom identifiers without stripping meaningful primes, and
  correct the corresponding HRG, 60F, IEL and YPZ bundled component records
- reject component dictionaries with explicit unknown charges, coordination or
  metal-pi flags, or incomplete bond columns instead of losing that chemistry
- preserve resolved disulfide relationships through PDB SSBOND and CONECT output,
  independently of bond provenance; mmCIF retains the canonical relationship
- recover peptide connectivity across nonmonotonic author residue numbering
  from source sequence evidence and corroborating geometry. Explicit gaps,
  boundary chemistry, and source connections still constrain inference
- reject donor-span requests whose declared anchors disagree with post-insertion
  chain neighbors, or whose source carbonyl already has an additional covalent
  attachment or terminal OXT. Internal and one-anchor spans fail without changing
  the source rather than adding unvalidated peptide bonds
- reject donor spans with missing or unresolved peptide connections, and reject
  insertion across an existing source anchor-to-anchor C-N bond without deleting
  that bond. Both paths report an atomic span failure
- apply polymer H counts, charges, and bond orders together in direct and workflow
  preparation, including H-complete structures with inconsistent chemistry.
  Histidine ratio requests now produce a complete cationic ring graph
- preserve original H names and isotopes, and keep ligand edits made by earlier
  workflow actions. Rebuilding H after heavy movement preserves identity without
  restoring stale coordinates
- add the C-OXT bond when completing a free C terminus, and require realized
  chemistry or explicit calculation-only peptide support throughout the FF region
- close ordinary local peptide cuts with fixed source-backed or compact synthetic
  caps. They preserve boundary valence without declaring biological free termini,
  changing source chemistry, or exporting support atoms
- preserve canonical H parents during FF bond planning even when distorted
  coordinates place another heavy atom closer. Backbone microstate resolution
  checks its own scaffold rather than requiring an unrelated side chain
- score parser defects even with partial H coverage and recheck previously
  satisfied goals against the returned structure
- retain original charge, hydrogen/isotope, coordinate, and explicit-connection
  observations across repair and canonical reprocessing, separately from the
  current topology. Template-filled connection types remain distinguishable
  from source declarations; these observations do not select a protonation state
- preserve explicit zero formal charges rather than conflating them with
  unspecified charges at PDB/mmCIF ingress and egress, including alternate-location
  and duplicate-atom selection
- stop copying the first atom's formal charge onto newly placed atoms during
  heavy-atom and hydrogen completion. Existing atom charges and charges
  explicitly assigned to new atoms are preserved
- retain explicitly reported source bond orders separately from template-filled
  topology orders, including through atom repair and hydrogen placement. This
  preserves evidence for later chemistry decisions without changing the graph
  used by writers or force-field binding
- assign Kekule bond orders to standard PHE, TYR, and TRP rings so RDKit
  recognizes their aromatic chemistry instead of saturated radical centers.
  Source charges and hydrogens are unchanged; explicit source orders still
  override the defaults
- preserve bond-order evidence through PDB CONECT and mmCIF `struct_conn`
  roundtrips, including intra-residue and repaired bonds. Connectivity-only
  records no longer erase known component orders; explicit source orders
  survive template and force-field projection
- give standard backbone and ASN/GLN side-chain carbonyls their double bonds
  in the component library, so force-field binding no longer treats them as
  saturated radical centers. This changes some local refinement coordinates;
  protonation-dependent bond orders and charges are not resolved by this fix
- constrain each donor-span anchor separately when joint least-squares fitting
  leaves one outside its tolerance. Existing successful fits and the geometry
  checks after fitting are unchanged; no optimizer dependency is added
- retry unsuccessful donor-span closure with joint donor pose/torsion fitting
  against both fixed source anchors and their actual peptide junctions, without
  deforming donor bonds or angles. Each anchor must meet the existing tolerance;
  repair details report the maximum anchor RMSD and total fitting iterations
- keep explicit refinement requests usable alongside span reconstruction and
  atom completion; planning no longer tries to bind missing atoms before earlier
  transformations can create them. Unresolved scopes produce refinement diagnostics
  instead of aborting the workflow
- preserve cross-residue covalent geometry during donor-backed span closure;
  Pro ring bonds and fixed source carbonyl planes no longer act as independent
  torsions. Amide-N substituents are checked before insertion. CCD chooses its
  initial sweep from measured endpoint descent and retains deterministic
  retries without moving source atoms

### Breaking changes

- allow `TopologyBond.order` to be `None` for unresolved source connectivity,
  instead of reporting an unsupported single-bond assumption. Contradictory
  explicit orders are rejected; unresolved covalent orders cannot be bound
  to RDKit as single bonds
- normalize `ExternalSpanReconstructionSpec` around a canonical
  `AbsentResidueSpanScope`; remove the source-specific
  `blueprint_coverage_gap` field, the behavior-free `supporting_role` field,
  and the duplicate transformer scope

### Added

- bundle standalone SAN and CMP chemistry and the complete isolated ACE
  dictionary, without adding component-ID-specific preparation branches
- export prepared canonical structures directly to a sanitized RDKit molecule,
  keeping explicit H/D/T, assigned charges, typed coordination and full-precision
  coordinates without PDB parsing. Refuse unresolved or reinterpreted chemistry;
  native representation does not imply force-field support
- retain typed source coordination declarations to policy-excluded partners and
  report non-blocking omission warnings beside retained metals, without restoring
  excluded atoms or inferring metal chemistry
- add a pure standard-polymer microstate resolver that keeps H counts,
  formal charges, and bond orders coupled. It preserves source evidence and
  distinguishes ambiguity, conflicts, and unsupported chemistry
- retain explicitly applied polymer microstate choices separately from original
  observations, and add a snapshot-bound check of current H/charge/bond realization
- add marked free-terminal assumptions to the internal PRAS preparation policy,
  without replacing current peptide connections or contrary original chemistry
- generate graph-constrained H coordinates for internal polymer microstate
  application, with separate chemistry-only preservation and explicit H
  rebuilding
- reconstruct explicitly mapped missing polymer spans from external donor
  structures with anchor-frame placement, bounded donor-seeded CCD closure,
  chemistry and stereochemistry gates, atomic topology updates, and structured
  failure reporting
- export observed-chain sequence alignment helpers from `protrepair.sources`
  for building AlphaFold-backed reconstruction requests
- export `PackingMode`, `PackingScope`, and `PackingSpec` from
  `protrepair.workflow.contracts` so callers can configure side-chain packing
  without importing an internal transformer module
- reject OXT goals unless they target the C-terminal side of a
  `ResidueBoundaryScope`

### Documentation

- identify the source and LGPL-3.0 license of the CCP4 heavy-atom restraint
  data in [the third-party notices](THIRD_PARTY_NOTICES.md)
- organize the documentation around tutorial, how-to, explanation, and
  reference needs; add an executable getting-started path, common repair
  recipes, workflow concepts, and a supported public API reference

## 0.2.0 - 2026-07-27

### Breaking changes

- require RDKit at runtime through the `rdkit` package and remove the former
  `refinement` extra and no-RDKit execution mode
- replace the partial public Bondi/Cordero radius tables with a bundled RDKit PeriodicTable radius snapshot
  of `GetRvdw` and `GetRcovalent` values for elements 1-118
- remove `BONDI_VAN_DER_WAALS_RADII_ANGSTROM`,
  `CORDERO_COVALENT_RADII_ANGSTROM`, `DEFAULT_COVALENT_RADIUS_ANGSTROM`, and
  `DEFAULT_VAN_DER_WAALS_RADIUS_ANGSTROM`; radius lookup now raises
  `UnknownElementRadiusError` instead of silently using a default for unsupported
  elements
- make low-level clash bases and contexts factory-only topology-bound artifacts;
  remove their low-level construction and query functions from the diagnostics
  facade; remove the responsibility-free intermediate frame type and binding
  surface; and remove the redundant `constitution_address_space_key` projection

### Changed

- move external CCD and monomer-CIF file parsing to the I/O boundary while
  keeping normalized nonstandard-component registry projections in chemistry
- separate source-format connection parsing from canonical structure
  normalization through one internal source-connection contract, while
  preserving LINK/struct_conn precedence over fallback PDB CONECT records
- classify HET-encoded peptide-linking modifications by declared entity,
  supported polymer chemistry, and chain/linkage context at ingress so canonical
  polymer diagnostics and topology include them without absorbing free ligands
- reuse workflow branch evaluations across sibling selection, regression
  retention, budget pruning, and terminal reporting while evicting discarded
  branch results from the runtime cache
- reuse topology/radius preparation and one focus-aware spatial index across
  parser-witness clash and near-covalent candidate assessments while keeping
  their metric policies and radius systems independent
- restrict local-refinement and targeted-correction stereochemistry diagnostics
  to directly selected residue slots instead of scanning the whole polymer
  structure
- reuse one serialization-compatible no-CONECT PDB projector across
  local-refinement and dependent-hydrogen parser assessments, patching only
  changed coordinates while falling back on any unpatched fact drift
- batch residue geometry and stereochemistry facet updates and reuse one
  rotation matrix per residue-local transform instead of rebuilding immutable
  structures or matrices for each atom
- consolidate retained-ligand RDKit hydrogen patch projection while rejecting
  invalid generated names and non-finite coordinates before materialization
- centralize NumPy geometry-placement vector degeneracy rules while preserving
  domain-specific error and diagnostic semantics, and reject non-finite or
  overflowing placement frames before they emit invalid coordinates
- report recoverable heavy-atom, terminal OXT, and polymer-hydrogen geometry
  placement failures as atom-scoped validation issues while preserving any
  successfully placed partial repair
- harden ingress normalization by selecting coherent residue-level altloc
  cohorts by mean occupancy with lexical tie-breaks, validating non-finite atom
  coordinates/occupancy/B-factors at the boundary, preserving first-model PDB
  CONECT records safely, and dropping source connectivity that refers to
  discarded altloc or source component variants
- tighten source-bond metadata validation so public topology metadata requires
  finite positive numeric reported distances rather than float-like strings
- expose unsupported topology as an explicit readiness state for polymer
  components whose expected topology cannot be resolved from supported chemistry
  evidence, including separate absent-vs-unsupported workflow deficit fields
- wrap public structure parsing and unsupported-format failures in project-owned
  errors so callers can catch `ProtrepairError` subclasses consistently
- model thiol H/D/T atoms on canonical CYS disulfides as typed chemistry
  contradictions, remove them through planner-selected topology-preserving
  normalization, and report chemistry work under the broader
  `CHEMISTRY_NORMALIZATION` workflow phase

### Documentation

- refocus the README on installation and first use while moving exact ingress,
  retained-ligand, histidine, analysis, and FASPR contracts to domain-owned
  reference documents

## 0.1.0

Initial public release candidate of the rewritten `protrepair` package.

- expose a small release-facing API centered on `process_structure()`,
  `StructureIngressOptions`, `requested_process_goal()`, and typed workflow
  result contracts
- support canonical PDB/mmCIF ingress and egress through `gemmi`, including
  topology-backed connection emission
- model structure constitution, geometry, topology, provenance, semantic
  scopes, and observed state axes as typed canonical domain objects
- implement workflow planning over explicit heavy-atom completion, hydrogen
  completion, retained non-polymer hydrogenation, stereochemistry correction,
  side-chain packing, and local refinement actions
- support standard residues, bundled polymer-like nonstandard components, and
  bundled retained non-polymer/cofactor component templates
- support RDKit-backed local refinement and parser-readability diagnostics when
  the optional `refinement` dependency is installed
- package the vendored FASPR source and rotamer library for the optional
  side-chain packing backend
- include representative workflow regressions, fixture-backed refinement
  benchmarks, public API smoke tests, release-facing README examples, typed
  package metadata, and third-party licensing notices
