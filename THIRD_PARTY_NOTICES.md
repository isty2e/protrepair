# Third-Party Notices

This repository contains ProtRepair project code under the terms of the root
[LICENSE](LICENSE). It also includes third-party materials that remain
subject to their own notices and provenance requirements.

## PRAS upstream

- Upstream project: `osita-sunday-nnyigide/Pras_Server`
- License: MIT

The redesign work in `src/protrepair/` was derived from and scientifically validated
against the upstream PRAS implementation during migration. The legacy source
trees have been removed from the repository working tree; provenance now lives
in git history and the upstream project.

## RDKit

- Runtime dependency: `rdkit`
- PyPI package: `rdkit`
- Upstream project: `rdkit/rdkit`
- RDKit source license: BSD 3-Clause
- PyPI package license: BSD 3-Clause
- Bundled snapshot license text: [vendor/rdkit/LICENSE](vendor/rdkit/LICENSE)

ProtRepair uses RDKit as a required runtime dependency for retained-ligand
chemistry and local refinement. It also includes a static element-radius
snapshot in `src/protrepair/chemistry/radii.py` generated from
`rdkit==2026.3.2` (`rdBase.rdkitVersion=2026.03.2`) via
`rdkit.Chem.GetPeriodicTable().GetRvdw` and `GetRcovalent` for atomic numbers
1 through 118. The snapshot is committed so diagnostics do not import RDKit at
radius-lookup time.

The pinned RDKit source attributes covalent radii to Cordero et al.
(DOI `10.1039/B801115J`) and states that `1.9` is used when a covalent radius is
unknown. It attributes van der Waals radii to BODR v10.1 and explicitly uses
`2.0` for listed superheavy elements missing BODR values. ProtRepair preserves
those upstream source-default distinctions in its radius resolution metadata.
The complete RDKit BSD 3-Clause copyright notice, conditions, and disclaimer
are reproduced in `vendor/rdkit/LICENSE` and included in release artifacts.

## FASPR

- Upstream project: `tommyhuangthu/FASPR`
- Local vendored path: `vendor/faspr/`
- Source code license: MIT
- Source notice: [vendor/faspr/LICENSE](vendor/faspr/LICENSE)
- Provenance record: [vendor/faspr/PROVENANCE.md](vendor/faspr/PROVENANCE.md)
- Upstream README snapshot: [vendor/faspr/README.upstream.md](vendor/faspr/README.upstream.md)
- Bundled rotamer-library notice:
  [vendor/faspr/DUNBRACK_ROTAMER_LIBRARY_NOTICE.md](vendor/faspr/DUNBRACK_ROTAMER_LIBRARY_NOTICE.md)

This repository vendors the FASPR source code and rotamer library asset for the
optional packaged side-chain packing backend. The upstream LICENSE is MIT; the
upstream README includes academic-user wording, which this repository preserves
as provenance and notice text.

The bundled `dun2010bbdep.bin` rotamer-library asset is data from the Dunbrack
Lab Smooth Backbone-Dependent Rotamer Library 2010. The Dunbrack source page
states that the library is distributed under Creative Commons Attribution 4.0
International (CC BY 4.0) and requires source acknowledgement.

## Structure and chemical-component data

### CCP4 Monomer Library

The heavy-atom bond and angle targets in
`src/protrepair/chemistry/standard/restraint_targets.py` come from the
[CCP4 6.3.0 monomer-library archive](https://ftp.ccp4.ac.uk/ccp4/6.3.0/ccp4-6.3.0/lib/data/monomers/).
ProtRepair distributes these data under the GNU LGPL version 3, the
[license CCP4 lists for the monomer library](https://www.ccp4.ac.uk/licensing/third_party_licences.html).
The archive's [COPYING](vendor/ccp4/COPYING) is reproduced verbatim, together
with the [GNU GPL version 3](vendor/ccp4/GPL-3.0.txt) that it incorporates.

Both the wheel and the source distribution contain the editable Python table.
To use modified targets, edit `protrepair/chemistry/standard/restraint_targets.py`
in the installed package and start a new Python process, or change the file
under `src/` before rebuilding. The code that reads and applies the targets
is ProtRepair code under the [MIT license](LICENSE).

The [source checksums](vendor/ccp4/sources.sha256) identify the 19 CIF files
relative to that archive. To reconstruct the table, read each `comp_<RES>`
block and retain bond and angle rows whose atoms are all heavy, using
`_chem_comp_atom.type_symbol` to identify hydrogens. Keep the atoms in CIF
order, along with `value_dist` or `value_angle` and the matching `_esd`
column. This yields 143 bond lengths in angstroms and 162 angles in degrees.
The histidine-specific restraints are separate from this table.

### Backbone contours and PDB data

The four rama8000 backbone contour tables in
`src/protrepair/analysis/resources/` are from the Richardson Lab at Duke
University. Copyright (c) 2016-2026 David C. Richardson, Jane S. Richardson,
and contributors. They are distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [source tables](https://github.com/rlabduke/reference_data/tree/7b0c33dd2885380f44c49ede639d84d5e87abad9/Top8000/Top8000_ramachandran_pct_contour_grids)
are gzip-compressed without changes to their contents. See
[Williams et al. (2018), MolProbity: More and better reference data for improved all-atom structure validation](https://doi.org/10.1002/pro.3330).

Some test fixtures, migration inputs, and bundled chemical-component records
are derived from Protein Data Bank structure files and the wwPDB Chemical
Component Dictionary. These data files are not covered by the repository MIT
code license.

- Representative local paths include:
  - `tests/fixtures/pdb/`
  - `tests/fixtures/corpus/`
  - `tests/fixtures/chemistry/nonstandard-primes/`
- Frozen CCD fixture provenance:
  [source files and hashes](tests/fixtures/chemistry/nonstandard-primes/README.md)
- Upstream data source: wwPDB / RCSB PDB archive
- Data policy: CC0 1.0
- Reference: <https://www.rcsb.org/pages/usage-policy>
