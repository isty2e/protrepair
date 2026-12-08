# ProtRepair

[![CI](https://github.com/isty2e/protrepair/actions/workflows/ci.yml/badge.svg)](https://github.com/isty2e/protrepair/actions/workflows/ci.yml)

ProtRepair prepares protein structure files for downstream modeling. It reads
PDB and mmCIF files, repairs supported missing heavy atoms, adds hydrogens,
preserves retained ligands and cofactors, and writes the repaired structure
with its connectivity.

## What It Does

- Repairs missing backbone and side-chain heavy atoms for supported residues.
- Adds polymer and retained-ligand hydrogens using component chemistry or
  RDKit-backed inference.
- Preserves supported ligands, cofactors, metals, ions, and source
  connectivity.
- Reconstructs explicitly mapped missing polymer spans from an external donor
  structure, including AlphaFold-derived donors.
- Uses topology-aware local refinement and optional FASPR side-chain packing.
- Reports structured issues and optional Ramachandran or coarse
  secondary-structure analyses.

Span reconstruction needs an explicit donor mapping; ProtRepair does not
perform de novo loop prediction. Arbitrary nonstandard heavy-atom chemistry is
also outside the current scope.

## Installation

Install from the repository root:

```bash
pip install .
```

Or install directly from GitHub:

```bash
pip install "git+https://github.com/isty2e/protrepair.git"
```

Built wheels include the FASPR executable and rotamer library. Building from
source requires CMake 3.18 or newer and a C++ compiler; see the
[FASPR runtime policy](docs/faspr-runtime-policy.md) for source-tree and custom
executable setups.

## Quick Start

The example below keeps retained ligands, requests complete heavy atoms and
hydrogens, runs both available analyses, and writes a repaired PDB file.
Replace `input.pdb` with the path to your structure. For a walkthrough using a
repository fixture, follow the [getting-started tutorial](docs/getting-started.md).

```python
from pathlib import Path

from protrepair import process_structure
from protrepair.analysis import AnalysisKind
from protrepair.io import write_structure
from protrepair.scope import WholeStructureScope
from protrepair.state import (
    BackboneHeavyAtomCompletenessState,
    HydrogenCoverageState,
    SidechainHeavyAtomCompletenessState,
)
from protrepair.workflow.contracts import (
    LigandPolicy,
    StructureIngressOptions,
    requested_process_goal,
)

result = process_structure(
    Path("input.pdb"),
    ingress=StructureIngressOptions(
        ligand_policy=LigandPolicy.KEEP,
    ),
    requested_goals=(
        requested_process_goal(
            scope=WholeStructureScope(),
            value=BackboneHeavyAtomCompletenessState.COMPLETE,
        ),
        requested_process_goal(
            scope=WholeStructureScope(),
            value=SidechainHeavyAtomCompletenessState.COMPLETE,
        ),
        requested_process_goal(
            scope=WholeStructureScope(),
            value=HydrogenCoverageState.COMPLETE,
        ),
    ),
    analyses=frozenset(
        {
            AnalysisKind.SECONDARY_STRUCTURE,
            AnalysisKind.RAMACHANDRAN,
        }
    ),
)

if result.has_errors():
    raise RuntimeError(result.issues)

write_structure(result.structure, Path("output.pdb"))
```

`result.structure` is the canonical repaired structure. `result.issues`
contains structured warnings and errors, and `result.analyses` contains the
requested analysis results.

Each requested goal pairs a scope with a target state. The example repeats
`WholeStructureScope()` because heavy-atom and hydrogen completeness are
separate state axes applied to the same whole structure.

## Common Choices

Retained ligands are kept in the example above. Use
`LigandPolicy.REJECT` when ligand-bearing input should fail at ingress instead.
Known components use admitted bundled preparation. Without that support, an
isolated component's existing H can be checked against its reference without
changing atoms or topology. Missing or unverifiable H remain unresolved rather
than having chemistry inferred from coordinates. Unknown retained ligands can
use the default RDKit fallback. You can require templates or explicit chemistry
evidence by setting
`WorkflowTransformRequests(allow_retained_non_polymer_rdkit_fallback=False)`.
See the [retained-ligand policy](docs/retained-ligand-policy.md) for fallback,
override, and diagnostic behavior.

Histidine protonation is disabled by default. Opt into deterministic PRAS-style
delta protonation with `PrasRatioHistidineProtonationRequest`; see
[histidine protonation](docs/histidine-protonation.md) for its ratio semantics
and limitations.

ProtRepair reads the first model from multi-model inputs and resolves source
variants into one canonical realization. Invalid coordinates, occupancies, and
B factors are rejected rather than silently repaired. The exact ingress rules
are documented in the [ingress policy](docs/ingress-policy.md).

## Further Reading

Choose the document that matches your task:

- [Getting started](docs/getting-started.md): complete a first repair run.
- [How-to recipes](docs/how-to.md): configure common repair tasks.
- [Workflow concepts](docs/concepts.md): understand goals, state, planning, and
  transformation.
- [Public API reference](docs/public-api.md): look up supported entrypoints and
  result contracts.
- [Documentation index](docs/README.md): find scientific, format, runtime, and
  maintainer reference material.

## Development

Pyrefly uses `.venv/bin/python` to resolve imports. From the repository root,
create and activate that environment, then install the development dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints/release.txt ".[dev]"
```

With `.venv` active, type-check and test the working tree:

```bash
python -m pyrefly check
PYTHONPATH="$PWD/src" PROTREPAIR_RELEASE_STRICT_RDKIT=1 python -m pytest \
  tests/unit tests/corpus tests/workflow -m "not benchmark" -q
```

The [release checklist](docs/release-checklist.md) also covers Ruff lint and
format checks, supported Python versions, and how to test a built wheel or sdist.

## License And Provenance

ProtRepair's own code is licensed under [MIT](LICENSE). The bundled CCP4
restraint data are distributed under the GNU LGPL version 3. See
[Third-Party Notices](THIRD_PARTY_NOTICES.md) for the terms and sources of
bundled materials.

ProtRepair descends from the original
[PRAS](https://github.com/osita-sunday-nnyigide/Pras_Server) project. Donor
hydrogen geometry follows the protein parameters in
[AMBER ff14SB](https://doi.org/10.1021/acs.jctc.5b00255), while donor-hydrogen
ranking retains PRAS's AMBER-derived nonbonded and torsion-search lineage.
RDKit readability is an interoperability check, not the scientific ranking
criterion.

Release notes are tracked in [CHANGELOG.md](CHANGELOG.md).
