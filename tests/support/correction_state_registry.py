"""Registry of correction-state cases over synthetic and extracted inputs."""

from protrepair.state.domain import (
    BackboneHeavyAtomCompletenessState,
    ClashState,
    ComponentSupportState,
    HydrogenApplicabilityState,
    HydrogenCoverageState,
    SidechainHeavyAtomCompletenessState,
    TopologyAvailabilityAspect,
    TopologyAvailabilityState,
)
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.transformer.completion.hydrogen import add_hydrogens
from protrepair.transformer.local import LocalScopeSpec
from tests.support.correction_state_dsl import (
    CorrectionStateCase,
    LocalExpectation,
    TopologyExpectation,
)
from tests.support.correction_state_fixtures import (
    build_chain,
    build_residue,
    build_structure,
    hydrogenated_refinement_fixture,
    residue_bond_specs,
    with_topology_bonds,
)

CORRECTION_STATE_CASES: dict[str, CorrectionStateCase] = {
    "unsupported-component-local-stop": CorrectionStateCase(
        case_id="unsupported-component-local-stop",
        description="An unsupported residue is not ready for local relaxation.",
        structure_factory=lambda _library: build_structure(
            "unsupported-local-stop",
            (
                build_chain(
                    "A",
                    (
                        build_residue(
                            "UNK",
                            "A",
                            1,
                            ("N", "CA", "C", "O"),
                        ),
                    ),
                ),
            ),
        ),
        local=LocalExpectation(
            scope_spec=LocalScopeSpec.from_residues((ResidueId("A", 1),)),
            component_support_state=(
                ComponentSupportState.UNSUPPORTED_COMPONENTS_PRESENT
            ),
            backbone_heavy_atom_completeness_state=(
                BackboneHeavyAtomCompletenessState.COMPLETE
            ),
            sidechain_heavy_atom_completeness_state=(
                SidechainHeavyAtomCompletenessState.COMPLETE
            ),
            continuous_relaxation_ready=False,
            discrete_preparation_applicable=False,
            discrete_seeding_applicable=False,
            topology_expectations=(
                TopologyExpectation(
                    residue_id=ResidueId("A", 1),
                    aspect=TopologyAvailabilityAspect.HEAVY_ATOM_CONNECTIVITY,
                    state=TopologyAvailabilityState.UNSUPPORTED,
                ),
                TopologyExpectation(
                    residue_id=ResidueId("A", 1),
                    aspect=TopologyAvailabilityAspect.HYDROGEN_ATTACHMENTS,
                    state=TopologyAvailabilityState.UNSUPPORTED,
                ),
            ),
        ),
    ),
    "backbone-incomplete-local-stop": CorrectionStateCase(
        case_id="backbone-incomplete-local-stop",
        description="Backbone-incomplete residues block continuous relaxation.",
        structure_factory=lambda _library: build_structure(
            "backbone-incomplete-local-stop",
            (
                build_chain(
                    "A",
                    (build_residue("ALA", "A", 1, ("N", "CA")),),
                ),
            ),
        ),
        local=LocalExpectation(
            scope_spec=LocalScopeSpec.from_residues((ResidueId("A", 1),)),
            backbone_heavy_atom_completeness_state=(
                BackboneHeavyAtomCompletenessState.INCOMPLETE
            ),
            sidechain_heavy_atom_completeness_state=(
                SidechainHeavyAtomCompletenessState.INCOMPLETE
            ),
            continuous_relaxation_ready=False,
            topology_expectations=(
                TopologyExpectation(
                    residue_id=ResidueId("A", 1),
                    aspect=TopologyAvailabilityAspect.HEAVY_ATOM_CONNECTIVITY,
                    state=TopologyAvailabilityState.ABSENT,
                ),
                TopologyExpectation(
                    residue_id=ResidueId("A", 1),
                    aspect=TopologyAvailabilityAspect.HYDROGEN_ATTACHMENTS,
                    state=TopologyAvailabilityState.ABSENT,
                ),
            ),
        ),
    ),
    "glycine-terminal-oxygen-and-hydrogens": CorrectionStateCase(
        case_id="glycine-terminal-oxygen-and-hydrogens",
        description="Glycine requires terminal oxygen and hydrogen completion.",
        structure_factory=lambda _library: with_topology_bonds(
            build_structure(
                "glycine-terminal-oxygen-and-hydrogens",
                (
                    build_chain(
                        "A",
                        (build_residue("GLY", "A", 1, ("N", "CA", "C", "O")),),
                    ),
                ),
            ),
            *residue_bond_specs(
                ResidueId("A", 1),
                (("N", "CA"), ("CA", "C"), ("C", "O")),
            ),
        ),
        local=LocalExpectation(
            scope_spec=LocalScopeSpec.from_residues((ResidueId("A", 1),)),
            hydrogen_applicability_state=HydrogenApplicabilityState.APPLICABLE,
            hydrogen_coverage_state=HydrogenCoverageState.NONE,
            continuous_relaxation_ready=False,
            topology_expectations=(
                TopologyExpectation(
                    residue_id=ResidueId("A", 1),
                    aspect=TopologyAvailabilityAspect.HEAVY_ATOM_CONNECTIVITY,
                    state=TopologyAvailabilityState.PRESENT,
                ),
                TopologyExpectation(
                    residue_id=ResidueId("A", 1),
                    aspect=TopologyAvailabilityAspect.HYDROGEN_ATTACHMENTS,
                    state=TopologyAvailabilityState.ABSENT,
                ),
            ),
        ),
    ),
    "heterogeneous-workflow-partition": CorrectionStateCase(
        case_id="heterogeneous-workflow-partition",
        description=(
            "A supported neighbor can gain hydrogens beside an unsupported residue."
        ),
        structure_factory=lambda _library: build_structure(
            "heterogeneous-workflow",
            (
                build_chain(
                    "A",
                    (
                        build_residue("GLY", "A", 1, ("N", "CA", "C", "O")),
                        build_residue("UNK", "A", 2, ("N", "CA", "C", "O")),
                    ),
                ),
            ),
            bonded=True,
        ),
        local=LocalExpectation(
            scope_spec=LocalScopeSpec.from_residues((ResidueId("A", 1),)),
            hydrogen_applicability_state=HydrogenApplicabilityState.APPLICABLE,
            hydrogen_coverage_state=HydrogenCoverageState.NONE,
            continuous_relaxation_ready=False,
        ),
    ),
    "hydrogenated-cropped-boundary-supported": CorrectionStateCase(
        case_id="hydrogenated-cropped-boundary-supported",
        description=(
            "Hydrogenated Thr can use modeled peptide boundaries without "
            "asserting that its cropped neighbors have realized source chemistry."
        ),
        structure_factory=lambda component_library: hydrogenated_refinement_fixture(
            "1bkr-thr101",
            component_library=component_library,
        ),
        local=LocalExpectation(
            scope_spec=LocalScopeSpec.from_residues((ResidueId("A", 101),)),
            clash_state=ClashState.NONE,
            hydrogen_applicability_state=HydrogenApplicabilityState.APPLICABLE,
            hydrogen_coverage_state=HydrogenCoverageState.COMPLETE,
            continuous_relaxation_ready=True,
            topology_expectations=(
                TopologyExpectation(
                    residue_id=ResidueId("A", 101),
                    aspect=TopologyAvailabilityAspect.HEAVY_ATOM_CONNECTIVITY,
                    state=TopologyAvailabilityState.PRESENT,
                ),
                TopologyExpectation(
                    residue_id=ResidueId("A", 101),
                    aspect=TopologyAvailabilityAspect.HYDROGEN_ATTACHMENTS,
                    state=TopologyAvailabilityState.PRESENT,
                ),
            ),
        ),
    ),
    "topology-blocked-preparation": CorrectionStateCase(
        case_id="topology-blocked-preparation",
        description=(
            "Clashy hydrogenated coordinates should preserve graph-realizable "
            "topology and keep local relaxation ready."
        ),
        structure_factory=lambda _library: (
            add_hydrogens(
                with_topology_bonds(
                    build_structure(
                        "topology-coordinate-blocked",
                        (
                            build_chain(
                                "A",
                                (
                                    build_residue(
                                        "SER",
                                        "A",
                                        1,
                                        (
                                            "N",
                                            "CA",
                                            "C",
                                            "O",
                                            "CB",
                                            "OG",
                                            "H1",
                                            "H2",
                                            "H3",
                                            "HA",
                                            "HB1",
                                            "HB2",
                                            "HG",
                                            "OXT",
                                        ),
                                    ),
                                ),
                            ),
                            build_chain(
                                "B",
                                (
                                    build_residue(
                                        "SER",
                                        "B",
                                        1,
                                        (
                                            "N",
                                            "CA",
                                            "C",
                                            "O",
                                            "CB",
                                            "OG",
                                            "H1",
                                            "H2",
                                            "H3",
                                            "HA",
                                            "HB1",
                                            "HB2",
                                            "HG",
                                            "OXT",
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                    *residue_bond_specs(
                        ResidueId("A", 1),
                        (
                            ("N", "CA"),
                            ("CA", "C"),
                            ("C", "O"),
                            ("C", "OXT"),
                            ("CA", "CB"),
                            ("CB", "OG"),
                            ("CA", "HA"),
                            ("CB", "HB1"),
                            ("CB", "HB2"),
                            ("OG", "HG"),
                        ),
                    ),
                    *residue_bond_specs(
                        ResidueId("B", 1),
                        (
                            ("N", "CA"),
                            ("CA", "C"),
                            ("C", "O"),
                            ("C", "OXT"),
                            ("CA", "CB"),
                            ("CB", "OG"),
                            ("CA", "HA"),
                            ("CB", "HB1"),
                            ("CB", "HB2"),
                            ("OG", "HG"),
                        ),
                    ),
                )
            ).structure
        ),
        local=LocalExpectation(
            scope_spec=LocalScopeSpec.from_residues(
                (ResidueId("A", 1), ResidueId("B", 1))
            ),
            clash_state=ClashState.PRESENT,
            discrete_preparation_applicable=False,
            continuous_relaxation_ready=True,
            topology_expectations=(
                TopologyExpectation(
                    residue_id=ResidueId("A", 1),
                    aspect=TopologyAvailabilityAspect.HEAVY_ATOM_CONNECTIVITY,
                    state=TopologyAvailabilityState.PRESENT,
                ),
                TopologyExpectation(
                    residue_id=ResidueId("B", 1),
                    aspect=TopologyAvailabilityAspect.HEAVY_ATOM_CONNECTIVITY,
                    state=TopologyAvailabilityState.PRESENT,
                ),
                TopologyExpectation(
                    residue_id=ResidueId("A", 1),
                    aspect=TopologyAvailabilityAspect.HYDROGEN_ATTACHMENTS,
                    state=TopologyAvailabilityState.PRESENT,
                ),
                TopologyExpectation(
                    residue_id=ResidueId("B", 1),
                    aspect=TopologyAvailabilityAspect.HYDROGEN_ATTACHMENTS,
                    state=TopologyAvailabilityState.PRESENT,
                ),
            ),
        ),
    ),
    "chemistry-preparation-amide-flip": CorrectionStateCase(
        case_id="chemistry-preparation-amide-flip",
        description=(
            "Hydrogenated Asn amide-flip fixture with clash-free coordinates "
            "should expose chemistry preparation before relaxation."
        ),
        structure_factory=lambda component_library: hydrogenated_refinement_fixture(
            "1ywr-asn155",
            component_library=component_library,
        ),
        local=LocalExpectation(
            scope_spec=LocalScopeSpec.from_atoms_with_attached_hydrogens(
                (
                    AtomRef(ResidueId("A", 155), "CB"),
                    AtomRef(ResidueId("A", 155), "CG"),
                    AtomRef(ResidueId("A", 155), "OD1"),
                    AtomRef(ResidueId("A", 155), "ND2"),
                )
            ),
            clash_state=ClashState.NONE,
            continuous_relaxation_ready=False,
            discrete_preparation_applicable=True,
        ),
    ),
    "candidate-construction-branched-sidechain": CorrectionStateCase(
        case_id="candidate-construction-branched-sidechain",
        description="Hydrogenated Leu seed case should expose candidate construction.",
        structure_factory=lambda component_library: hydrogenated_refinement_fixture(
            "1xgo-leu253",
            component_library=component_library,
        ),
        local=LocalExpectation(
            scope_spec=LocalScopeSpec.from_residues((ResidueId("A", 253),)),
            continuous_relaxation_ready=True,
            discrete_seeding_applicable=True,
        ),
    ),
}
