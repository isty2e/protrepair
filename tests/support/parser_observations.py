"""Parser evidence for workflow tests independent of RDKit perception."""

from protrepair.diagnostics.parser_readability import (
    RDKitNoConectParserReadabilityProbe,
    RDKitParserProblemWitness,
    RDKitProximityBondCluster,
    RDKitProximityBondWitness,
)
from protrepair.structure.labels import AtomRef, ResidueId


def parser_witness_clusters(
    residue_id: ResidueId,
    extra_bond_count: int,
) -> tuple[RDKitProximityBondCluster, ...]:
    if extra_bond_count <= 0:
        return ()

    witnesses = tuple(
        RDKitProximityBondWitness(
            atom_ref_1=AtomRef(residue_id, f"N{index}"),
            atom_ref_2=AtomRef(residue_id, f"CA{index}"),
            element_1="N",
            element_2="C",
            is_known_component_bond=False,
        )
        for index in range(extra_bond_count)
    )
    return (
        RDKitProximityBondCluster(
            residue_ids=(residue_id,),
            bonds=witnesses,
        ),
    )


def parser_probe_from_clusters(
    clusters: tuple[RDKitProximityBondCluster, ...],
) -> RDKitNoConectParserReadabilityProbe:
    if not clusters:
        return RDKitNoConectParserReadabilityProbe(
            sanitize_readable=True,
            residue_problem_witnesses=(),
            structure_messages=(),
        )

    return RDKitNoConectParserReadabilityProbe(
        sanitize_readable=False,
        residue_problem_witnesses=tuple(
            RDKitParserProblemWitness(
                residue_id=cluster.residue_ids[0],
                atom_names=("N", "CA"),
                messages=("fake parser problem",),
                proximity_bonds=cluster.bonds,
            )
            for cluster in clusters
        ),
        structure_messages=(),
    )


def mixed_parser_probe() -> RDKitNoConectParserReadabilityProbe:
    """Two extra heavy bonds and a separate misplaced hydrogen attachment."""
    rid = ResidueId("A", 1)
    probe = parser_probe_from_clusters(parser_witness_clusters(rid, 2))
    return RDKitNoConectParserReadabilityProbe(
        sanitize_readable=False,
        residue_problem_witnesses=probe.residue_problem_witnesses,
        structure_messages=(),
        hydrogen_attachment_witnesses=(
            RDKitProximityBondWitness(
                AtomRef(rid, "H"), AtomRef(rid, "CB"), "H", "C", False
            ),
        ),
    )
