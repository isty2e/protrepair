"""Parser compatibility facts for canonical structures."""

from dataclasses import dataclass, field

from protrepair.chemistry import ComponentLibrary
from protrepair.diagnostics.parser_readability import (
    RDKitNoConectParserReadabilityProbe,
    probe_rdkit_no_conect_parser_readability,
)
from protrepair.state.structure_axes import (
    ParserCompatibilityProfile,
    ParserCompatibilityState,
)
from protrepair.structure.aggregate import ProteinStructure


@dataclass(frozen=True, slots=True)
class StructureParserCompatibilityFacts:
    """Parser-profile compatibility observations over one canonical structure.

    The carrier includes retained waters. The probe is the non-water projection
    used for both summary metrics and localized planning witnesses.
    """

    carrier: ProteinStructure
    probe: RDKitNoConectParserReadabilityProbe
    extra_proximity_bond_count: int = field(init=False)
    extra_heavy_proximity_bond_count: int = field(init=False)

    def __post_init__(self) -> None:
        metrics = self.probe.metrics()
        object.__setattr__(
            self, "extra_proximity_bond_count", metrics.extra_proximity_bond_count
        )
        object.__setattr__(
            self,
            "extra_heavy_proximity_bond_count",
            metrics.extra_heavy_proximity_bond_count,
        )

    @property
    def profile(self) -> ParserCompatibilityProfile:
        """Identify the projection used to obtain the probe."""
        if self.carrier.constitution.waters:
            return ParserCompatibilityProfile.NON_WATER_RDKIT_NO_CONECT_SANITIZE
        return ParserCompatibilityProfile.RDKIT_NO_CONECT_SANITIZE

    @property
    def compatibility_state(self) -> ParserCompatibilityState:
        """Report sanitation independently of noncanonical attachments."""
        if self.probe.sanitize_readable is None:
            return ParserCompatibilityState.NOT_OBSERVED
        if self.probe.sanitize_readable:
            return ParserCompatibilityState.COMPATIBLE
        return ParserCompatibilityState.INCOMPATIBLE

    def has_parser_visible_proximity_burden(self) -> bool:
        """Return whether parser-visible false proximity remains observed."""

        return (
            self.compatibility_state is not ParserCompatibilityState.NOT_OBSERVED
            and self.extra_proximity_bond_count > 0
        )

    @classmethod
    def from_structure(
        cls,
        structure: ProteinStructure,
        *,
        component_library: ComponentLibrary | None = None,
    ) -> "StructureParserCompatibilityFacts":
        """Derive parser-profile compatibility facts from one structure."""

        probe = probe_rdkit_no_conect_parser_readability(
            structure.without_waters(), component_library=component_library
        )
        return cls(carrier=structure, probe=probe)


__all__ = ["StructureParserCompatibilityFacts"]
