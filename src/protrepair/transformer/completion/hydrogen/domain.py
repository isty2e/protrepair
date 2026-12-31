"""Rich domain models for residue-local hydrogen completion."""

from collections.abc import Sequence
from dataclasses import dataclass

from protrepair.chemistry import ResidueTemplate
from protrepair.chemistry.polar_contacts import PolarContactChemistry
from protrepair.geometry import Vec3
from protrepair.structure.labels import ResidueId
from protrepair.structure.slots import ResidueIndex
from protrepair.transformer.completion.hydrogen.rotatable import (
    RotatableHydrogenEnvironment,
    build_rotatable_hydrogen_environments,
)
from protrepair.transformer.completion.shared.domain import CompletionResiduePayload


@dataclass(frozen=True, slots=True)
class HydrogenCompletionEnvironment:
    """Chain-local environment shared by residue-local hydrogen sites."""

    rotatable_environments: tuple[RotatableHydrogenEnvironment, ...]
    disulfide_bonded_residue_ids: frozenset[ResidueId]

    def __post_init__(self) -> None:
        residue_ids = tuple(
            environment.residue_id for environment in self.rotatable_environments
        )
        if len(residue_ids) != len(set(residue_ids)):
            raise ValueError(
                "hydrogen completion environments must not repeat residue identities"
            )
        disulfide_residue_ids = frozenset(self.disulfide_bonded_residue_ids)
        if not disulfide_residue_ids.issubset(residue_ids):
            raise ValueError(
                "hydrogen completion disulfide ids must belong to the environment"
            )
        object.__setattr__(
            self,
            "disulfide_bonded_residue_ids",
            disulfide_residue_ids,
        )

    @classmethod
    def from_payloads(
        cls,
        residues: tuple[CompletionResiduePayload, ...],
        *,
        templates: Sequence[ResidueTemplate | None],
        polar_chemistry: PolarContactChemistry,
        disulfide_bonded_residue_ids: frozenset[ResidueId],
        fixed_hydrogens: tuple[Vec3, ...] = (),
    ) -> "HydrogenCompletionEnvironment":
        """Build the shared hydrogen environment for one chain residue tuple.

        Parameters
        ----------
        residues : tuple[CompletionResiduePayload, ...]
            Chain-local coordinate payloads used for placement.
        templates : Sequence[ResidueTemplate or None]
            Templates aligned with the payloads.
        polar_chemistry : PolarContactChemistry
            Current full-structure chemistry, including existing H evidence.
        disulfide_bonded_residue_ids : frozenset[ResidueId]
            Canonical disulfide members in this chain.
        fixed_hydrogens : tuple[Vec3, ...], optional
            Retained H/D/T positions across all chains after accounting for patch writes.

        Returns
        -------
        HydrogenCompletionEnvironment
            Placement environments sharing the same chemistry interpretation.

        Raises
        ------
        ValueError
            If payload/template alignment or residue membership is invalid.
        UnknownElementRadiusError
            If an active scoring site has no supported radius.
        """

        return cls(
            rotatable_environments=build_rotatable_hydrogen_environments(
                residues=residues,
                templates=templates,
                polar_chemistry=polar_chemistry,
                fixed_hydrogens=fixed_hydrogens,
            ),
            disulfide_bonded_residue_ids=disulfide_bonded_residue_ids,
        )


@dataclass(frozen=True, slots=True)
class HydrogenResidueSite:
    """A residue's position in the shared hydrogen placement environment."""

    residue_index: ResidueIndex
    environment: HydrogenCompletionEnvironment

    @property
    def rotatable_environment(self) -> RotatableHydrogenEnvironment:
        """Return the contacts for this residue's rotation search."""

        return self.environment.rotatable_environments[self.residue_index.value]

    def is_disulfide_bonded(self) -> bool:
        """Return whether this site has canonical disulfide topology."""

        return (
            self.rotatable_environment.residue_id
            in self.environment.disulfide_bonded_residue_ids
        )
