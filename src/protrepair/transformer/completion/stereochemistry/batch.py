"""Canonical batch model for side-chain stereochemistry correction."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

from protrepair.chemistry import ComponentLibrary
from protrepair.diagnostics import (
    SidechainStereochemistryViolation,
    StereochemistryReport,
    detect_sidechain_stereochemistry,
)
from protrepair.diagnostics.events import RepairEvent, ValidationIssue
from protrepair.diagnostics.kinds import RepairEventKind
from protrepair.errors import ResidueNotFoundError
from protrepair.structure.aggregate import ProteinStructure
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.transformer.completion.shared.domain import CompletionResiduePayload
from protrepair.transformer.result import TransformationResult


@dataclass(frozen=True, slots=True)
class StereochemistryCorrectionBatch:
    """Canonical batch of localized stereochemistry corrections."""

    violations_by_residue: Mapping[
        ResidueId, tuple[SidechainStereochemistryViolation, ...]
    ]

    @classmethod
    def from_violations(
        cls,
        violations: tuple[SidechainStereochemistryViolation, ...],
    ) -> "StereochemistryCorrectionBatch":
        """Group stereochemistry violations into one canonical correction batch."""

        grouped: dict[ResidueId, list[SidechainStereochemistryViolation]] = defaultdict(
            list
        )
        for violation in violations:
            grouped[violation.residue_id].append(violation)

        return cls(
            violations_by_residue={
                residue_id: tuple(grouped_violations)
                for residue_id, grouped_violations in grouped.items()
            }
        )

    def is_empty(self) -> bool:
        """Return whether this batch contains no correction work."""

        return not self.violations_by_residue

    def corrected_residue_ids(self) -> frozenset[ResidueId]:
        """Return residue ids selected for localized stereochemistry rebuild."""

        return frozenset(self.violations_by_residue)

    def prepared_structure(
        self,
        structure: ProteinStructure,
        *,
        component_library: ComponentLibrary,
    ) -> ProteinStructure:
        """Drop correction subtrees so heavy-atom completion can rebuild them.

        Each payload is derived from the unchanged input because selected
        correction subtrees are residue-local and independent within a batch.
        """

        prepared_residue_facets = []
        for residue_id in self.corrected_residue_ids():
            prepared_residue = self.prepared_payload(
                _completion_payload_for_structure(structure, residue_id),
                component_library=component_library,
            )
            prepared_residue_facets.append(
                (
                    prepared_residue.residue_site,
                    prepared_residue.residue_geometry,
                    prepared_residue.formal_charge_by_atom_name,
                )
            )

        return structure.with_updated_residue_facets_batch(prepared_residue_facets)

    def prepared_payload(
        self,
        residue: CompletionResiduePayload,
        *,
        component_library: ComponentLibrary,
    ) -> CompletionResiduePayload:
        """Drop the local correction subtree for one residue if selected."""

        violations = self.violations_by_residue.get(residue.residue_id)
        if violations is None:
            return residue

        corrected_atom_names = self.corrected_atom_names_for_residue(
            residue,
            component_library=component_library,
            violations=violations,
        )
        if not corrected_atom_names:
            return residue

        return residue.without_atom_sites(corrected_atom_names)

    def merged_structure(
        self,
        *,
        original_structure: ProteinStructure,
        corrected_heavy_structure: ProteinStructure,
    ) -> ProteinStructure:
        """Merge corrected heavy residues back onto the original structure."""

        corrected_residue_ids = self.corrected_residue_ids()
        if not corrected_residue_ids:
            return original_structure

        corrected_residue_facets = []
        for residue_id in corrected_residue_ids:
            corrected_residue = _completion_payload_for_structure(
                corrected_heavy_structure,
                residue_id,
            )
            corrected_residue_facets.append(
                (
                    corrected_residue.residue_site,
                    corrected_residue.residue_geometry,
                    corrected_residue.formal_charge_by_atom_name,
                )
            )

        return original_structure.with_updated_residue_facets_batch(
            corrected_residue_facets
        )

    def completed_result(
        self,
        *,
        original_structure: ProteinStructure,
        heavy_repair_result: TransformationResult,
        component_library: ComponentLibrary,
    ) -> tuple[TransformationResult, frozenset[ResidueId]]:
        """Publish only independently verified corrections.

        Parameters
        ----------
        original_structure : ProteinStructure
            Source of all residues whose correction is not retained.
        heavy_repair_result : TransformationResult
            Proposed heavy atoms after rebuilding the selected subtrees.
        component_library : ComponentLibrary
            The same templates used to identify the original violations.

        Returns
        -------
        tuple[TransformationResult, frozenset[ResidueId]]
            Verified structure and events, and the residues eligible for H restoration.
        """

        retained = self
        targets = self.corrected_residue_ids()
        while True:
            merged = retained.merged_structure(
                original_structure=original_structure,
                corrected_heavy_structure=heavy_repair_result.structure,
            )
            report = detect_sidechain_stereochemistry(
                merged, component_library=component_library, residue_ids=targets
            )
            confirmed = retained._confirmed_rebuilds(original_structure, merged, report)
            if confirmed == retained:
                break
            # Restoring a neighbor can invalidate a modeled backbone on this branch.
            # Each retry removes at least one residue and never proposes new atoms.
            retained = confirmed

        selected = retained.corrected_residue_ids()
        heavy_repairs = tuple(
            event
            for event in heavy_repair_result.repairs
            if event.residue_id in selected
        )
        correction_repairs = retained._correction_repairs(
            corrected_heavy_structure=merged,
            component_library=component_library,
        )
        return TransformationResult(
            structure=merged,
            repairs=(*heavy_repairs, *correction_repairs),
            issues=(*heavy_repair_result.issues, *self.remaining_issues(report)),
        ), selected

    def _confirmed_rebuilds(
        self,
        original: ProteinStructure,
        merged: ProteinStructure,
        report: StereochemistryReport,
    ) -> "StereochemistryCorrectionBatch":
        passed = frozenset(report.consistent_centers).difference(
            report.unassessed_centers
        )
        failed = {violation.residue_id for violation in report.violations}
        confirmed = {}
        for rid, violations in self.violations_by_residue.items():
            if rid in failed or any(
                AtomRef(rid, violation.center_atom_name) not in passed
                for violation in violations
            ):
                continue
            before = original.constitution.residue_site_at(
                original.constitution.residue_index(rid)
            )
            after = merged.constitution.residue_site_at(
                merged.constitution.residue_index(rid)
            )
            sites = frozenset(after.atom_sites)
            if before.component_id == after.component_id and all(
                atom.is_hydrogen() or atom in sites for atom in before.atom_sites
            ):
                confirmed[rid] = violations

        return StereochemistryCorrectionBatch(confirmed)

    def remaining_issues(
        self,
        report: StereochemistryReport,
    ) -> tuple[ValidationIssue, ...]:
        """Return unresolved stereochemistry issues for residues in this batch."""

        corrected_residue_ids = self.corrected_residue_ids()
        return tuple(
            issue
            for issue in report.to_issues()
            if issue.residue_id in corrected_residue_ids
        )

    def _correction_repairs(
        self,
        *,
        corrected_heavy_structure: ProteinStructure,
        component_library: ComponentLibrary,
    ) -> tuple[RepairEvent, ...]:
        """Record corrections only for the verified subset."""

        repairs: list[RepairEvent] = []
        for residue_id, violations in self.violations_by_residue.items():
            corrected_residue = _completion_payload_for_structure(
                corrected_heavy_structure,
                residue_id,
            )
            repairs.append(
                RepairEvent.for_residue(
                    kind=RepairEventKind.STEREOCHEMISTRY_CORRECTED,
                    residue_id=residue_id,
                    component_id=corrected_residue.component_id,
                    atom_names=self.corrected_atom_names_for_residue(
                        corrected_residue,
                        component_library=component_library,
                        violations=violations,
                    ),
                    details=(
                        "localized side-chain chirality correction"
                        if len(violations) == 1
                        else (
                            "localized side-chain chirality correction "
                            "at multiple centers"
                        )
                    ),
                )
            )

        return tuple(repairs)

    def corrected_atom_names_for_residue(
        self,
        residue: CompletionResiduePayload,
        *,
        component_library: ComponentLibrary,
        violations: tuple[SidechainStereochemistryViolation, ...],
    ) -> tuple[str, ...]:
        """Return subtree atoms that should be rebuilt for one corrected residue."""

        template = component_library.get(residue.component_id)
        if template is None:
            return ()

        atom_names_to_correct: set[str] = set()
        for violation in violations:
            center_semantics = template.tetrahedral_center(
                center_atom_name=violation.center_atom_name,
                ordered_neighbor_atom_names=violation.ordered_neighbor_atom_names,
            )
            if center_semantics is None:
                continue

            atom_names_to_correct.update(
                template.correction_subtree_atom_names(center_semantics)
            )

        return tuple(
            atom_name
            for atom_name in template.ordered_atom_names()
            if atom_name in atom_names_to_correct
        )


def _completion_payload_for_structure(
    structure: ProteinStructure,
    residue_id: ResidueId,
) -> CompletionResiduePayload:
    """Resolve one facet-native residue payload from a structure."""

    residue_site = structure.constitution.residue_or_ligand(residue_id)
    if residue_site is None:
        raise ResidueNotFoundError(
            f"structure has no residue {residue_id.display_token()}"
        )

    residue_index = structure.constitution.residue_index(residue_id)
    residue_geometry = structure.geometry.residue_geometry(
        constitution=structure.constitution,
        residue_index=residue_index,
    )

    return CompletionResiduePayload(
        residue_site=residue_site,
        residue_geometry=residue_geometry,
        formal_charge_by_atom_name=(
            structure.topology.residue_formal_charge_by_atom_name(
                constitution=structure.constitution,
                residue_index=residue_index,
            )
        ),
    )
