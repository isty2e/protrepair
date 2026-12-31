"""Bind current positions to input declarations and independently checked fits."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

from protrepair.structure.geometry import ORIGINAL_FRAME, AtomGeometry, InputFrame
from protrepair.structure.labels import AtomRef, ResidueId
from protrepair.structure.observation import FieldGap, OccupancySign

if TYPE_CHECKING:
    from protrepair.structure.aggregate import ProteinStructure


@dataclass(frozen=True, slots=True)
class PositionEvidence:
    """Facts for one current point, without assigning a use to it.

    Parameters
    ----------
    geometry : AtomGeometry
        Current coordinates and carried fields.
    declaration : OccupancySign or FieldGap
        Evidence on the original slot, independent of the reader's number.
    input_frame : InputFrame or None
        Motion since the matched input point. A fit cannot supply this,
        even when the fitted XYZ agree with the input.
    occupancy_changed : bool
        The current field differs from the matched input's carried value.
        This is independent of the input declaration and of motion.
    accepted, unresolved : bool
        Placement support and dependent exclusions on this branch.
    without_observation : bool
        A canonical carrier supplied without an input observation. Its
        directly supplied points can constrain a local fit but establish
        no source declaration.
    """

    geometry: AtomGeometry
    declaration: OccupancySign | FieldGap
    input_frame: InputFrame | None
    occupancy_changed: bool
    accepted: bool
    unresolved: bool
    without_observation: bool

    def finite_point(self) -> bool:
        """Check the stored fields without assigning the point a role."""
        value = self.geometry.occupancy
        return (value is None or 0 <= value <= 1) and all(
            map(isfinite, self.geometry.position)
        )

    def measured_direction_operand(self) -> bool:
        """Require a positive declaration and an independent input position."""
        return (
            self.input_frame is not None
            and self.declaration is OccupancySign.POSITIVE
            and not self.unresolved
            and not self.accepted
            and self.finite_point()
        )

    def shares_observed_direction(self, other: "PositionEvidence") -> bool:
        """Require both endpoints in the same retained input frame."""
        return (
            self.measured_direction_operand()
            and other.measured_direction_operand()
            and self.input_frame == other.input_frame
        )

    def supports_fixed_fit(self) -> bool:
        """Use the current point of a positive input site as a fixed fit constraint."""
        if self.accepted or self.unresolved or not self.finite_point():
            return False
        if self.declaration is not OccupancySign.POSITIVE:
            return False
        # Keep a declared positive even if conversion rounded it to zero.
        # An explicit edit withdrawing the field cannot claim that exception.
        return not self.occupancy_changed or self.geometry.has_positive_occupancy()

    def supports_scaffold_fit(self) -> bool:
        """Allow a directly supplied heavy scaffold, not an orphaned file frame."""
        if self.without_observation and self.geometry.position_basis == "supplied":
            return (
                self.can_check_position()
                and not self.accepted
                and self.geometry.has_positive_occupancy()
            )
        return self.supports_fixed_fit()

    def supports_backbone_fit(self) -> bool:
        """A requested backbone fit may also use fixed programmatic coordinates."""
        if not self.without_observation:
            return self.supports_fixed_fit()
        return (
            self.can_check_position()
            and not self.backbone_target()
            and not self.accepted
            and self.geometry.position_basis != "placed"
        )

    def backbone_target(self) -> bool:
        """Select a current zero site for the explicitly requested backbone fit."""
        return self.geometry.occupancy == 0 and (
            self.declaration is OccupancySign.ZERO
            or self.occupancy_changed
            or self.without_observation
        )

    def source_placeholder(self) -> bool:
        """Require an explicit zero on an input point that has not been fitted."""
        return (
            self.input_frame is not None
            and self.declaration is OccupancySign.ZERO
            and not self.accepted
        )

    def can_check_position(self) -> bool:
        """Test a held point, not its suitability as an independent fit anchor."""
        return (
            not self.unresolved
            and not self.source_placeholder()
            and self.finite_point()
        )


class ResiduePositions:
    """Read one residue under the coordinate bindings of the current call.

    Parameters
    ----------
    structure : ProteinStructure
        Current carrier. Source rows are addressed in the original observation.
    rid : ResidueId
        Occurrence whose attachments the caller is checking.
    accepted, unresolved : frozenset of str
        Current fits and blocked sites. Leave both empty when checking
        the fit itself, which cannot rely on its own acceptance.
    """

    def __init__(
        self,
        structure: "ProteinStructure",
        rid: ResidueId,
        *,
        accepted: frozenset[str] = frozenset(),
        unresolved: frozenset[str] = frozenset(),
    ) -> None:
        self._structure = structure
        self._rid = rid
        self._unresolved = unresolved
        self._accepted = accepted
        obs = structure.provenance.ingress.observation
        self._observation = None
        if obs is None:
            return
        c = structure.constitution
        current = c.residue_site_at(c.residue_index(rid))
        original = obs.constitution.residue_or_ligand(rid)
        if original is not None and (
            original.component_id
            == structure.provenance.deposited_polymer_component(current)
            and c.role_at(c.residue_index(rid))
            == obs.constitution.role_at(obs.constitution.residue_index(rid))
        ):
            self._observation = obs

    def read(self, name: str) -> PositionEvidence:
        """Read a present atom without looking up its current slot in a source table."""
        ref = AtomRef(self._rid, name)
        structure = self._structure
        c = structure.constitution
        i = c.atom_index(ref)
        g = structure.geometry.atom_geometry(i)
        obs = self._observation
        declaration: OccupancySign | FieldGap = FieldGap.UNBOUND
        frame = None
        occupancy_changed = False
        if obs is not None:
            old = obs.constitution.resolve_atom_index(ref)
            if (
                old is not None
                and obs.constitution.atom_site_at(old) == c.atom_site_at(i)
                and (
                    structure.provenance.replacement_for(self._rid) is None
                    or name in {"N", "CA", "C", "O"}
                )
                and obs.geometry.atom_geometry(old).altloc == g.altloc
            ):
                if obs.occupancy_signs:
                    declaration = obs.occupancy_signs[old.value]
                original = obs.geometry.atom_geometry(old)
                basis = g.position_basis
                if isinstance(basis, InputFrame) and (
                    basis != ORIGINAL_FRAME or g.position == original.position
                ):
                    frame = basis
                occupancy_changed = original.occupancy != g.occupancy
        return PositionEvidence(
            g,
            declaration,
            frame,
            occupancy_changed,
            name in self._accepted,
            name in self._unresolved,
            structure.provenance.ingress.observation is None,
        )
