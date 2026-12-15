"""Configuration for independent displacement runs and their ensemble."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, PositiveFloat, model_validator
from typing_extensions import Self

from ._common import HalfWindow
from ._displacement import DisplacementWorkflow

__all__ = ["EnsembleOptions", "ParallelDisplacementWorkflow", "SegmentOptions"]


class SegmentOptions(BaseModel, extra="forbid"):
    """Split by elapsed days by default, or specify acquisition counts."""

    segment_size: int | None = Field(
        None, ge=2, description="Acquisitions per segment. Overrides segment_days."
    )
    overlap_size: int | None = Field(
        None, ge=1, description="Shared acquisitions when using segment_size."
    )
    segment_days: int = Field(456, ge=1, description="Maximum span in days.")
    overlap_days: int = Field(91, ge=1, description="Target overlap in days.")
    merge_method: Literal["linear_blend", "mean"] = "linear_blend"

    @model_validator(mode="after")
    def _check_size(self) -> Self:
        if (self.overlap_size is None) != (self.segment_size is None):
            raise ValueError("Set segment_size and overlap_size together")
        if self.segment_size is not None:
            defaults = type(self).model_fields
            if (
                self.segment_days != defaults["segment_days"].default
                or self.overlap_days != defaults["overlap_days"].default
            ):
                raise ValueError("Specify counts or days, not both")
            if self.overlap_size is not None and self.overlap_size >= self.segment_size:
                raise ValueError("overlap_size must be smaller than segment_size")
        elif self.overlap_days >= self.segment_days:
            raise ValueError("overlap_days must be smaller than segment_days")
        return self


class EnsembleOptions(BaseModel, extra="forbid", allow_inf_nan=False):
    """Simulate phase histories from the observed local sample correlation."""

    n_members: int = Field(30, ge=2, description="Number of synthetic runs.")
    seed: int = Field(0, ge=0, description="Seed for independent member streams.")
    batch_size: int | None = Field(
        None,
        ge=1,
        description=(
            "Generate this many members at once in temporary storage, keeping only "
            "their merged products. By default generate all members in one pass "
            "and retain intermediate files."
        ),
    )
    half_window: HalfWindow = Field(
        default_factory=lambda: HalfWindow(y=1, x=1),
        description="Half-widths of the simulation kernel in SLC pixels.",
    )
    gaussian_sigma: tuple[PositiveFloat, PositiveFloat] | None = Field(
        None,
        description=(
            "Gaussian standard deviations (row, column) in SLC pixels. "
            "Truncated at half_window. Omit for uniform weights."
        ),
    )


class ParallelDisplacementWorkflow(DisplacementWorkflow):
    """Run independent time segments and optionally propagate phase uncertainty."""

    segment_options: SegmentOptions | None = Field(
        default_factory=SegmentOptions,
        description="Use null to keep the ordinary sequential estimator.",
    )
    ensemble_options: EnsembleOptions | None = Field(
        None, description="Generate synthetic stacks and measure displacement spread."
    )
    n_workers: int = Field(
        1, ge=1, description="Maximum simultaneous member/segment displacement jobs."
    )

    @model_validator(mode="after")
    def _check_inputs(self) -> Self:
        if (
            not self.unwrap_options.run_unwrap
            or not self.timeseries_options.run_inversion
        ):
            raise ValueError("Merging requires unwrapping and time series inversion")
        if len(self.cslc_file_list) < 3 and self.timeseries_options.run_velocity:
            raise ValueError("Velocity requires at least two non-reference dates")
        if self.output_options.extra_reference_date is not None:
            raise ValueError("Each segment must have a single temporal reference")
        if any("compressed" in str(p).lower() for p in self.cslc_file_list):
            raise ValueError("Expected original acquisitions without compressed SLCs")
        if self.ensemble_options:
            sim = self.ensemble_options.half_window
            link = self.phase_linking.half_window
            if sim.x > link.x or sim.y > link.y:
                raise ValueError("Simulation kernel exceeds the phase-linking window")
        return self
