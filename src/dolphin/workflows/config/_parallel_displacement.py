"""Configuration for independent displacement runs and their replicates."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, PositiveFloat, model_validator
from ruamel.yaml import YAML
from typing_extensions import Self

from ._common import HalfWindow
from ._displacement import PARALLEL_KEYS, DisplacementWorkflow

__all__ = [
    "EnsembleOptions",
    "JackknifeOptions",
    "ParallelDisplacementWorkflow",
    "SegmentOptions",
    "load_workflow",
    "workflow_from_dict",
]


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
    """Simulate phase histories from the observed local sample covariance."""

    n_members: int = Field(30, ge=2, description="Number of synthetic runs.")
    seed: int = Field(0, ge=0, description="Seed for independent member streams.")
    cache_input: bool = Field(
        False,
        description=(
            "Decode the observed SLCs once into a temporary, read-only stack "
            "shared by all simulated members and batches. Requires eight bytes "
            "per input pixel per date in the work directory."
        ),
    )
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
    noise: Literal["shared", "independent"] = Field(
        "shared",
        description=(
            "`shared` uses one complex noise vector per member at every pixel, so "
            "each member is the input convolved with a random kernel. "
            "`independent` draws a new vector at every pixel as in Olsen et al. "
            "(2023). The resulting spreads can differ on oversampled data."
        ),
    )
    amplitude: Literal["matched", "observed"] = Field(
        "matched",
        description=(
            "`matched` keeps each complex draw and rescales it to the observed "
            "mean power of its pixel. `observed` pairs the simulated phase with "
            "the observed amplitude on every date as in Olsen et al. (2023). "
            "Both transformations can change the covariance."
        ),
    )


class JackknifeOptions(BaseModel, extra="forbid"):
    """Rerun the workflow with one group of acquisitions removed at a time."""

    n_groups: int = Field(
        10,
        ge=2,
        description=(
            "Number of groups of acquisitions. Each replicate removes one group, "
            "so 10 removes about 10% of the dates and 2 is an even/odd split."
        ),
    )
    contiguous: bool = Field(
        False,
        description=(
            "Remove runs of consecutive acquisitions instead of every n-th one."
        ),
    )


class ParallelDisplacementWorkflow(DisplacementWorkflow):
    """Run independent time segments and/or replicates of the whole workflow."""

    segment_options: SegmentOptions | None = Field(
        None,
        description=(
            "Process overlapping time segments independently and merge them. "
            "Omit to keep the ordinary sequential estimator."
        ),
    )
    ensemble_options: EnsembleOptions | None = Field(
        None, description="Generate synthetic stacks and measure displacement spread."
    )
    jackknife_options: JackknifeOptions | None = Field(
        None, description="Measure the velocity spread when acquisitions are removed."
    )
    n_workers: int = Field(
        1, ge=1, description="Maximum simultaneous displacement jobs."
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
        if self.jackknife_options:
            if not self.timeseries_options.run_velocity:
                raise ValueError("The jackknife summarizes velocity: set run_velocity")
            dates = len(self.cslc_file_list) - 1
            groups = self.jackknife_options.n_groups
            if dates < groups:
                raise ValueError("More jackknife groups than removable acquisitions")
            if dates - (dates + groups - 1) // groups < 2:
                raise ValueError(
                    "Each jackknife replicate needs at least two non-reference dates"
                )
        return self


def load_workflow(
    yaml_path: Path | str,
) -> DisplacementWorkflow | ParallelDisplacementWorkflow:
    """Load the workflow class that a YAML file asks for.

    Pass the result to [dolphin.workflows.parallel_displacement.run_workflow][].
    """
    with open(yaml_path) as f:
        data = YAML(typ="safe").load(f)
    return workflow_from_dict(data)


def workflow_from_dict(
    data: Mapping[str, Any],
) -> DisplacementWorkflow | ParallelDisplacementWorkflow:
    """Validate a programmatic configuration with the same dispatch as YAML."""
    if not isinstance(data, Mapping):
        raise TypeError("Expected a mapping of displacement options")
    if any(data.get(key) is not None for key in PARALLEL_KEYS):
        return ParallelDisplacementWorkflow.model_validate(data)
    return DisplacementWorkflow.model_validate(data)
