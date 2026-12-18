"""Configuration to process one stack as overlapping time segments."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator
from ruamel.yaml import YAML
from typing_extensions import Self

from dolphin._types import PathOrStr

from ._displacement import DisplacementWorkflow

__all__ = [
    "ParallelDisplacementWorkflow",
    "SegmentOptions",
    "load_workflow",
    "workflow_from_dict",
]

# One segment has 1.25 years of acquisitions and shares 0.25 years with the
# next segment. Each segment thus starts one year after the segment before
# it, and the shared dates of all segments are in the same season.
DEFAULT_SEGMENT_DAYS = 456
DEFAULT_OVERLAP_DAYS = 91


class SegmentOptions(BaseModel, extra="forbid"):
    """Options to divide the acquisitions of a stack into overlapping segments.

    Give the size of a segment in days (`segment_days` and `overlap_days`) or
    in acquisitions (`segment_size` and `overlap_size`).
    """

    segment_size: Optional[int] = Field(
        None,
        ge=2,
        description=(
            "Number of acquisitions in one segment. Set `overlap_size` also. Do not"
            " set `segment_days` or `overlap_days`."
        ),
    )
    overlap_size: Optional[int] = Field(
        None,
        ge=1,
        description="Number of acquisitions that two consecutive segments share.",
    )
    segment_days: Optional[int] = Field(
        None,
        ge=1,
        description=(
            "Maximum time span of one segment in days. If `segment_size` is not"
            f" set, the default is {DEFAULT_SEGMENT_DAYS} (1.25 years)."
        ),
    )
    overlap_days: Optional[int] = Field(
        None,
        ge=1,
        description=(
            "Time span in days that two consecutive segments share. If"
            f" `segment_size` is not set, the default is {DEFAULT_OVERLAP_DAYS}"
            " (0.25 years)."
        ),
    )
    merge_method: Literal["linear_blend", "mean"] = Field(
        "linear_blend",
        description=(
            "Method to combine the estimates of two segments at a shared date."
            " `linear_blend`: the weight of the later segment increases linearly"
            " through the overlap. `mean`: the mean of the estimates."
        ),
    )

    @model_validator(mode="after")
    def _check_size(self) -> Self:
        if (self.segment_size is None) != (self.overlap_size is None):
            raise ValueError("Set segment_size and overlap_size together")
        if self.segment_size is not None and self.overlap_size is not None:
            if self.segment_days is not None or self.overlap_days is not None:
                msg = "Set the segment size in acquisitions or in days, not both"
                raise ValueError(msg)
            if self.overlap_size >= self.segment_size:
                raise ValueError("overlap_size must be smaller than segment_size")
            return self

        # Keep the days that are in effect in the model. A model that is
        # written to a file and loaded again then has the same segments.
        if self.segment_days is None:
            self.segment_days = DEFAULT_SEGMENT_DAYS
        if self.overlap_days is None:
            self.overlap_days = DEFAULT_OVERLAP_DAYS
        if self.overlap_days >= self.segment_days:
            raise ValueError("overlap_days must be smaller than segment_days")
        return self


class ParallelDisplacementWorkflow(DisplacementWorkflow):
    """Configuration to process a stack as overlapping time segments.

    The workflow runs the displacement workflow on each segment, and merges
    the time series of the segments into one time series.
    """

    segment_options: SegmentOptions = Field(default_factory=SegmentOptions)
    n_workers: int = Field(
        1,
        ge=1,
        description="Maximum number of segments to process at the same time.",
    )

    @model_validator(mode="after")
    def _check_inputs(self) -> Self:
        if not self.unwrap_options.run_unwrap:
            raise ValueError("The merge of the segments requires run_unwrap")
        if not self.timeseries_options.run_inversion:
            raise ValueError("The merge of the segments requires run_inversion")
        if self.timeseries_options.run_velocity and len(self.cslc_file_list) < 3:
            raise ValueError("run_velocity requires three or more SLCs")
        if self.output_options.extra_reference_date is not None:
            raise ValueError("Segments do not support extra_reference_date")
        if any("compressed" in str(p).lower() for p in self.cslc_file_list):
            raise ValueError("Segments do not support compressed SLCs as inputs")
        return self


def load_workflow(
    yaml_path: PathOrStr,
) -> DisplacementWorkflow | ParallelDisplacementWorkflow:
    """Load the workflow configuration that a YAML file selects.

    Parameters
    ----------
    yaml_path : PathOrStr
        Path to the YAML file.

    Returns
    -------
    DisplacementWorkflow | ParallelDisplacementWorkflow
        See `workflow_from_dict`.

    """
    with open(yaml_path) as f:
        data = YAML(typ="safe").load(f)
    return workflow_from_dict(data)


def workflow_from_dict(
    data: Mapping[str, Any],
) -> DisplacementWorkflow | ParallelDisplacementWorkflow:
    """Make the workflow configuration that a mapping of options selects.

    Parameters
    ----------
    data : Mapping[str, Any]
        Options of the workflow.

    Returns
    -------
    DisplacementWorkflow | ParallelDisplacementWorkflow
        A `ParallelDisplacementWorkflow` if `data` has `segment_options`.
        If not, a `DisplacementWorkflow`.

    Raises
    ------
    TypeError
        If `data` is not a mapping.

    """
    if not isinstance(data, Mapping):
        msg = f"Expected a mapping of workflow options, got {type(data).__name__}"
        raise TypeError(msg)
    if data.get("segment_options") is not None:
        return ParallelDisplacementWorkflow.model_validate(data)
    return DisplacementWorkflow.model_validate(data)
