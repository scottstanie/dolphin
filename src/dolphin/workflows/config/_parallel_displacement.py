"""Options to process one stack as overlapping time segments."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

__all__ = ["SegmentOptions"]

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
