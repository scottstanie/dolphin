# Process a stack as overlapping time segments

## Purpose

Dolphin divides the acquisition dates of one SLC stack into overlapping time
segments. It runs the displacement workflow on each segment. Then it merges
the displacement time series of the segments into one time series.

- Each segment is one ministack. The phase linking of a segment uses all dates
  of the segment together. A segment does not use a compressed SLC.
- The segments do not use the results of each other. Dolphin can process
  them at the same time.
- All segments have the same spatial reference point.

## Procedure

1. Add `segment_options` to the configuration file of the displacement
   workflow. This example uses the default values:

    ```yaml
    cslc_file_list: slcs.txt
    work_directory: work
    input_options:
      cslc_date_fmt: "%Y%m%d"
    segment_options:
      segment_days: 456
      overlap_days: 91
      merge_method: linear_blend
    n_workers: 2
    ```

2. Use a work directory that contains no results of a different
   configuration.
3. Run `dolphin run dolphin_config.yaml`.

`dolphin run` selects the workflow from the file. A file that has
`segment_options` selects the workflow with segments. All other files select
the displacement workflow. `DisplacementWorkflow.from_yaml` does not accept a
file that has `segment_options` or `n_workers`.

To run the workflow from Python:

```python
from dolphin.workflows.config import load_workflow
from dolphin.workflows.parallel_displacement import run_workflow

if __name__ == "__main__":
    paths = run_workflow(load_workflow("dolphin_config.yaml"))
    print(paths.reference_point)
    print(paths.merged_timeseries_paths[-1])
```

`load_workflow` returns a `ParallelDisplacementWorkflow` for a file that has
`segment_options`, and a `DisplacementWorkflow` for all other files.
`workflow_from_dict` does the same for a dictionary of options.

## Configuration

`ParallelDisplacementWorkflow` has all options of `DisplacementWorkflow` and
these options:

| Option | Default | Description |
| --- | --- | --- |
| `segment_options.segment_days` | 456 | Maximum time between the first date and the last date of one segment, in days. |
| `segment_options.overlap_days` | 91 | Time that two consecutive segments share, in days. |
| `segment_options.segment_size` | `null` | Number of dates in one segment. |
| `segment_options.overlap_size` | `null` | Number of dates that two consecutive segments share. |
| `segment_options.merge_method` | `linear_blend` | Weights at a shared date: `linear_blend` or `mean`. See [Merge](#merge). |
| `n_workers` | 1 | Maximum number of segments that Dolphin processes at the same time. |

Give the size of a segment in days or in dates:

- `segment_options: {}` uses the default values in days. With these values,
  each segment starts one year after the segment before it, and has 1.25
  years of dates.
- `segment_options: {segment_size: 20, overlap_size: 5}` gives the size in
  dates. Set the two options together. Do not set `segment_days` or
  `overlap_days` with them.
- The overlap must be smaller than the segment.

These rules apply to the other options:

- All SLCs must have the same grid.
- Give one SLC for each acquisition date. If the stack has two acquisitions
  on one day, include the time in `input_options.cslc_date_fmt`.
- Do not give compressed SLCs as inputs.
- `unwrap_options.run_unwrap` and `timeseries_options.run_inversion` must be
  `true`.
- `output_options.extra_reference_date` must be `null`.
- `timeseries_options.run_velocity` needs three or more SLCs.
- The workflow does not use `phase_linking.ministack_size`.
- `interferogram_network` applies to each segment. `reference_idx` and
  `indexes` are indices into the dates of one segment.
- Each segment uses `worker_settings`, `unwrap_options.n_parallel_jobs` and
  `timeseries_options.num_parallel_blocks`. `n_workers` multiplies the
  number of processes and threads. All segments that use the GPU share it.

## Segments

`dolphin.workflows.segment.plan_segments` divides the dates:

- The first segment starts at the first date.
- With a size in days, a segment contains all dates that are not more than
  `segment_days` after its first date. The next segment starts at the first
  date that is not more than `overlap_days` before the last date of the
  segment.
- With a size in dates, a segment contains `segment_size` dates. The next
  segment starts `overlap_size` dates before the end of the segment. The last
  segment can have fewer dates.
- Two consecutive segments share one or more dates.
- Each segment has one or more dates that are not in the segment before it.
  If a gap in the dates leaves no new date after the start of the overlap,
  the next segment starts at the last date of the segment.
- If the time between two consecutive dates is more than `segment_days`,
  the workflow stops with an error.

The label of a segment is `segment_<start>_<stop>`. `<start>` is the index of
its first date in the stack, and `<stop>` is the index of its last date plus
one. The indices start at 0 and have four digits.

## Reference point

All segments use one reference point, because the merge cannot correct a
difference between the spatial references of two segments.

- If `timeseries_options.reference_point` is set, all segments use this
  `[row, column]`.
- If it is not set, the workflow first runs each segment through the
  unwrapping step. Then it selects the point with
  `dolphin.timeseries.select_reference_point`:
    - The point has a nonzero connected component label in all interferograms
      of all segments.
    - The quality of a pixel is the minimum of its temporal coherence in all
      segments.

The workflow stops with an error in these conditions:

- No pixel has a nonzero connected component label in all interferograms.
- An unwrapped interferogram or a displacement raster of a segment has no
  valid value at the reference point.

The workflow writes a warning to the log if the reference point has no
connected component label in an interferogram.

## Merge

`dolphin.workflows.segment.merge_timeseries` merges the segments in time
order. The displacement of a segment is zero at the first date of the segment.
The merged displacement is zero at the first date of the stack.

For each pixel of each segment after the first segment:

1. At each shared date, a tie is the merged value minus the value of the
   segment. Only finite values give a tie.
2. The offset of the segment is the median of the ties. The function adds the
   offset to all values of the segment.
3. At shared date `j` of `n` shared dates, the new merged value is
   `(1 - w) * merged + w * segment`:
    - `linear_blend`: `w = j / (n + 1)`. The weight of the segment increases
      through the shared dates.
    - `mean`: `w = 1 / (c + 1)`, where `c` is the number of segments that
      already have a finite value at this date. All segments have equal
      weight.
    - If only one of the two values is finite, the result is that value.
4. At the dates after the shared dates, the merged value is the value of the
   segment.
5. If the pixel has no tie, the merged value is NaN at the dates after the
   shared dates.

The function writes two rasters for each segment after the first segment:

- The tie count is the number of ties of the pixel.
- The tie residual is the largest absolute difference between a tie and the
  offset. It is zero for one tie, and NaN for no tie.

A residual of one half of a phase cycle or more shows that the two segments
have different unwrapping results at a shared date. One phase cycle is half
of the wavelength, or 2π radians. Examine the unwrapped interferograms of the
two segments at these pixels.

## Outputs

All paths are relative to `work_directory`.

| Path | Type | Content |
| --- | --- | --- |
| `parallel_config.json` | JSON | The configuration of the run, with all default values. |
| `parallel.log` | JSON lines | Log of the workflow. If `log_file` is set, the workflow writes the log to that file. |
| `observed/segment_<start>_<stop>/` | Folder | Work directory of the displacement workflow of one segment. It has the outputs and the `dolphin.log` of that workflow. |
| `observed/reference/reference_point.txt` | Text | Row and column of the reference point, as `row,column`. The workflow writes the files in this folder only if `timeseries_options.reference_point` is not set. |
| `observed/reference/min_temporal_coherence.tif` | Type of the temporal coherence rasters | Minimum of the temporal coherence in all segments. NaN where one or more segments have no data. |
| `observed/reference/conncomp_intersection.tif` | Type of the connected component rasters | 1 where all interferograms of all segments have a nonzero label. 0 where one or more labels are zero. |
| `observed/merged_timeseries/<first date>_<date>.tif` | float32, nodata NaN | Merged displacement at `<date>` with respect to the first date of the stack. One raster for each date after the first date. |
| `observed/merged_timeseries/velocity.tif` | float32, nodata NaN | Velocity from a line fit to the merged rasters. The workflow writes it if `timeseries_options.run_velocity` is `true`. |
| `observed/merged_timeseries/joins/segment_<start>_<stop>_tie_count.tif` | uint16, nodata 65535 | Tie count of the segment. |
| `observed/merged_timeseries/joins/segment_<start>_<stop>_residual.tif` | float32, nodata NaN | Tie residual of the segment, in the units of the displacement. |

- The displacement is in meters if `input_options.wavelength` is known, and
  in radians if it is not. The velocity is in meters / year or
  radians / year. A positive displacement is motion toward the radar.
- In the folder of a segment, the nodata value of the unwrapped
  interferograms and of the displacement rasters is NaN. A value of zero is
  valid data: the displacement at the reference point is zero.
- If `phase_linking.uncertainty_block_grid` is set, each segment writes
  [phase uncertainty rasters](phase-link-uncertainty.md#write-rasters-in-the-workflow).

`dolphin.workflows.parallel_displacement.run` returns a `ParallelOutputPaths`
object:

| Field | Content |
| --- | --- |
| `segments` | The segments, in time order. Each has `start`, `stop`, `dates` and `label`. |
| `segment_outputs` | The `OutputPaths` of the displacement workflow of each segment. |
| `reference_point` | Row and column of the reference point. |
| `merged_timeseries_paths` | The merged displacement rasters, in time order. |
| `velocity_path` | The velocity raster, or `None`. |
| `join_tie_count_paths` | The tie count rasters, one for each segment after the first segment. |
| `join_residual_paths` | The tie residual rasters, one for each segment after the first segment. |

## Second run in the same work directory

- If `parallel_config.json` is in the work directory and is not equal to the
  configuration, the workflow stops with an error. Use a new work directory
  for a different configuration.
- With the same configuration, each step of each segment uses the result
  files that it finds, as the displacement workflow does. The workflow
  writes the merged rasters, the tie rasters and the velocity again.
- The workflow does not examine the contents of the input files. If an input
  file changes, use a new work directory.

## Limits

- The merge removes one offset for each pixel of each segment. It does not
  correct an unwrapping error in a segment.
- If the two segments are different by the same number of phase cycles at
  all shared dates, the offset contains this difference and the tie residual
  is zero. The merge does not find this difference.
- With one shared date, the tie residual is always zero and gives no check.
  Use two or more shared dates to find differences between the segments.
- The tie count and the tie residual are not estimates of the uncertainty of
  the merged displacement.
- Two consecutive segments use the same SLCs at the shared dates. Their
  errors are not independent.
