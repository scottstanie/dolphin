# Process independent time segments and estimate displacement uncertainty

Use `dolphin run-parallel` on one co-registered SLC grid. It runs Dolphin
through phase linking, unwrapping and inversion independently for each time
segment, then combines the series before fitting velocity. An optional
ensemble repeats that entire procedure on simulated SLCs.

## Quick start

Start with a displacement YAML and add `segment_options`, `ensemble_options`
and `n_workers`. For example, save this as `parallel.yaml` and put one input
path per line in `slcs.txt`.

```yaml
cslc_file_list: slcs.txt
work_directory: parallel_run
input_options:
  cslc_date_fmt: "%Y%m%d"
  wavelength: 0.24393202441008952  # metres, NISAR L-band example
phase_linking:
  half_window: {y: 12, x: 6}
  shp_method: rect
  use_evd: true
  write_crlb: false
ps_options:
  amp_dispersion_threshold: 0.0
output_options:
  strides: {y: 8, x: 4}
interferogram_network:
  max_bandwidth: 2
unwrap_options:
  unwrap_method: whirlwind
  n_parallel_jobs: 2
  whirlwind_options:
    num_threads: 3
    interpolate: true
    interp_cutoff: 0.3
timeseries_options:
  method: L1
  run_velocity: true
worker_settings:
  threads_per_worker: 3
  n_parallel_bursts: 1
n_workers: 3
segment_options:
  segment_days: 456
  overlap_days: 91
  merge_method: linear_blend
ensemble_options:
  n_members: 30
  seed: 2638
  half_window: {y: 3, x: 1}
  batch_size: 3
```

```sh
dolphin run-parallel parallel.yaml
```

This example uses the optional Whirlwind installation. The standard
`unwrap_options` apply. For a Sarlet stack, point the list at the
coregistered complex images. For NISAR HDF5, set
`input_options.subdataset` to the polarization, for example
`/science/LSAR/GSLC/grids/frequencyA/HH`. Supply one input per distinct
acquisition time. For multiple acquisitions in a day, include the time in
`cslc_date_fmt`. All inputs must already share one pixel grid.

- For a real segmented solution alone, omit `ensemble_options`.
- To test shorter stacks, replace the entire `segment_options` block with
  `segment_options: {segment_size: 10, overlap_size: 4}` to count scenes.
- To run the ensemble on the ordinary sequential workflow, set
  `segment_options: null` and choose `phase_linking.ministack_size`.
- To process a whole stack in one pass, set `segment_size` at least as
  large as the number of dates and `overlap_size` to 1.

The Python entry point returns paths for downstream analysis.

```python
from dolphin.workflows import parallel_displacement
from dolphin.workflows.config import ParallelDisplacementWorkflow

if __name__ == "__main__":
    cfg = ParallelDisplacementWorkflow.from_yaml("parallel.yaml")
    result = parallel_displacement.run(cfg)
    print(result.reference_point, result.merged_timeseries_paths[-1])
    print(result.std_paths, result.count_paths)
```

## How the dates join

The defaults span up to 456 days per segment and target 91 days of
overlap. Day windows include both endpoints. At least one date must be
shared and each new segment must extend the series. A sampling gap larger
than the window raises an error. Each segment gets one phase-linking
ministack, independent of the input `ministack_size`. Compressed outputs
can be inspected but are never passed between segments. Use a connected
network within every segment. Explicit network indices are local.

Supply `timeseries_options.reference_point` as `[row, column]` on the
output grid to run every segment concurrently. Otherwise the first real
segment selects the spatial reference before the remaining jobs launch.
Every synthetic run uses that point as well. Missing unwrapped data at the
reference raises an error. A finite reference without a positive component
label produces a warning. Check reference connectivity and temporal
coherence separately, especially when a small crop limits the available
reference area.

Each segment starts at zero on its first acquisition. For each pixel,
Dolphin estimates the offset as the median of the already merged history
minus the local series on finite shared dates. This includes the implicit
zero on the local reference date. For overlap position `j` (one-based)
among `k` dates, the weight of the aligned new solution is `j / (k + 1)`.
Use `merge_method: mean` to give equal weight to every valid contribution.
Where there is only one valid estimate it survives. Where there is no
finite tie, the new dates remain missing. A single tie fixes the offset
but gives no redundancy for detecting an unwrapping error.

This is temporal feathering on a common pixel grid. The graph Laplacian
in [Calef et al. (2024)](https://arxiv.org/abs/2405.06838) addresses
spatial point-cloud partitions. The temporal merge does not solve that
spatial problem or resolve integer cycle errors.

## What the ensemble estimates

Following [Olsen et al. (2023), section 3](https://doi.org/10.1016/j.rse.2023.113456),
each pixel gets independent circular complex Gaussian draws with the
observed local sample correlation. The simulation kernel should be smaller
than the analysis window. The default uses uniform weights. To use an
anisotropic Gaussian as in the paper, set `ensemble_options.gaussian_sigma`
to the row and column standard deviations in SLC pixels, for example
`[1.5, 0.75]`. The kernel is truncated at the configured half-window.
The complex neighborhood matrix `B` has one row per acquisition and one
column per spatial look, scaled by the square root of its kernel weight.
With `D` the inverse row norms, the correlation matrix is
`(D B) (D B)ᴴ`. Projecting white complex noise through `B` and normalizing
the resulting phases cancels the positive row scales. This works even
when the sample matrix is singular and avoids a dense eigendecomposition
at each pixel. Each draw keeps the measured center amplitudes and missing
samples. All segments of a member share exactly the same simulated data
on common dates.

The sample standard deviation uses the finite synthetic solutions only,
with denominator `n - 1`. It includes the sensitivity of phase linking,
unwrapping, inversion, merging and velocity fitting to decorrelation.
A finite result need not be in the reference connected component. Use
the count, coherence and component products to evaluate coverage.
The estimate is conditional on observed amplitudes, the input model
and the spatial reference. It can miss isolated persistent scatterers,
common biases, atmospheric and orbital errors, and geolocation or
coregistration errors. Compare against independent observations before
interpreting it as absolute accuracy. The [Olsen et al. (2022) validation
study](https://doi.org/10.20944/preprints202206.0097.v1) illustrates the
distinction.

## Outputs and resources

All paths below are relative to `work_directory`.

| Path | Content |
| --- | --- |
| `observed/segment_*/` | Each ordinary Dolphin run, labeled by zero-based start and exclusive stop indices |
| `observed/merged_timeseries/` | Real time series relative to the global first acquisition, plus optional velocity |
| `member_*/merged_timeseries/` | The same products for each synthetic member |
| `uncertainty/*_std.tif` | Per-date and optional velocity sample spread, with NaN for fewer than two samples |
| `uncertainty/*_count.tif` | Finite member count per pixel, zero where none are available |
| `parallel_config.json` | Expanded configuration used to check restarts |

Displacements are in metres when wavelength is known and radians otherwise.
Velocity and its spread use the corresponding units per year. Positive
displacement is toward the radar. The spatial reference has zero spread by
construction.

`n_workers` bounds the number of simultaneous displacement runs across
segments and members. Inner burst, block and unwrapping parallelism still
apply. Start with one burst worker per job and cap Whirlwind threads on
shared hosts. A single GPU will be shared by all GPU-enabled jobs.

Without `batch_size`, one pass generates every member and retains the
synthetic stacks and intermediate products. Allow approximately
`8 × dates × rows × columns × members` bytes for the synthetic SLCs alone.
Setting `batch_size` rereads the input neighborhoods once per batch and
releases each batch's synthetic SLCs and intermediate runs after merging.
The seed and member number select the stream. Pre-crop large SLCs for a
pilot since simulation covers the input grid even when output bounds are
set. Use a fresh work directory when changing settings or replacing input
data in place.
