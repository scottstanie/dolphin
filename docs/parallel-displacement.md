# Process overlapping time segments and estimate displacement uncertainty

Add any of three optional sections to a displacement YAML and run it with
`dolphin run` as usual, on one co-registered SLC grid.

| Section | Effect |
| --- | --- |
| `segment_options` | Run phase linking, unwrapping and inversion independently for overlapping time segments, then merge the series before fitting velocity |
| `ensemble_options` | Repeat the entire procedure on simulated SLCs and report the spread of the solutions |
| `jackknife_options` | Repeat the entire procedure with groups of acquisitions removed and report the spread of velocity |

Each section is independent of the others. Without `segment_options` the
replicates use the ordinary sequential ministack estimator. Estimates from
overlapping segments share input data and can be correlated.

For local phase covariance and a fixed rate contrast, see
[Phase-linking uncertainty](phase-link-uncertainty.md). Set
`phase_linking.uncertainty_block_grid` to request these additional
products in the observed segments only.

## Quick start

For example, save this as `parallel.yaml` and put one input path per line
in `slcs.txt`.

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
jackknife_options:
  n_groups: 5
  contiguous: true
```

```sh
dolphin run parallel.yaml
```

`dolphin run` selects the workflow from the sections present in the file.
Loading such a file with `DisplacementWorkflow.from_yaml` raises an error
instead of ignoring them.

This example uses the optional Whirlwind installation. The standard
`unwrap_options` apply. For a Sarlet stack, point the list at the
coregistered complex images. For NISAR HDF5, set
`input_options.subdataset` to the polarization, for example
`/science/LSAR/GSLC/grids/frequencyA/HH`. Supply one input per distinct
acquisition time. For multiple acquisitions in a day, include the time in
`cslc_date_fmt`. All inputs must already share one pixel grid.

- For a real segmented solution alone, omit `ensemble_options` and
  `jackknife_options`.
- To test shorter stacks, replace the entire `segment_options` block with
  `segment_options: {segment_size: 10, overlap_size: 4}` to count scenes.
- To run the replicates on the ordinary sequential workflow, omit
  `segment_options` and choose `phase_linking.ministack_size`.
- To process a whole stack in one pass, set `segment_size` at least as
  large as the number of dates and `overlap_size` to 1.

The Python entry point returns paths for downstream analysis.

```python
from dolphin.workflows.config import load_workflow
from dolphin.workflows.parallel_displacement import run_workflow

if __name__ == "__main__":
    result = run_workflow(load_workflow("parallel.yaml"))
    print(result.reference_point, result.merged_timeseries_paths[-1])
    print(result.std_paths, result.jackknife_velocity_std_path)
```

## How the dates join

`segment_options: {}` spans up to 456 days per segment and targets 91 days
of overlap. Day windows include both endpoints. At least one date must be
shared and each new segment must extend the series. A sampling gap larger
than the window raises an error. Dolphin uses the full set of dates in each segment as one phase-linking
ministack, overriding `ministack_size`. Compressed outputs
can be inspected but are never passed between segments. Use a connected
network within every segment. Explicit network indices are local.

All segments and replicates share one spatial reference. Supply
`timeseries_options.reference_point` as `[row, column]` on the output grid,
or omit it. Then every observed segment runs concurrently through
unwrapping, and Dolphin selects the point from the minimum temporal
coherence over the segments and the connected components of all their
interferograms. The inversion follows as a second pass that reuses the
unwrapped products. A point selected in one segment alone can lie outside
the reference component of another, which no temporal offset can repair.
The choice is written to `observed/reference/`.

For phase-linked interferograms on connected, redundant networks, set
`timeseries_options.reference_by_closure: true` to check automatic selection.
Even a coherent point can have an integer unwrapping error on one edge.
Using that point as the origin transfers the error to every other pixel.
The check computes a basis of loop sums for each network, retaining only
complete samples within 0.1 rad of integer cycles on every loop. The
nearest coherent candidate with the most frequent joint cycle pattern
across segments becomes the reference. This comparison allows arbitrary
constant offsets of whole cycles on individual interferograms.

The test samples at most 32,768 high-quality common candidates, evenly
spaced in raster order, plus the original choice. It rejects ties and
networks with no redundant observations. Use a fresh output directory if
changing reference policies. This option also works in unsegmented runs.
It leaves an explicit reference unchanged. Agreement on loops does not
prove stability or resolve integer errors that already close.

Missing unwrapped data at the reference raises an error in the observed
solution and in a jackknife replicate. A synthetic member that loses the
reference is left out with a warning. Its number is
in `failed_members` and the reason in `member_*/failed.txt`. Fewer than two
remaining members raise an error. A finite reference without a positive
component label produces a warning.

Each segment starts at zero on its first acquisition. For each pixel,
Dolphin estimates the offset as the median of the already merged history
minus the local series on finite shared dates. This includes the implicit
zero on the local reference date. For overlap position `j` (one-based)
among `k` dates, the weight of the aligned new solution is `j / (k + 1)`.
Use `merge_method: mean` to give equal weight to every valid contribution.
Where there is only one valid estimate it survives. Where there is no
finite tie, the new dates remain missing. A single tie fixes the offset
but gives no redundancy for detecting an unwrapping error.

Each join writes two rasters to `observed/merged_timeseries/joins/`. The
tie count is the number of shared dates with a finite value in both
solutions. The residual is the largest absolute difference between one tie
and the median offset. Two solutions that differ by a constant have zero
residual. A residual near half the wavelength warrants inspecting the
interferograms for an integer cycle difference. A constant cycle offset
can disappear into the alignment. Neither the count nor the maximum
residual measures the variance of the joined series.

For a local derivative through the median and blend, see
[overlapping time segments](phase-link-uncertainty.md#overlapping-time-segments).
It requires aligned perturbations across the segments. If the order of
the overlap differences changes under perturbation, compare with full
reruns that recompute the median.

This is temporal feathering on a common pixel grid. The graph Laplacian
in [Calef et al. (2024)](https://arxiv.org/abs/2405.06838) addresses
spatial point-cloud partitions. The temporal merge does not solve that
spatial problem or resolve integer cycle errors.

## What the ensemble estimates

Each member runs the displacement workflow on a synthetic SLC stack.
For a neighborhood matrix `B`, rows are acquisitions and columns are
spatial samples weighted by the square root of their kernel weights.
For zero-mean noise with covariance `c I`, the raw draw `B z` has
conditional covariance `c B Bᴴ`, including for singular sample matrices.
Both amplitude transformations below can change that covariance.
The simulation kernel should be smaller than the analysis window. The default uses uniform
weights. For an anisotropic Gaussian set `ensemble_options.gaussian_sigma`
to the row and column standard deviations in SLC pixels, for example
`[1.5, 0.75]`, truncated at the configured half-window. All segments of a
member share exactly the same simulated data on common dates.

Two options control the draw. The defaults differ from
[Olsen et al. (2023), section 3](https://doi.org/10.1016/j.rse.2023.113456),
which `noise: independent` and `amplitude: observed` reproduce.

| Option | Default | Olsen et al. (2023) |
| --- | --- | --- |
| `noise` | `shared`: one unit-modulus noise vector per member, used at every pixel. Each member is the input convolved with a random complex kernel | `independent`: a new Gaussian vector at every pixel |
| `amplitude` | `matched`: keep the complex draw and rescale each pixel by one constant to its observed mean power | `observed`: keep only the phase of the draw and pair it with the observed amplitude on every date |

Independent draws can erase speckle correlation between pixels. Sharing
a kernel preserves some lag structure but couples even distant pixels.
The matched scale depends on the random draw and all the dates. These
choices can change the spread in either direction, especially for short
series, heterogeneous windows and weak coherence.

For example, in 1,728 simulated windows with 20 dates and 30 members,
weighted EVD gave the following rate diagnostics. The ratio divides
the root mean predicted variance by the observed root mean square error
(RMSE). Coverage uses ±1.96 times each window's predicted standard deviation.

| 15 × 15 window | Shared + matched ratio | Coverage | Independent + observed ratio |
| --- | ---: | ---: | ---: |
| Independent speckle | 1.13 | 96% | 1.23 |
| Spatially correlated speckle | 1.02 | 93% | 0.63 |
| Correlated speckle and texture | 0.99 | 92% | 0.75 |
| High coherence | 1.06 | 95% | 0.74 |
| Low coherence | 1.86 | 98% | 1.16 |

These are phase-linking simulations with temporal unwrapping, a 5 × 5
simulation kernel, 12-day sampling and an intercept and slope fit to
the secondary dates. They exclude spatial unwrapping, referencing, segment
joins and atmosphere. The low-coherence rate spread is especially sensitive
to changes in integer cycles. The [local covariance guide](phase-link-uncertainty.md)
gives the model and its limitations.

The sample standard deviation uses the finite synthetic solutions only,
with denominator `n - 1`. It includes the sensitivity of phase linking,
unwrapping, inversion, merging and velocity fitting to decorrelation, and
the noise of the reference pixel, which is common to the whole map.
Surviving members may be a selected subset, and a finite result may lie
outside the reference connected component. Use
the count, coherence and component products to evaluate coverage.

The spread is a precision, conditional on the input model and the spatial
reference. It contains no atmospheric or orbital error, no geolocation or
coregistration error, and no bias that the members share with the observed
solution, such as the phase of a window that mixes different scatterers.
Where the phase noise approaches a cycle the members wrap differently and
the spread of the velocity is unreliable. Compare against independent
observations before interpreting it as accuracy. The [Olsen et al. (2022)
validation study](https://doi.org/10.20944/preprints202206.0097.v1)
illustrates the distinction.

## What the jackknife estimates

`jackknife_options` divides the acquisitions after the first into
`n_groups` groups and solves the stack once without each group. The first
acquisition stays in every replicate as the temporal reference. With
`x_g` the velocity without group `g`, the reported standard deviation is
`sqrt((G - 1) / G * sum((x_g - mean(x))²))`.

Date removal exposes sensitivity to the observed atmosphere, irregular
sampling, transients, and any changes in the rebuilt network and phase
linking. Only velocity has a common target across all date sets.

- `contiguous: false` removes every `n_groups`-th secondary acquisition.
  With two groups this tests interleaved dates. Positively correlated
  errors can survive in both subsets and cancel in their difference.
- `contiguous: true` removes runs of successive secondary acquisitions.
  A run can remove a transient or create a large gap. Unequal leverage,
  unequal groups and serial correlation all affect the usual scaling.

In the spatially correlated simulation above, the two-group interleaved
estimate was 0.51 times rate RMSE for weighted EVD. Five consecutive
groups gave 1.05. At low coherence the same ratios were 0.98 and 1.65.
Treat both as sensitivity diagnostics. The workflow needs at least two
secondary dates left per replicate. It reports NaN if any group lacks a
finite rate at a pixel and saves the number of finite rates alongside it.

## Outputs and resources

All paths below are relative to `work_directory`.

| Path | Content |
| --- | --- |
| `observed/segment_*/` | Each ordinary Dolphin run, labeled by zero-based start and exclusive stop indices |
| `observed/reference/` | The common reference point and the minimum temporal coherence it was selected from, when no point was supplied |
| `observed/merged_timeseries/` | Real time series relative to the global first acquisition, plus optional velocity |
| `observed/merged_timeseries/joins/` | Tie count and largest tie residual for each join between segments |
| `member_*/merged_timeseries/` | The same products for each synthetic member |
| `jackknife_*/merged_timeseries/` | The same products with one group of acquisitions removed |
| `uncertainty/*_std.tif` | Per-date and optional velocity sample spread of the members, with NaN for fewer than two samples |
| `uncertainty/*_count.tif` | Finite member count per pixel, zero where none are available |
| `uncertainty/velocity_jackknife_std.tif` | Jackknife standard deviation of velocity, with its count in `velocity_jackknife_count.tif` |
| `parallel_config.json` | Expanded configuration used to check restarts |

Displacements are in metres when wavelength is known and radians otherwise.
Velocity and its spread use the corresponding units per year. Positive
displacement is toward the radar. The spatial reference has zero spread by
construction.

`n_workers` bounds the number of simultaneous jobs: displacement runs across
segments, members and jackknife replicates, and the simulation of each
member. Inner burst, block and unwrapping parallelism still
apply. Start with one burst worker per job and cap Whirlwind threads on
shared hosts. A single GPU will be shared by all GPU-enabled jobs.

Without `batch_size` the workflow retains the synthetic stacks and
intermediates. Allow approximately `8 × dates × rows × columns × members`
bytes for the complex64 stacks alone. Each simulation job reads input
neighborhoods for one member. Setting `batch_size` bounds the number
materialized at once and releases intermediates after each batch. The
seed and member number select the stream. Pre-crop large SLCs for a pilot
since simulation covers the input grid even when output bounds are set.

A repeat with the same configuration reuses finished segments and
replicates and rewrites the observed merge and summaries. Completed
replicate merges carry a `.complete` marker. Use a fresh work directory
for a changed configuration, legacy ensembles with no saved sampler,
changes to input files in place, or suspected interruptions of an
upstream solver.
