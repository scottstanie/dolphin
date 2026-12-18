# Estimate phase-linking uncertainty

## Purpose

Dolphin estimates the sampling covariance of the linked phase between the
dates of one multilook window.

A standard deviation for each date is not sufficient to calculate the
uncertainty of a phase difference, a rate, or a different linear combination
of dates. These quantities depend on the covariance between the dates. The
estimate is a factor `F` with one row for each date. The covariance of the
phase is `F @ F.T`.

There are three interfaces:

| Interface | Input | Output |
| --- | --- | --- |
| `dolphin.phase_link.phase_link_sandwich` | The SLC samples of one window | Factor of the window |
| `dolphin.phase_link.estimate_phase_uncertainty` | An SLC stack and the output of `run_phase_linking` | Factor at each output pixel |
| `phase_linking.uncertainty_block_grid` in the workflow configuration | The workflow inputs | Rasters for each ministack |

## Estimate for one window

### Procedure

1. Read the complex SLC samples of one window into an array with the shape
   `(dates, rows, columns)`. Leading dimensions are permitted: each leading
   index is a separate window.
2. Call `phase_link_sandwich` with the same estimator options as the phase
   linking step.
3. Use `contrast_std` to get the standard deviation of a linear combination
   of the dates.

```python
import numpy as np
from dolphin.phase_link import phase_link_sandwich

# Simulate 20 dates with a 12-day interval in a 15 x 15 window
rng = np.random.default_rng(8)
years = np.arange(20) * 12.0 / 365.25
z = rng.standard_normal((20, 15, 15, 2)).view(np.complex128)[..., 0]
slcs = (z + z[:1]) * np.exp(0.5j * years[:, None, None])

est = phase_link_sandwich(slcs, use_evd=True, block_grid=(3, 3))
print(est.phase.shape)       # (20,), radians, relative to `reference_idx`
print(est.factor.shape)      # (20, 9), radians
print(est.std.shape)         # (20,), radians
print(est.covariance.shape)  # (20, 20), radians squared

# Coefficients of a least-squares rate with an intercept, fit to the dates
# after the reference
t = years[1:] - years[1:].mean()
coefficients = np.r_[0.0, t / (t @ t)]
print(est.contrast_std(coefficients))  # radians / year
```

To change the reference date of a factor, subtract the row of the new
reference date from all rows. This operation is not correct for the standard
deviations.

### Inputs

| Argument | Description |
| --- | --- |
| `slc_window` | Complex samples, shape `(..., dates, rows, columns)`. A pixel with a non-finite value at one date is not used at any date. |
| `block_grid` | Number of blocks along the rows and the columns. The default is `(3, 3)`. |
| `weights` | Real, nonnegative pixel weights or a boolean mask, shape `(..., rows, columns)`. Use the SHP mask or the weights of the phase linking step. |
| `use_evd`, `beta`, `zero_correlation_threshold`, `reference_idx`, `baseline_lag` | The options of `run_phase_linking`. |

### Outputs

The function returns a `PhaseUncertainty` tuple.

| Field | Shape | Description |
| --- | --- | --- |
| `phase` | `(..., dates)` | Linked phase in radians, relative to the reference date. |
| `factor` | `(..., dates, blocks)` | Covariance factor `F` in radians. The blocks are in row-major order. The row of the reference date is zero. |
| `block_count` | `(...)` | Number of blocks that contain data. |
| `estimator` | `(...)` | Estimator of the window: 0 is EVD, 1 is EMI. |

`covariance` and `std` are properties that are calculated from `factor`.

The factor is NaN for these windows:

- Fewer than two blocks contain data.
- One or more dates have no data.
- The eigenvalue of the solution is equal to a second eigenvalue.
- One component of the eigenvector is zero.
- For EMI, a coherence magnitude is equal to `zero_correlation_threshold`.
- For EMI, a coherence magnitude is zero, and `baseline_lag` or
  `zero_correlation_threshold` does not remove this pair of dates.

## Estimate for a stack of SLCs

`estimate_phase_uncertainty` applies `phase_link_sandwich` to the window of
each output pixel of `run_phase_linking`.

1. Call `run_phase_linking` with `flatten=False`.
2. Call `estimate_phase_uncertainty` with the same SLC stack, masks, neighbor
   arrays and estimator options. Give the `cpx_phase` and `estimator` outputs
   of step 1.

```python
import numpy as np
from dolphin._types import HalfWindow, Strides
from dolphin.phase_link import estimate_phase_uncertainty, run_phase_linking

rng = np.random.default_rng(8)
z = rng.standard_normal((10, 45, 60, 2)).view(np.complex128)[..., 0]
slc_stack = (z + z[:1]).astype(np.complex64)

options = {"half_window": HalfWindow(7, 7), "strides": Strides(3, 3), "use_evd": True}
linked = run_phase_linking(slc_stack, flatten=False, **options)
est = estimate_phase_uncertainty(
    slc_stack, linked.cpx_phase, linked.estimator, block_grid=(3, 3), **options
)
print(est.factor.shape)  # (15, 20, 10, 9): rows, columns, dates, blocks
```

The output is a `PhaseUncertainty` tuple. The dimension of the dates is the
last dimension of `phase` and the second to last dimension of `factor`.

The factor is NaN at an output pixel in these conditions:

- The linked phase is not finite.
- The output pixel contains a PS. Its phase is the phase of the PS, not the
  linked phase.
- `phase_link_sandwich` gives NaN for the window.
- The estimator of `phase_link_sandwich` is different from the `estimator`
  input, or its phase is different from the linked phase by more than
  0.001 radians. This occurs when the iteration of the phase linking step
  does not converge.

`block_count` is zero for the first two conditions.

The function does not support `flatten=True`: the factor does not include the
derivative of the flattening step.

## Write rasters in the workflow

### Procedure

1. Set `uncertainty_block_grid` in the `phase_linking` section of the
   configuration file. The value is the number of blocks along the rows and
   the columns of the multilook window. This example divides a 15 x 15 window
   into nine blocks of 5 x 5 pixels:

    ```yaml
    phase_linking:
      half_window: {y: 7, x: 7}
      flatten: false
      uncertainty_block_grid: [3, 3]
    ```

2. Use a work directory that contains no results of a different run.
3. Run `dolphin run dolphin_config.yaml`.

The default value (`null`) writes no rasters. The combination of
`uncertainty_block_grid` and `flatten: true` is a configuration error.

### Outputs

The workflow writes the rasters of each ministack to the folder
`<work_directory>/<burst>/linked_phase/<start>_<end>/phase_uncertainty/`.
`<burst>` is the burst ID, the azimuth block, or `phase_linking` for a single
stack. `<start>_<end>` is the date range of the ministack.
`dolphin.workflows.displacement.run` returns the list of all rasters in
`OutputPaths.phase_uncertainty_files`.

In a run with [time segments](parallel-displacement.md), each segment writes
these rasters in the work directory of the segment.
`ParallelOutputPaths.segment_outputs` has the `OutputPaths` of each segment.

| File | Type | Content |
| --- | --- | --- |
| `phase_factor_<date>.tif` | float32, one band for each block, nodata NaN | The row of the factor for this date, in radians. The bands are the blocks in row-major order. The band of a block with no data is zero. |
| `phase_std_<date>.tif` | float32, nodata NaN | Standard deviation of the phase at this date, in radians. This is the norm of the factor row. |
| `block_count_<start>_<end>.tif` | uint16, nodata 0 | Number of blocks that contain data. |
| `phase_rate_std_<start>_<end>.tif` | float32, nodata NaN | Standard deviation of the phase rate, in radians / year. The rate is the slope of an unweighted line fit, with an intercept, to the dates after the first date. The workflow writes this file only for a ministack with no compressed SLC and with three or more dates. |

Each raster has these metadata tags:

| Tag | Value |
| --- | --- |
| `method` | `phase_link_sandwich` |
| `scope` | `linked phase before spatial reference and unwrapping` |
| `ministack` | `<start>_<end>` |
| `temporal_reference` | Reference date of the linked phase, in ISO 8601 format. |
| `acquisition` | Date of the raster, in ISO 8601 format. Only the factor and standard deviation rasters have this tag. |
| `compressed_inputs` | Number of compressed SLCs in the ministack. |
| `real_acquisitions` | Number of dates in the ministack, without the compressed SLCs. |
| `block_grid` | Number of block rows and block columns, for example `3 3`. |
| `block_order` | `row major` |

### Rules for the rasters

- The rasters are on the phase-linking grid: the grid of the linked phase
  rasters of one burst. The workflow does not stitch them. With
  `azimuth_blocks` larger than 1, the rasters of adjacent blocks overlap.
- A band of the factor is one block of the window of that pixel. The same
  band of two pixels is not the same set of SLC samples. Do not resample,
  stitch or average the factor rasters. Calculate the standard deviation of
  the linear combination for each pixel first. Then resample the result.
- To calculate the covariance between two dates, use factor rasters from one
  `phase_uncertainty` folder only.
- For a ministack with compressed SLCs, the factor is the uncertainty for
  constant compressed SLCs. `temporal_reference` is the reference date of the
  compressed SLC.
- The rate raster of the first ministack uses only the dates of the first
  ministack.
- A pixel with a valid linked phase can have a NaN factor. See the conditions
  for `estimate_phase_uncertainty`.
- If the work directory contains linked phase rasters, the workflow does not
  do phase linking again. If these rasters have no factor rasters with the
  same `uncertainty_block_grid`, the workflow stops with an error.

### Memory and disk space

The estimate uses NumPy on the CPU, in batches of windows. For `P` output
pixels, `N` dates and `G` blocks:

- The factor of one processing block uses `4 P N G` bytes of memory.
- The rasters of one ministack use `4 P N (G + 1)` bytes before compression,
  plus the count and rate rasters.

## Algorithm

Let $z_l$ be the vector of complex samples of pixel $l$ at all dates, and
$w_l$ its weight. The scatter matrix of block $g$ and of the window are

$$
S_g = \sum_{l \in g} w_l z_l z_l^H, \qquad S = \sum_g S_g .
$$

The sample coherence matrix is $C_{ij} = S_{ij} / \sqrt{S_{ii} S_{jj}}$.
Phase linking calculates the phase $\theta = f(S)$ from an eigenvector of a
weighted coherence matrix:

- EVD: the eigenvector of $|C| \circ C$ with the largest eigenvalue.
- EMI: the eigenvector of $\Gamma^{-1} \circ C$ with the eigenvalue nearest
  to 1. $\Gamma$ is $|C|$ after the `beta` regularization, the
  `zero_correlation_threshold` clipping and the diagonal jitter.

The function calculates the derivative $Df(S)$ analytically. The derivative
includes the normalization of $S$ to $C$, the change of the weights
$|C|$ or $\Gamma^{-1}$, the change of the eigenvector and the subtraction of
the reference date. Column $g$ of the factor is

$$
F_{:g} = \sqrt{\frac{G}{G-1}} \, Df(S)[S_g],
\qquad \widehat{V} = F F^T,
\qquad \widehat{\sigma}_a = \lVert a^T F \rVert_2 ,
$$

where $G$ is the number of blocks that contain data, $\widehat{V}$ is the
covariance estimate, and $\widehat{\sigma}_a$ is the standard deviation of
the linear combination $a^T \theta$. The phase does not change when $S$ is
multiplied by a constant. Thus $\sum_g Df(S)[S_g] = 0$, and the columns of
$F$ sum to zero.

For circular Gaussian speckle with independent looks and known coherence
magnitudes, the first-order covariance of the EMI estimate is equal to the
Cramer-Rao lower bound of `dolphin.phase_link.crlb.compute_crlb` with
`aps_variance=0`. The estimate from `phase_link_sandwich` uses the scatter
between the blocks. It does not use a number of looks or a speckle model.

## Limits

- The estimate is the sampling uncertainty of the phase of one window. It
  contains no error from unwrapping, the spatial reference, the atmosphere,
  the orbit, or a window that contains more than one type of scatterer.
- The estimate contains no error from the compressed SLCs of earlier
  ministacks, and no covariance between two pixels or two ministacks.
- The blocks must be independent. Make each block larger than the
  correlation length of the speckle, and keep a sufficient number of blocks.
  Compare the results of two or more block sizes.
- The rank of the covariance is not more than $G - 1$. Do not invert the
  covariance, for example to use it as a weight matrix. Use `contrast_std`.
- The derivative keeps constant the pixel weights, the estimator (EVD or
  EMI) and the set of clipped correlations. It is not accurate when a small
  change of the data changes one of them.
- The derivative uses the eigenvector from `numpy.linalg.eigh`. The phase
  linking step uses an iteration with a maximum of 50 steps. Before you use
  the factor of `phase_link_sandwich` for a phase from the phase linking
  step, compare that phase with the `phase` output.
  `estimate_phase_uncertainty` and the workflow make this comparison.
- The estimate is a linear approximation. The error of a phase is not larger
  than π radians, but the estimate has no upper limit. An interval of ±π or
  wider contains all phase values. Do not clip the standard deviation. When
  you calculate the coverage of confidence intervals, count these pixels
  separately.
- A finite estimate for low coherence is not reliable.
- The Cramer-Rao lower bound from measured coherence magnitudes can be
  smaller than the true error, because the magnitudes come from the same
  window. See [Zwieback and Meyer (2022)](https://doi.org/10.1109/TGRS.2022.3146816).
