# Estimate phase-linking uncertainty

Use a covariance factor to propagate speckle sampling errors into a phase
difference, a rate or another fixed linear contrast. For example, the
uncertainty of a change depends on the covariance between its endpoints.
A list of marginal standard deviations loses that information.

## Choose the quantity

| Question | Product | Interpretation |
| --- | --- | --- |
| What would an efficient estimator achieve under a closing Gaussian model with known coherence and independent looks? | `crlb.compute_crlb` | A model bound. Substituting measured coherence and a nominal look count is a diagnostic. |
| What phase covariance does a particular spectral estimator predict under that model? | `gaussian_phase_covariance` | First-order population calculation for weighted EVD or EMI. |
| How sensitive is my linked phase to sampling the spatial neighborhood? | `phase_link_sandwich` or `uncertainty_block_grid` | Local, fixed-branch sampling estimate retaining cross-date covariance. |
| How do errors from earlier compression affect a small image patch? | `sequential_phase_link_sandwich` | Joint derivative through repeated, unquantized compression on a complete chip. |
| What changes when unwrapping, segment joins and inversion are rerun? | [Ensemble and date removal](parallel-displacement.md) | Sensitivity to a specified simulator or to dropping acquisition groups. |

None of these alone gives the total error relative to ground motion. A
mixed window can produce a repeatable estimate of the wrong signal.
A residual atmosphere, orbital error, processing bias or a wrong unwrap
branch can dominate the result.

## Run the local calculation

```python
import numpy as np
from dolphin.phase_link import phase_link_sandwich

# A complex SLC window shaped (dates, rows, columns).
rng = np.random.default_rng(8)
dates = np.arange(20) * 12.0 / 365.25
z = rng.standard_normal((20, 15, 15, 2)).view(np.complex128)[..., 0]
slcs = (z + z[:1]) * np.exp(0.5j * dates[:, None, None])

est = phase_link_sandwich(slcs, use_evd=True, block_grid=(3, 3))
print(est.std)                    # radians
print(est.covariance.shape)       # (20, 20)
print(est.factor.shape)           # (20, 9)

# Match an unweighted rate fit with intercept on Dolphin's secondary dates.
t = dates[1:] - dates[1:].mean()
a = np.r_[0.0, t / (t @ t)]
print(est.contrast_std(a))        # radians per year
```

The final three axes of the input are dates, rows and columns. Leading
axes index independent calculations. Supply fixed `weights` per pixel
to reproduce a spatial mask or weighted estimation. `reference_idx`
selects the date subtracted from every phase. Change the reference of
a factor by subtracting the desired row from all rows. Standard deviations
cannot be re-referenced by subtraction.

For the stack API, pass `uncertainty_block_grid=(3, 3), flatten=False` to
`dolphin.phase_link.run_phase_linking` and inspect `result.uncertainty`.
This is a new last field on `PhaseLinkOutput`. If older code unpacked the
tuple into nine variables, switch to named attributes such as
`result.cpx_phase`. The new field is `None` when the calculation is off.
The factor is shaped `(rows_out, cols_out, dates, blocks)`. Inputs use
the same masks, strides, neighbors and lag selection as the phase solve.
The CPU calculation targets the converged spectrum. A different iterative
branch or a phase discrepancy above 0.001 radian causes the workflow to
withhold that window's factor.

## Write native rasters

Add these fields under the existing `phase_linking` section in a Dolphin
configuration. Choose a grid for the data. The example partitions a
15 × 15 window into nine 5 × 5 blocks.

```yaml
phase_linking:
  half_window: {y: 7, x: 7}
  shp_method: rect
  flatten: false
  uncertainty_block_grid: [3, 3]
  write_crlb: true
```

A null or absent `uncertainty_block_grid` disables the extra solve and
writes. The optional positive `crlb_num_looks` affects the model bound
only. Its historical default of `sqrt(half_window.y * half_window.x)`
is a heuristic. Document the justification for the look count separately.
The legacy CRLB rasters use zero as nodata and contain an amplitude
dispersion proxy at persistent scatterers.

The workflow reuses the magnitude model after shrinkage, clipping and
diagonal jitter. It leaves the Fisher matrix unregularized. A disconnected
model or a failed factorization has no finite bound. In the separate
`compute_crlb_jax` function, setting `fim_jitter` above zero adds information
to each phase difference and can conceal very weak coherence. Its default
is now zero.

Run `dolphin run config.yaml` in a fresh working directory. Inspect
`OutputPaths.phase_uncertainty_files` or each observed segment's
`segment_outputs[i].phase_uncertainty_files`. Under each native
`linked_phase/<span>/phase_uncertainty/` directory, the workflow writes
the following float32 files with NaN as nodata.

| Filename | Meaning |
| --- | --- |
| `phase_factor_<date>.tif` | One temporal row of the factor in radians, one band per spatial block in row-major order. Empty blocks retain their positions. |
| `phase_std_<date>.tif` | Euclidean norm of the corresponding row in radians. A supported temporal reference has a valid zero. |
| `block_count_<span>.tif` | Number of populated blocks. A zero means no evaluated support. A positive count alone does not establish validity. |
| `phase_rate_std_<span>.tif` | Unweighted intercept-and-slope contrast in radians per year, omitting the first acquisition. Written for uncompressed solves with at least three dates. |

Each date file records its acquisition, temporal reference, block grid,
ministack span and compressed-input count. The grid is **native** and can
include halos. Keep folders separate. The local axes are recentered at
each window. Bands with the same number in separate local windows need
not represent the same physical samples. Reprojecting, stitching or
combining them as if they were aligned would change the covariance.
In sequential runs the raster factors condition on the compressed
inputs. The first rate file covers only the first ministack.

The implementation uses bounded NumPy batches on CPU, even for GPU phase
linking. An output block with `P` pixels, `N` dates and `G` groups needs
about `4 P N G` bytes for the factor alone. Each added raster stack
requires about `4 P N (G + 1)` bytes before compression, plus count and
rate layers. For example, a 512 × 512 output block with 20 acquisitions
and nine spatial blocks adds 180 MiB of factors, 20 MiB of marginal
standard deviations and 2 MiB of count and rate data. Start on a small
crop. To estimate compute cost, time the additional solve on a batch of
representative windows at the actual number of dates and groups. Time
the writes separately when storage throughput is a concern.

## Calculation and limitations

Let $z_l$ be a complex acquisition vector and $w_l$ a fixed weight.
Form $S_g=\sum_{l\in g} w_l z_l z_l^H$, $S=\sum_g S_g$ and
$C_{ij}=S_{ij}/\sqrt{S_{ii}S_{jj}}$. The phase map $f$ includes the
magnitude weighting $|C|\circ C$ for EVD, or the inverse of the
regularized, thresholded magnitude matrix multiplied elementwise by
$C$ for EMI. Each column of the output factor is

$$
 F_{:g}=\sqrt{\frac{G}{G-1}}\,Df(S)[S_g],
 \qquad \widehat V=F F^\mathsf{T},
 \qquad \widehat\sigma_a=\|a^\mathsf{T}F\|_2 .
$$

Scale invariance gives $\sum_g Df(S)[S_g]=0$. The local correction
uses the number of populated blocks $G$. Its small-sample justification
is strongest for comparable, nearly independent blocks. Choose physical
blocks wider than the speckle dependence length while retaining enough
groups. Repeat at other block sizes and examine stability. Adjacent blocks
can remain correlated. Masks and heavy weights reduce effective support.
The covariance has rank at most $G-1$. Use direct propagation for fixed
contrasts and avoid inverting it as a weight matrix.

The derivative includes normalization, the changes in magnitude and EMI
inverse, the eigenvector and the reference. It holds the SHP selection,
clipping pattern and solver branch fixed. The phase is undefined at a zero
eigenvector component. The estimate is also unreliable near ties, a
change in the Cholesky fallback or a threshold boundary. Missing
support, unresolved eigenpairs and PS replacements yield NaN in the
workflow. A finite estimate can still be unstable in weak coherence.
Adaptive flattening would require another derivative and is rejected.
For a wrapped angle, a nominal interval with half-width at least π covers
every possible phase. Report the fraction of such intervals alongside
coverage. An error measured on the circle is bounded, while the linear
derivative can be arbitrarily large. Avoid silently clipping the spread.

For a check with a known model, use a positive, real, phase-aligned
population correlation matrix `R` and independent look count `L`.

```python
from dolphin.phase_link import gaussian_phase_covariance
from dolphin.phase_link.crlb import compute_crlb

i = np.arange(20)
R = 0.5 * np.exp(-np.abs(i[:, None] - i) / 3) + 0.2 + 0.3 * np.eye(20)
V = gaussian_phase_covariance(R, 100, gamma_jitter=0)
np.testing.assert_allclose(V[1:, 1:], compute_crlb(R, 100, aps_variance=0))
```

The equality is a first-order check for ideal unregularized EMI. The
population calculation uses the actual weighted EVD matrix when
`use_evd=True`. Estimating magnitudes from the same finite window can
make a plug-in bound optimistic. See [Zwieback and Meyer (2022)](https://doi.org/10.1109/TGRS.2022.3146816).

## If spatial correlation is known

Under separable complex Gaussian speckle, the covariance between phase
influences at two pixels is proportional to the squared magnitude of
their complex spatial correlation. Supply that correlation in row-major
pixel order. This example models 15 × 15 windows with separable filtering
by `[0.5, 1, 0.5] / sqrt(1.5)` on each axis.

```python
from dolphin.phase_link import spatial_sampling_model

indices = np.arange(15)
lag = np.abs(indices[:, None] - indices[None, :])
axis = (lag == 0) + (lag == 1) * (2/3) + (lag == 2) * (1/6)
spatial = spatial_sampling_model(
    np.kron(axis, axis), (15, 15), block_grid=(3, 3)
)
print(spatial.effective_looks)  # 63.81
print(spatial.block_std_scale)  # 1.087
```

Use `gaussian_phase_covariance(R, spatial.effective_looks)` for a population
calculation. For a separate model-assisted sampling estimate, use
`spatial.block_std_scale * est.factor` **only** if the analyzed window
has this same model, partition, masks and weights. The scale replaces
the independent-block correction already included in the factor. The
workflow does not assume an autocorrelation or apply this scale.

For fixed spatial weights, include zeros for missing looks. The optional
`texture_variance` models independent unit-mean intensity multipliers held
fixed over dates. `effective_df` moment-matches the centered block sum of
squares under Gaussian scores. A Student interval based on it is a
sensitivity check. Errors can remain correlated with the variance estimate.
For unknown or nonseparable dependence, check multiple block designs and
validate externally. In a correlated-speckle simulation the supplied model
changed the weighted EVD spread ratio from 0.56 to 1.05 at 225 groups.
Applying the same model to independent speckle gave 1.92.

## From phase to displacement

For one small, complete chip, `sequential_phase_link_sandwich` keeps the
same block labels across all windows and propagates the influence through
compression. Use the default `ALWAYS_FIRST` plan, rectangular windows,
no masks and chip dimensions divisible by the strides. The spatial
reference must be on the same calculated grid. For example,

```python
from dolphin.phase_link import sequential_phase_link_sandwich

joint = sequential_phase_link_sandwich(
    slcs, ministack_size=8, half_window=(4, 4), strides=(3, 3),
    block_grid=(3, 3), use_evd=True,
)
F = joint.factor[1, 1] - joint.factor[3, 3]
wavelength = 0.055
rate_std_m_per_year = wavelength / (4 * np.pi) * np.linalg.norm(a @ F)
```

Here the chip-wide grid aligns columns across both pixels. The difference
includes the cross-covariance of overlapping samples. Dependence beyond a
block and contributions from outside the chip remain limitations. This
reference implementation targets unquantized compression and converged
eigenpairs, with no correction for changing unwrap decisions.

## Overlapping time segments

For complete first-date-referenced histories on the same spatial support,
`dolphin.workflows.segment.merge_segment_factors` follows the observed
median choices and blend weights through a sequence of joins. Include
the initial zero in each input. Use factors in the same units as the
histories, with common physical perturbations. A local phase example with
the simulated window above uses temporal unwrapping as a proxy.

```python
from datetime import datetime, timedelta

from dolphin.workflows.config import SegmentOptions
from dolphin.workflows.segment import merge_segment_factors, plan_segments

calendar = [datetime(2025, 1, 1) + timedelta(days=12*i) for i in range(20)]
plan = plan_segments(calendar, SegmentOptions(segment_size=10, overlap_size=3))
segments = [
    phase_link_sandwich(slcs[s.start:s.stop], block_grid=(3, 3), use_evd=True)
    for s in plan
]
joined = merge_segment_factors(
    plan, [np.unwrap(s.phase) for s in segments], [s.factor for s in segments]
)
print(np.linalg.norm(a @ joined.factor), joined.median_margin)
```

The margin measures the closest change in which overlap dates determine
the median, in estimated standard deviations of the competing difference.
With one or two ties it is infinite because the offset is linear. A tie
across a selection boundary gives a zero margin and an undefined derivative.
A small positive margin calls for a rerun with perturbations. When true
offsets coincide the population median need not be differentiable at all.
Avoid interpreting the fixed-order derivative as a universal error bar.

This example perturbs the same spatial blocks in every segment. To
propagate a measured displacement, first apply the actual spatial
reference, phase conversion and fixed inversion to each factor. Do not
combine unrelated local bands or segments with different masks by index.

## Residual screens and references

For independent target and reference windows, sum their covariance
matrices. More generally subtract both cross-covariance terms. For a
differential screen covariance $K$ in metres squared before temporal
referencing, define $D=I-\mathbf{1}e_r^\mathsf{T}$. If independent of
the phase sampling errors, its additional rate variance is
$a^\mathsf{T} D K D^\mathsf{T} a$. A constant offset cancels in a slope
with an intercept. A time-varying screen usually survives. Treat empirical
date removal or residual fits separately if they already include speckle.

## What the calibration checks

In one 20-date simulation the population off-diagonal correlation was
$0.5\exp(-|i-j|/3)+0.2$, sampled every 12 days. Spatial filtering by
$[0.5,1,0.5]/\sqrt{1.5}$ along both axes gave an effective area of 3.53
pixels per look in a 15 × 15 window. Across 1,728 simulated histories,
nine-block predicted rate spread divided by paired RMSE was 0.97 for
weighted EVD and 0.99 for EMI. Nominal normal 95% intervals covered
89% and 90%. A near-unit ratio alone does not validate an interval.
A much weaker correlation model left only 1,123 of 1,728 EVD windows
within the solver agreement tolerance. Report support alongside any
uncertainty summary.
