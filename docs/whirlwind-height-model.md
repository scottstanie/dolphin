# Whirlwind height model

## 1. Purpose

The height model is an optional step of whirlwind unwrapping. It is off by
default.

An error in the digital elevation model (DEM) adds a phase to each
interferogram. This phase is proportional to the height error and to the
perpendicular baseline. At a steep height step, the phase difference between
adjacent pixels can be more than half a cycle. A spatial unwrapper then
selects an incorrect $2\pi$ ambiguity.

The height model does three things:

1. It estimates a height for each pixel from the wrapped phase of all
   interferograms.
2. It removes the phase of this height from each interferogram before
   whirlwind unwraps the interferogram.
3. It adds the phase of this height to the unwrapped phase.

The saved unwrapped phase includes the height phase. It is congruent with the
input wrapped phase. The height model changes only the $2\pi$ ambiguities.

| Term | Meaning |
|---|---|
| Height | Height error of a pixel relative to the local reference, in meters. |
| Coefficient | Phase of one interferogram in radians per meter of height. |
| Lag | Time of the secondary date minus the time of the reference date, in seconds. |
| Lag group | Interferograms whose lags are at most 1800 s more than the smallest lag in the group. |
| Spread | Largest range of coefficients in one lag group, in radians per meter. |
| Local reference | Weighted moving average of the phasors around a pixel. |
| Fringe | Height that gives a phase of $2\pi$ in the interferogram with the largest coefficient, in meters. |

## 2. Inputs

| Input | Description |
|---|---|
| Interferograms | Complex wrapped interferograms on one grid. Each file name contains the reference date and then the secondary date. The reference date is before the secondary date. |
| Temporal coherence | Raster from phase linking, on the grid of the interferograms. The displacement workflow supplies it. A call to `dolphin.unwrap.run` must give `temporal_coherence_filename`. |
| Mask | Optional. A pixel with the value 0 gets no height estimate. |
| Options | `WhirlwindHeightOptions`, in the field `unwrap_options.whirlwind_options.height_model`. The default `None` disables the height model. |

The options are:

| Field | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `phase_per_meter` | mapping of date to number | required | rad/m | Phase of each acquisition date for one meter of height. The keys are the dates in the date format of the interferogram file names. |
| `max_height` | number | required | m | Half-width of the height search. The search goes from `-max_height` to `+max_height`. A larger value includes more aliases in the search. |
| `reference_radius` | integer | 80 | pixels | Radius of the moving average that makes the local reference. The average runs two times, thus it uses pixels at a distance of two radii or less. |
| `min_coherence` | number | 0.63 | none | Minimum coherence of the height search. The range is 0 to 1. |
| `min_temporal_coherence` | number | 0.55 | none | A pixel gets a height estimate only if its temporal coherence is more than this value. |
| `neighbor_height_tolerance` | number | 3.5 | m | Largest height difference between two adjacent pixels that agree. Increase it when the spread is small, because the height noise is then larger. |

`phase_per_meter` has one value for each acquisition date. It does not have
one value for each interferogram. The coefficient of the interferogram
`ref * conj(sec)` is the value of the reference date minus the value of the
secondary date.

For repeat-pass data, a height $h$ changes the phase of an interferogram with
the perpendicular baseline $B_\perp$ by approximately
[@Berardino2002NewAlgorithmSurface]

$$
\phi = \frac{4\pi}{\lambda} \frac{B_\perp}{r \sin\theta} h
$$

where $\lambda$ is the wavelength, $r$ is the slant range and $\theta$ is the
incidence angle. Thus the value of a date is
$4\pi B_\perp / (\lambda r \sin\theta)$, with $B_\perp$ measured from one common
date. Only the differences between the values have an effect. If all values
change sign, the height changes sign and the unwrapped phase does not change.

Example:

```yaml
input_options:
  cslc_date_fmt: "%Y%m%d"
unwrap_options:
  unwrap_method: whirlwind
  whirlwind_options:
    height_model:
      max_height: 60
      phase_per_meter:
        "20220101": 0.0
        "20220113": 0.21
        "20220125": -0.08
        # One value for each acquisition date.
```

Write each date in quotes. Without quotes, YAML reads the date as a number and
Dolphin rejects the key.

## 3. Method

The steps 1 to 6 run one time for the network. The step 7 runs for each
interferogram.

1. **Coefficients and lag groups.** Calculate the coefficient $c_k$ and the lag
   of each interferogram $k$. Sort the interferograms into lag groups. Keep
   the lag groups with four or more interferograms. The steps 2 to 4 use only
   these interferograms.

2. **Pixel selection.** Select the pixels that are valid in the mask and have a
   temporal coherence more than `min_temporal_coherence`.

3. **Local reference.** Set the magnitude of each interferogram pixel to 1.
   Calculate the moving average of these phasors in a square window with a
   side of `2 * reference_radius + 1` pixels, two times. The weight of a pixel
   in the average increases linearly from 0 at `min_temporal_coherence` to 1
   at a temporal coherence 0.35 higher. Subtract the phase of the average from
   the phase of each pixel. This removes phase that changes slowly in space,
   which includes ramps and the mean height phase of the window.

4. **Height search.** For each selected pixel, calculate the score of each trial
   height $h$ between `-max_height` and `+max_height`:

    $$
    S(h) = \frac{1}{N} \sum_g \frac{1}{n_g}
    \left| \sum_{k \in g} z_k \, e^{-i c_k h} \right|^2
    $$

    Here $z_k$ is the phasor of interferogram $k$ after the step 3. The lag
    group $g$ has $n_g$ interferograms, and $N$ is the sum of all $n_g$. The
    score is 1 when the trial height removes all phase differences in each
    lag group. A constant velocity rotates all phasors of a lag group by the
    same angle, which does not change the score. The step between trial
    heights is 0.75 rad divided by the spread, or smaller. The height is the
    trial height with the largest score, refined with a parabola through the
    peak and its two neighbors. The coherence of the pixel is the square root
    of the largest score.

5. **Checks.** The height of a pixel is supported only if all these conditions
   are true:

    - The peak is not at an end of the search interval.
    - The coherence is `min_coherence` or more.
    - The coherence is at least 0.06 more than the coherence of the best
      alias. An alias is a trial height at a distance of $1.75\pi$ divided by
      the spread, or more, from the peak.
    - Each interferogram of step 1 has a finite, nonzero value at the pixel.
    - At least three of the eight adjacent pixels have a height that differs
      by less than `neighbor_height_tolerance`.
    - A height larger than one fringe has sufficient votes. A pixel with a
      supported height larger than one fringe votes +1 or -1, the sign of
      its height. All other pixels vote 0. The mean vote in a window of 31
      by 31 pixels must be more than 0.25 in the direction of the height.

6. **Fill.** Give each pixel without a supported height the Gaussian-weighted
   mean of the supported heights around it. The fill runs four times, with
   standard deviations of 1, 2.5, 6 and 12 pixels. The fill changes a pixel
   only if the Gaussian-weighted fraction of supported pixels around it is
   more than 0.13. The height of all other pixels is 0.

7. **Unwrapping.** For each interferogram $k$:

    1. Multiply the interferogram by $e^{-i c_k h}$.
    2. Estimate the correlation of the result with a Gaussian window of
       11 pixels. Whirlwind gets this correlation and not the input
       correlation.
    3. Unwrap the result with whirlwind.
    4. Add $c_k h$ to the unwrapped phase.
    5. At each valid pixel, change the phase to the nearest value that is
       congruent with the input wrapped phase. A valid pixel has a finite,
       nonzero input value, is valid in the mask and has a finite unwrapped
       phase.

The height estimate always uses all interferograms of the run, also when some
unwrapped files exist in the output directory.

## 4. Outputs

| Output | Description |
|---|---|
| Unwrapped phase and connected components | The same files as without the height model. The phase includes the height phase. |
| `whirlwind_height_prior.tif` | Height in meters, in the output directory. It is 0 where no height is supported or filled. |
| `whirlwind_height_prior.json` | Record of the options, the interferogram paths, the date format, the mask path and the temporal coherence path. |

When the output directory contains unwrapped files, Dolphin compares the
record with the settings of the run. If they are different, Dolphin raises
`ValueError`. Use an empty output directory, or set `overwrite`.

## 5. Limits

### 5.1 Conditions in which the height is not identifiable

For the conditions in this table, Dolphin raises `ValueError` before it
unwraps an interferogram. It does not continue without the height model.

| Condition | Cause |
|---|---|
| Fewer than eight acquisition dates. | Dolphin requires eight dates or more. This minimum is empirical. |
| No lag group has four interferograms, or the kept lag groups have fewer than seven interferograms. | The search needs interferograms with equal lags. A single-reference network has none. |
| `max_height` multiplied by the spread is less than $\pi$. | The coefficients in each lag group are almost equal. This occurs when `phase_per_meter` is proportional to the acquisition time. The height phase is then the same as the phase of a constant velocity. |
| The search needs more than 4097 trial heights. | `max_height` multiplied by the spread is more than 1536 rad. Decrease `max_height`. |
| A date has no value in `phase_per_meter`. | The coefficient is unknown. |
| The unwrap method is not whirlwind, or the temporal coherence is absent. | The inputs are incomplete. |

Dolphin does the test of the third and fourth conditions only if one pixel or
more passes step 2.

For a pixel that fails a check of step 5, Dolphin does not raise an error. The
height of the pixel is the filled value or 0. A height of 0 does not change
the interferogram.

### 5.2 Other limits

- The height is relative to the local reference. It has no vertical datum. Do
  not use it as a correction to a DEM.
- The height model does not estimate a height error that changes slowly across
  the window of the local reference. Such an error does not cause ambiguity
  errors between adjacent pixels.
- `phase_per_meter` has one value for each date for the full grid. The model
  does not include a change of the baseline, the slant range or the incidence
  angle across the grid.
- The search does not remove a velocity that changes with time. Such a
  velocity can change the height estimate if it correlates with the
  coefficients in a lag group.
- An incorrect height can cause ambiguity errors. The height phase of the
  interferograms sums to zero around each loop of dates. Thus a loop closure
  test can fail to find these errors.
- With the height model, whirlwind gets a correlation that Dolphin estimates
  from the phase. The unwrapped phase can thus be different from a run without
  the height model, also where the height is 0.
- The numbers in steps 1, 3, 4, 5, 6 and 7 that are not options are constants
  in `dolphin.unwrap._height` and `dolphin.unwrap._whirlwind`. The comment of
  each constant gives its meaning and its unit. The word "Empirical" in a
  comment identifies a value that has no derivation. The window sizes are in
  pixels. They do not change with the pixel spacing.
