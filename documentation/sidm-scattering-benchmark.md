# Comparing homogeneous SIDM scattering counts

Use physical elapsed time consistently in the simulation and analytical
prediction. With `ComovingIntegrationOn=0`, SIG4's `All.Time`, `TimeMax`,
timesteps, snapshot times and `Sync-Point ... Time:` log entries use code units:

```
UnitTime_in_s = UnitLength_in_cm / UnitVelocity_in_cm_per_s
time_Gyr = time_code * UnitTime_in_s / 3.15576e16
```

The units in `param1.txt` (1 kpc and 1 km/s) give **0.977792354298 Gyr per
code-time unit**. Thus code time 50 is 48.8896177149 Gyr. The startup log now
prints this conversion explicitly for non-comoving runs. Read the parameter
file from the actual run; `param1.txt` itself is a halo example, not the
homogeneous Appendix A run configuration.

## Analytical rate

For a uniform, periodic box with gravity disabled, equal particle masses,
constant cross section and isotropic Maxwellian velocities,

```
mean_relative_speed = 4 * sigma_1d / sqrt(pi)
events_per_second = (N / 2) * rho * (sigma/m) * mean_relative_speed
```

Convert rho and speed to cgs in this formula. The factor 1/2 counts each
collision once, matching SIG4's event counter. For Appendix A's N=10000,
rho=1e7 Msun/kpc^3, sigma/m=10 cm^2/g and sigma_1d=3.54 km/s, the prediction is
853.385499514 events/Gyr, or 834.433816694 events/code-time with the example
units. Use the actual run's physical values when they differ.

If code times are multiplied directly by the rate in events/Gyr, a correctly
normalized simulation appears to have a ratio of **0.977792354298**, a 2.22%
deficit. Correcting that mistake changes a ratio of 0.98 to approximately
1.00226. This conversion does not depend on `NGB_NUM_SC` or
`TOLERATE_MULTI_SC_FAC`.

**Confirmed for the supplied r11 run at commit 4028960.** Its `param11.txt`
uses exactly the units above. Its original `extract_scatter.py` copies the
`Sync-Point` time directly into a column labeled Gyr, and `test_sc(3).ipynb`
multiplies that column by `slope_per_Gyr` without conversion. Re-running the
original extractor reproduces the supplied table byte-for-byte.

| Comparison | Measured events | Analytical events | Ratio |
| --- | ---: | ---: | ---: |
| Last original table row, code time 49.95 treated as Gyr | 41692 | 42626.6057007 | 0.9780745925 |
| Same row, with the time unit corrected | 41692 | 41679.9691439 | 1.0002886484 |
| Full log, final code time 50 = 48.8896177149 Gyr | 41713 | 41721.6908347 | 0.9997916951 |

The full-log comparison has a rough Poisson fractional counting scale of
1/sqrt(41722) = 0.00490 (0.49%). Its observed 0.021% deviation does not imply
that a single run validates the algorithm to that precision.

The binary initial conditions contain 10000 equal-mass particles of 1e6 Msun
in a 10 kpc box, confirming rho=1e7 Msun/kpc^3. Their RMS one-dimensional
velocity dispersion about the mean is 3.54396879 km/s; the exact mean speed
over distinct initial pairs is 8.00583318 km/s, 0.212% above the nominal
Maxwellian value 7.98892450 km/s. Neither explains a 2% deficit. The recorded
kinetic energy changes by only 0.01745% over the run. These checks use the
supplied files; no new simulation was run.

Other curves using the same units and extraction pipeline acquire the same
multiplicative correction, regardless of neighbor-search or multi-scattering
settings. Already converted Gyr inputs must not be converted again.

## Extract counts from the run log

For the homogeneous benchmark with synchronized particle timesteps:

```bash
python3 tools/extract_sidm_scattering.py r11.out scatter_physical_Gyr.txt \
  --parameters param11.txt --binsize 0.05
```

The extractor converts code time to Gyr, accepts integer/decimal/exponent time
formats, and records cumulative counts at the next synchronization boundary,
after their integration interval. Optional sampling keeps actual boundary
times, including the last boundary, instead of assigning future counts to
earlier nominal bin labels. Omit `--binsize` to retain every boundary. Logs
with individual particle timesteps need separate exposure accounting and are
rejected when not all particles participate at a synchronization boundary.

The original extractor's first row labels 69 events as time 0.05, although it
includes counts logged at code time 0.0732422. Its time regex also misses
integer times such as 0, 25 and 50. These are secondary extraction issues, not
the cause of the common 2.22% multiplicative offset. The initial SIDM call in
r11 has zero active particles, so the first step contributes no scattering;
that step is only 1/2048 = 0.0488% of the full run duration.

## Compare existing counts

`tools/analyze_sidm_scattering.py` accepts a whitespace-separated file with
columns `time cumulative_events`, with optional `#` or `%` comments. Choose
the input time unit explicitly. For times in code units:

```bash
python3 tools/analyze_sidm_scattering.py counts.txt \
  --parameters path/to/actual-run-parameters.txt --time-unit code \
  --particles 10000 --density-msun-kpc3 1e7 \
  --cross-section-cm2-g 10 --sigma1d-km-s 3.54 > comparison.csv
```

Use `--time-unit gyr` if the input column has already been converted. Output
columns are elapsed Gyr, measured events, analytical events and ratio. The
default count origin is `TimeBegin`; for a restarted interval use
`--count-start-time` (in input units) and `--initial-count` together to specify
the time and cumulative count at its start. The ratio at zero exposure is NaN.
The script rejects comoving runs: a scale factor is not physical elapsed time.
The output of `extract_sidm_scattering.py` is already in Gyr, so use
`--time-unit gyr` with that file.

In an existing notebook, for an unconverted code-time column and counts
starting at `TimeBegin`, the essential correction is:

```python
unit_time_gyr = UnitLength_in_cm / UnitVelocity_in_cm_per_s / 3.15576e16
elapsed_gyr = (time_code - TimeBegin) * unit_time_gyr
scat_pred = slope_per_Gyr * elapsed_gyr
ratio = scat_meas / scat_pred  # mask zero exposure before plotting
```

Plot `elapsed_gyr` on the horizontal axis too. Do not change scattering
probabilities or cross sections by an empirical factor of 1/0.98.

## Interpretation and checks

- Align counts with their actual integration exposure. `do_sidm_whole_step()`
  runs after assigning the new particle timesteps: pairing its just-generated
  count with the preceding `Sync-Point` time can misalign the comparison.
  The comparison tool expects already aligned cumulative counts and does not
  infer exposure from those log lines or from a filename containing `Gyr`.
- The nearest-38 fix corrects which particles define the kernel and contribute
  to the rate. Earlier agreement near one cannot validate the old neighbor
  selection: selection bias and normalization errors can compensate. Whether
  that happened in these runs requires their data.
- The 38th neighbor lies at the cubic kernel boundary, where W=0. This does
  **not** justify multiplying rates by 38/37. For homogeneous Poisson samples,
  the volume V_38 has a Gamma distribution and the other 37 particles are
  uniform inside it. Consequently E[sum W] = 37 E[1/V_38] = number density.
  `tests/test_cpns_kernel_normalization.py` checks the actual production kernel
  by numerical integration and 500000 sampled neighborhoods.
- If time units are already correct, compare preliminary candidate events with
  accepted events to quantify collision vetoes, check the sampled velocity
  dispersion, and repeat with smaller timesteps and independent seeds. A
  kernel normalization check does not test these effects or MPI execution.
  The curves share cumulative events between times, so successive plotted
  points are not independent statistical samples.

Run the standalone checks with:

```bash
python3 tests/test_sidm_scattering_benchmark.py
python3 tests/test_cpns_kernel_normalization.py
python3 tests/test_extract_sidm_scattering.py
```

The supplied r11 data confirm agreement with unity after the unit correction.
The other curves have not been independently recomputed from their raw logs.
