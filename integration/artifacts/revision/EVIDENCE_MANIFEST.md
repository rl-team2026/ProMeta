# ProMeta Revision Evidence Manifest

This file separates measured records from controlled simulation and from
unsupported values inherited from the previous manuscript. A paper table may
only use a result below if its evidence type is stated explicitly.

## Session-level vision evidence

- Source: three stereo capture sessions, 100 image pairs per session.
- Calibration: hot session `data_1773569844.4680681` and ice session
  `data_1774197614.6753004`.
- Held-out test: ice session `data_1774243632.0999305`.
- Raw cross-model confidence comparison: 0/100 held-out ice images classified
  as ice.
- Calibrated detector/material evidence: 100/100 held-out ice images classified
  as ice. This is an ice-only cross-session recall result, not balanced test
  accuracy; a second independent hot session is still required.
- Held-out ice localization: bbox mean error 34.77 mm (94/100 detected), contour
  mean error 29.66 mm (94/100), and fused evidence plus calibrated offset mean
  error 29.40 mm (100/100).
- The historical `-0.12 m` X offset increases held-out mean error to 101.46 mm
  and must not be used. The independently estimated median offset is
  `-0.000680 m`.
- Machine-readable source:
  `vision/artifacts/revision/vision_session_evaluation.json`.

## Robot execution-time records

- Source: `integration/time_history.json`.
- Record count: 68 robot-platform operation records.
- A chronological split within action type uses 46 records for fitting and 22
  for holdout validation. Holdout MAE is 27.13 s, RMSE is 46.68 s, and mean
  error is -13.83 s. Only seven placement records are available.
- These records constrain simulator action-duration moments. They do not by
  themselves establish a site's physical operating distribution, end-to-end
  success, collision, or drop rates.
- Machine-readable source:
  `integration/artifacts/revision/duration_fit.json`.

## Controlled scheduling simulation

### Primary dynamic benchmark

- Six prespecified regimes with 500 independently generated missions each:
  nominal, heavy load, navigation shift, service shift, blocked route, and
  mixed shift.
- Eight policies receive the same released tasks and common action-duration
  realizations. The comparison includes single-capacity FCFS, capacity-two
  spatial greedy and EDF, fixed and adaptive deterministic rolling horizon,
  fixed and adaptive ProMeta, and a capacity-one ProMeta ablation.
- Adaptive ProMeta reaches 45.01% task-level on-time completion and 51.86%
  on-time priority utility. Adaptive deterministic rolling horizon reaches
  43.01% and 48.53%, while Spatial-2 reaches 39.22% and 40.09%.
- Relative to adaptive deterministic rolling horizon, the paired improvements
  are 2.08 percentage points in task on-time rate and 3.33 points in priority
  utility. Both remain significant after Holm correction over 21 pooled
  comparisons (`p < 10^-4`).
- Online duration updating reduces Brier score from 0.049 to 0.033 and expected
  calibration error from 0.050 to 0.025 relative to fixed ProMeta.
- Spatial-2 remains the distance leader at 44.13 m; ProMeta travels 46.80 m.
  This timeliness-distance tradeoff is reported explicitly.
- Evidence type: controlled event-driven simulation, not a digital twin or
  physical deployment measurement.
- Machine-readable sources (the raw record is gzip-compressed in Git):
  `integration/artifacts/revision/dynamic_simulation_benchmark.json.gz` and
  `integration/artifacts/revision/dynamic_analysis/dynamic_analysis_summary.json`.

### Static implementation diagnostic

- Five training seeds: 11, 23, 37, 53, and 71.
- 3,000 training episodes per seed.
- 200 test instances generated once with seed 20260719 and held fixed for all
  methods.
- Methods: sequential, spatial greedy, earliest-deadline-first (EDF), and
  masked Double DQN; an exact capacity-constrained distance oracle supplies a
  lower bound.
- Double DQN completes every task, reduces distance by 13.14% versus sequential
  execution, travels 3.99% farther than spatial greedy, and is 8.31% above the
  distance oracle. Its deadline satisfaction is 42.36%, below EDF at 48.12%.
- Evidence type: controlled simulation, not robot-platform measurement.
- Machine-readable source (gzip-compressed in Git):
  `integration/artifacts/revision/scheduling_benchmark.json.gz`.

### Scale, exact-reference, map-transfer, and sensitivity study

- Sizes: 6, 10, 20, 30, and 50 released orders.
- Geometries: Cafe and task families derived from public Solomon C101, R101,
  and RC101 coordinates and relative time-window widths. These are not
  canonical VRPTW benchmark solutions or best-known-value comparisons.
- Strong baselines: robust rolling horizon using `mu + 1.28 sigma` and a
  24-scenario sample-average approximation with common scenarios.
- Complete ordered-partition enumeration provides the six-order reference.
  Across 40 cases, ProMeta's mean expected priority-score gap is 1.87%.
- At 50 orders, mean ProMeta planning time is 0.31 s on Cafe and 1.73--1.81 s
  on C101/R101/RC101. The largest median peak additional Python allocation is
  69.6 KiB; this is `tracemalloc` allocation, not process RSS.
- Across 80 paired twenty-order missions, ProMeta has the highest mean priority
  utility on all four geometries, while robust planning travels 9.81 m less on
  average. This is a utility-distance tradeoff, not universal dominance.
- One-factor-at-a-time sensitivity covers update coefficient, CV, capacity,
  deadline tightness, release rate, and prediction bias.
- Evidence type: controlled event-driven simulation.
- Machine-readable sources:
  `integration/artifacts/revision/scalable_benchmark.json` and
  `integration/artifacts/revision/scalable_analysis/headline_results.json`.

## Controlled replanning stress test

- 5,000 missions with seed 20260720.
- Actual durations are sampled from log-normal distributions with a 15% delay
  disturbance; the monitor uses Gaussian moment approximations fitted from the
  68 time-history records.
- Probabilistic ordering raises task-level on-time rate from 61.65% (no
  replanning) to 72.86% and on-time priority utility from 61.91% to 75.66%.
- Cancellation raises retained-task on-time rate to 85.06%, but completion
  falls to 71.27%; this trade-off must be reported.
- Evidence type: controlled Monte Carlo stress test, not physical execution.
- Machine-readable source (gzip-compressed in Git):
  `integration/artifacts/revision/replanning_benchmark.json.gz`.

## Unsupported values removed from the revised claims

- The previous 50-trial dual-arm ablation table has no per-trial source log.
- The previous end-to-end success table mixes measured, reconstructed, and
  estimated values; its success rates are not publishable as measurements.
- The previous 90% dual-cup success, 0% type error, 100% single-cup success,
  and scenario-specific path improvements must not appear as verified claims
  until their raw trials are supplied.

## Experiments required before making physical-system claims

- Collect an independent hot-cup session using the same protocol as the
  held-out ice session.
- Run randomized dual-arm ablations with at least 30 trials per configuration;
  log collision, drop, pose error, execution time, and failure stage.
- Run end-to-end trials with fixed scenario definitions, randomized order, and
  per-trial logs. Report binomial confidence intervals and failure taxonomy.
- Calibrate predicted deadline probabilities on held-out platform runs rather
  than only in the Monte Carlo stress test.

These physical experiments are not prerequisites for the present simulation
claim. They are prerequisites for claims about grasp reliability, collision
safety, end-to-end deployment success, or real-user acceptance.
