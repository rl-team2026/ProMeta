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
- Held-out ice localization: bbox mean error 34.82 mm (94/100 detected), contour
  mean error 29.66 mm (94/100), and fused evidence plus calibrated offset mean
  error 29.39 mm (100/100; 95% bootstrap CI [28.52, 30.46] mm).
- The historical `-0.12 m` X offset increases held-out mean error to 101.46 mm
  and must not be used. The independently estimated median offset is
  `-0.000688 m`.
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
- Methods: sequential, spatial greedy, earliest-deadline-first (EDF), masked
  Double DQN, and exact small-instance ProMeta. All methods receive identical
  geometry, deadlines, capacity, action times, and legal actions.
- Exact small-instance ProMeta reaches 67.80% deadline satisfaction, compared
  with 42.36% for masked Double DQN and 48.12% for EDF. The paired ProMeta--DQN
  difference is 25.44 percentage points (95% mission-bootstrap CI
  [23.01, 27.89]).
- ProMeta travels 37.85 m on average, only 0.38 m farther than Double DQN and
  1.85 m farther than spatial greedy. The diagnostic uses fixed durations,
  simultaneously available tasks, and complete enumeration for two to six
  tasks; it does not establish general superiority over neural routing.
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
- At 50 orders, mean ProMeta planning time is 0.20 s on Cafe and 1.69--1.73 s
  on C101/R101/RC101 after one untimed warm-up call per policy. The largest
  map-level mean peak additional Python allocation is 470.3 KiB (0.46 MiB) at
  six orders; this is `tracemalloc` allocation, not process RSS. The peak is
  nonmonotonic because six-order beam search retains more partial plans than
  the bounded rollout used for larger queues.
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
