# ProMeta: Risk-Aware Capacity Scheduling and Execution Monitoring

ProMeta is a rolling-horizon scheduler for dynamic cafe-service workflows. It
constructs capacity-feasible delivery batches, estimates each order's on-time
probability, ranks candidate plans by priority-aware service objectives, and
updates navigation and service-duration models from execution feedback.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)

## Scope

The revised paper establishes a **simulation-level scheduling contribution**.
Its primary evidence comes from controlled event-driven experiments covering
dynamic arrivals, duration shifts, bounded search, exact-reference quality,
map transfer, calibration, and parameter sensitivity.

The ROS 2 navigation, stereo-vision, and dual-arm modules are retained as
implementation context. They do not, by themselves, establish physical-robot
reliability, collision safety, grasp success, or end-to-end deployment success.

## Method

At each planning event, ProMeta:

1. observes released orders and measured action durations;
2. updates separate navigation and service-time scales;
3. enumerates or bounds capacity-feasible ordered batches;
4. estimates `P(C_i <= d_i)` for each released order;
5. ranks plans lexicographically by priority-weighted on-time utility, on-time
   count, expected lateness, and travel distance;
6. executes the first batch and replans after new releases or execution events.

The current paper title is:

> **ProMeta: Risk-Aware Capacity Scheduling and Execution Monitoring for
> Dynamic Cafe-Service Workflows**

## Reproduce The Paper Experiments

### 1. Install

```bash
git clone https://github.com/rl-team2026/ProMeta.git
cd ProMeta

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scheduling benchmarks require NumPy and SciPy. Plot generation additionally
requires Matplotlib. The platform-facing modules require the ROS 2 and rabo.cc
dependencies listed in `requirements.txt` and the module READMEs.

### 2. Primary Dynamic Benchmark

```bash
python integration/dynamic_simulation_benchmark.py \
  --missions-per-regime 500 \
  --output integration/artifacts/revision/dynamic_simulation_benchmark.json

python integration/analyze_dynamic_simulation.py
```

This benchmark runs 3,000 paired missions across six workload and duration-shift
regimes. All methods receive the same tasks and action-duration realizations.

### 3. Duration Fitting, Scale, Transfer, And Sensitivity

```bash
python integration/validate_duration_history.py
python integration/scalable_simulation_benchmark.py
python integration/analyze_scalable_benchmark.py
```

The scale study covers 6, 10, 20, 30, and 50 released orders on the cafe map and
three Solomon-derived geometries. Six-order cases include a complete-enumeration
reference.

### 4. Replanning Stress Test

```bash
python integration/replanning_benchmark.py \
  --missions 5000 \
  --output integration/artifacts/revision/replanning_benchmark.json
```

### 5. Double DQN Diagnostic

```bash
python integration/research_benchmark.py
```

Double DQN is a supporting implementation diagnostic, not the primary ProMeta
planner. The paper's main scheduling claims come from the rolling-horizon
benchmarks above.

### 6. Vision Session Evaluation

```bash
python vision/evaluate_revision.py
```

The checked-in vision summary reports an independent ice-cup session only. It
must not be interpreted as balanced hot/ice test accuracy.

### 7. Tests

```bash
python -m unittest integration.tests.test_revision_core
```

The suite covers deterministic generation, capacity constraints, bounded-search
behavior, duration fitting, planner interfaces, and Double DQN masking.

## Evidence And Results

The evidence manifest distinguishes measured records, controlled simulation,
and unsupported physical-system claims:

- [`integration/artifacts/revision/EVIDENCE_MANIFEST.md`](integration/artifacts/revision/EVIDENCE_MANIFEST.md)

Headline results from the primary dynamic benchmark are:

| Method | Tasks on time | Priority utility | Distance (m) | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Spatial-2 | 39.22% | 40.09% | **44.13** | - | - |
| Deterministic RH + update | 43.01% | 48.53% | 44.91 | - | - |
| ProMeta, fixed model | 43.96% | 50.47% | 46.67 | 0.049 | 0.050 |
| **ProMeta** | **45.01%** | **51.86%** | 46.80 | **0.033** | **0.025** |

Relative to adaptive deterministic rolling horizon, ProMeta improves task-level
on-time completion by 2.08 percentage points and priority-weighted utility by
3.33 points. Spatial-2 remains the distance leader; the reported result is a
timeliness-distance tradeoff, not universal dominance.

Large raw benchmark records are stored as compressed JSON:

```bash
gzip -dk integration/artifacts/revision/dynamic_simulation_benchmark.json.gz
gzip -dk integration/artifacts/revision/replanning_benchmark.json.gz
gzip -dk integration/artifacts/revision/scheduling_benchmark.json.gz
```

## Repository Layout

```text
ProMeta/
├── integration/
│   ├── dynamic_simulation_benchmark.py   # primary paired benchmark
│   ├── scalable_simulation_benchmark.py  # scale, exact, transfer, sensitivity
│   ├── replanning_benchmark.py           # replanning stress test
│   ├── research_benchmark.py             # supporting Double DQN diagnostic
│   ├── analyze_dynamic_simulation.py     # tables and figures
│   ├── analyze_scalable_benchmark.py     # tables and figures
│   ├── validate_duration_history.py      # fit/holdout timing analysis
│   ├── tests/                            # regression tests
│   ├── benchmarks/solomon/               # public benchmark geometries
│   └── artifacts/revision/               # paper evidence and summaries
├── vision/
│   ├── evaluate_revision.py              # session-level perception evaluation
│   └── cup_detector/                     # calibrated detector implementation
├── navigation/                           # ROS 2/Nav2 implementation context
├── manipulation/                         # dual-arm implementation context
└── config.py                             # platform-facing configuration
```

## Platform Implementation Context

The following files are retained for integration work but are not canonical
paper-evaluation entry points:

- `integration/chat_delivery.py`: dialogue-to-delivery platform pipeline;
- `integration/rl_delivery.py`: platform execution with the learned policy;
- `integration/demo_cafe_service.py`: integration demonstration;
- `integration/experiment.py`: earlier comparative experiment driver;
- `navigation/` and `manipulation/`: ROS 2 and dual-arm interfaces.

Keeping these modules makes the implementation boundary inspectable. Results
from them should not be cited as physical trials unless per-trial logs and a
prespecified evaluation protocol are supplied.

## Citation

```bibtex
@misc{da2026prometa,
  title  = {ProMeta: Risk-Aware Capacity Scheduling and Execution Monitoring
            for Dynamic Cafe-Service Workflows},
  author = {Chuanyu Da and Tongchun Du and Tianqing Liu and Jiahao Gao and
            Biao Jie and Sheng Xu},
  year   = {2026},
  url    = {https://github.com/rl-team2026/ProMeta}
}
```

## Acknowledgments

This project uses the [rabo.cc](https://www.rabo.cc) simulation platform,
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), and
[ROS 2 Navigation](https://github.com/ros-navigation/navigation2).

## License

This repository is released under the [MIT License](LICENSE).
