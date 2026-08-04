# ProMeta: Risk-Aware Capacity Scheduling for Dynamic Cafe-Service Workflows

<div align="center">

**A reproducible event-driven scheduling benchmark with ROS 2, stereo vision,
and dual-arm interfaces retained as implementation context.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)]()
[![ROS2 Jazzy](https://img.shields.io/badge/ROS2-Jazzy-green.svg)]()

</div>

---

## Abstract

ProMeta is a capacity-aware rolling planner for dynamic cafe-service orders.
It enumerates feasible ordered batches, predicts each released order's on-time
probability, and updates separate navigation and service-duration scales from
observed action times. The primary evidence is a controlled event-driven
simulation study; the ROS 2, stereo-vision, and dual-arm modules provide
implementation context and do not establish physical deployment reliability.

---

## System Overview

```
User: "Please send an iced coffee to table 3"
      │
      ▼
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  LLM Dialog  │───→│  Nav to Bar  │───→│ Vision+Grasp │───→│  Nav to Table│───→│  Place Cup  │
│  Extract     │    │  Nav2 Plan   │    │ Stereo+Arm   │    │  Nav2 Plan   │    │  Arm Place  │
│ (Integration)│    │ (Navigation) │    │(Vision+Manip)│    │ (Navigation) │    │(Manipulation)│
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
```

The system integrates four core capabilities into a closed-loop pipeline:

| Module | Capability | Key Technology |
|--------|-----------|---------------|
| **Navigation** | SLAM mapping, path planning, autonomous navigation | ROS2 Nav2, SLAM Toolbox, Twist decomposition |
| **Vision** | Cup detection, stereo localization, 3D coordinate recovery | YOLOv8, stereo calibration, dual-model voting |
| **Manipulation** | Visual-guided grasping, precise placement | Forward kinematics, coordinate transform |
| **Integration** | LLM dialogue, RL scheduling, time-aware replanning | DQN, probabilistic prediction, online replanning |

---

## Key Contributions

### 1. Two-Stage Detection with Contour Refinement for Transparent Cups

Transparent/semi-transparent cups (e.g., iced coffee cups) present a fundamental challenge for YOLO-based detectors due to low visual contrast. We propose a **two-stage detection pipeline**:

- **Stage 1 (Coarse)**: YOLO provides initial bounding box estimation
- **Stage 2 (Fine)**: Otsu thresholding + morphological contour extraction within the ROI refines the center to the **contour centroid**, which better reflects the actual cup body position

On the held-out ice-cup session, contour refinement reduces mean 3D error from
34.77 mm to 29.66 mm and removes the bbox-center outlier. Material offsets are
estimated from a separate calibration session; a fixed cross-session offset is
not assumed.

### 2. Dual-Model Voting for Cup Type Disambiguation

A single YOLO model often confuses cup types (hot vs. ice) when they share similar shapes. We introduce a **dual-model voting mechanism**:

- Load both the target cup model and the contrastive cup model
- Normalize each response using its positive-session calibration scale
- Fuse the normalized model support with a material appearance score computed
  from saturated brown/blue pixels in the candidate ROI
- Reject candidates whose fused evidence is below the configured threshold

Raw confidences from separately trained one-class detectors are not directly
comparable. On the independent ice-cup session, raw comparison fails on all 100
images, whereas the calibrated dual-evidence rule recovers all 100. An
independent hot-cup session is still required for balanced test accuracy.

### 3. Spatial-Temporal RL Scheduler with Multi-Cup Carrying

We formulate the multi-order delivery problem as an MDP and train a DQN agent to optimize delivery sequences:

- **Multi-cup carrying**: The dual-arm robot can carry up to 2 cups simultaneously, reducing round trips to the bar
- **Spatial awareness**: Sinusoidal spatial embeddings encode table positions and zone clustering, enabling the agent to learn that same-side tables should be served consecutively
- **Temporal awareness**: Deadline-urgency features drive priority decisions

The revision benchmark trains five independent Double DQN agents and evaluates
all methods on the same 200 held-out task sets. Double DQN reduces mean distance
by 13.14% relative to sequential delivery, but is 3.99% longer than the strong
spatial-greedy baseline and 8.31% above an exact distance lower bound.

### 4. Probabilistic Time Prediction with Online Replanning

Instead of deterministic time estimates, we model task completion time as a probability distribution:

- **Probabilistic prediction**: `P(completion ≤ deadline) = 0.92` rather than "estimated 17.5s"
- **Opportunity-constrained scheduling**: Only accept plans where `P(on-time) ≥ 1-ε`
- **Online replanning**: Continuously monitor execution; if completion probability drops below threshold, trigger replanning with updated estimates

---

## Method Details

### Navigation Pipeline

```
rabo Simulator ──→ Topic Bridge ──→ ROS2 Ecosystem
                                      ├── SLAM Toolbox (mapping)
                                      ├── Nav2 (path planning)
                                      └── Twist decomposition (angular/linear priority)
```

- **SLAM mapping**: Uses laser scan data via `slam_toolbox` to build occupancy grid maps
- **Nav2 navigation**: AMCL localization + DWA local planner + behavior tree
- **Twist decomposition**: Separates rotation and translation commands to avoid jerky motion

### Stereo Vision Pipeline

```
Left/Right Images ──→ YOLO Detection ──→ Dual-Model Voting ──→ Stereo Matching ──→ 3D Localization
                          │                                              │
                          ▼                                              ▼
                   Bounding Box                                    Contour Refinement
                   (Coarse Center)                                (Fine Centroid)
```

- **Stereo calibration**: Zhang's method with 56 image pairs, yielding reprojection error < 0.3px
- **Disparity computation**: Bounding box centers matched across left/right images
- **3D recovery**: Triangulation using rotation matrix **R** and translation vector **t** from stereo calibration

### RL Formulation

| Component | Design |
|-----------|--------|
| **State (64-dim)** | Location (8) + pending counts (6) + carried flags (6) + cup types (12) + deadline slack (6) + distances (8) + relative table coordinates (12) + load one-hot (3) + global meta-features (3) |
| **Action (14)** | Navigation to home/bar/table1--6 (8) + explicit pickup for table1--6 (6) |
| **Reward** | Delivery (+10), on-time (+8)/late (-8), completion (+5), pickup (+0.5), full-load (+1), same-side (+1), distance cost (-0.2d), invalid (-5), step (-0.05) |
| **Network** | Masked Double DQN with two 256-unit hidden layers, replay buffer, held-out validation, and target-network updates |

---

## Project Structure

```
cafe_service/
├── config.py                        # Global configuration (topics, IDs, robot parameters)
├── requirements.txt                 # Python dependencies
│
├── navigation/                      # SLAM mapping + Nav2 autonomous navigation
│   ├── topic_bridge.py              #   rabo ↔ ROS2 topic bridge
│   ├── mapping.py                   #   SLAM mapping script
│   ├── navigator.py                 #   Navigation wrapper class
│   ├── set_goals.py                 #   Goal point setup
│   └── navigation.py                #   Navigation execution
│
├── vision/                          # Stereo vision + YOLO cup detection
│   ├── cup_detector/                #   Deployed detection module
│   │   ├── detector.py              #     CupDetector + DualCupDetector
│   │   └── config/                  #     ONNX models + calibration files
│   ├── stereo_localization/         #   Stereo calibration + localization
│   ├── yolo_training/               #   YOLO training pipeline
│   ├── create_positon_img_data/     #   Calibration data collection
│   └── demo/                        #   Offline detection demo
│
├── manipulation/                    # Robotic arm grasping + placing
│   ├── serve.py                     #   Serve class (grab + place interface)
│   ├── demo_grab_cup.py             #   Vision-guided grasping demo
│   └── demo_place_cup.py            #   Placing demo
│
└── integration/                     # System integration + LLM dialogue
    ├── chat_delivery.py             #   Full pipeline (dialogue + delivery)
    ├── rl_delivery.py               #   RL-enhanced delivery
    ├── rl_agent.py                  #   DQN agent + environment
    ├── task_planner.py              #   Multi-strategy task planner
    ├── time_predictor.py            #   Probabilistic time predictor
    ├── scene_model.py               #   Scene graph + spatial embedding
    ├── experiment.py                #   Reproducible experiment script
    └── points.txt                   #   Navigation waypoints
```

---

## Getting Started

### Prerequisites

- **rabo Simulator**: Access from [www.rabo.cc](https://www.rabo.cc) (provides the cafe simulation scene)
- **ROS2 Jazzy** with Nav2 stack
- **Python 3.12** with venv

### 1. Set Up the Simulation Scene

1. Visit [www.rabo.cc](https://www.rabo.cc) and log in via WeChat
2. Navigate to **Plaza → Cafe Service Robot → Copy**
3. Create and link a development environment

### 2. Install Dependencies

```bash
# Clone the repository
git clone https://github.com/rl-team2026/cafe_service.git
cd cafe_service

# Create virtual environment (with system-site-packages for ROS2 access)
python3 -m venv venv --system-site-packages
source venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt

# Install ROS2 dependencies (system-level)
sudo apt install -y ros-jazzy-navigation2 ros-jazzy-nav2-bringup \
    ros-jazzy-slam-toolbox ros-jazzy-teleop-twist-keyboard \
    ros-jazzy-cv-bridge ros-jazzy-tf2-ros \
    ros-jazzy-rabo-robocap-msgs
```

### 3. Configure API Key

Set your DashScope (Alibaba Cloud) API key as an environment variable for LLM dialogue:

```bash
export DASHSCOPE_API_KEY="your-api-key-here"
```

### 4. Run the System

```bash
# Start the simulation in rabo.cc, then:
source /data/venv/bin/activate
python /data/cafe_service/integration/chat_delivery.py
```

### 5. Run Experiments

```bash
cd integration

# Run all comparative experiments
python experiment.py

# Train RL agent first, then run experiments
python experiment.py --train --episodes 1000

# Run the primary six-regime dynamic benchmark (3000 missions)
cd ..
python integration/dynamic_simulation_benchmark.py \
  --missions-per-regime 500 \
  --output integration/artifacts/revision/dynamic_simulation_benchmark.json
python integration/analyze_dynamic_simulation.py

# Fit platform timing records and run scale/transfer experiments
python integration/validate_duration_history.py
python integration/scalable_simulation_benchmark.py
python integration/analyze_scalable_benchmark.py

# Run the regression and determinism tests
python -m unittest integration.tests.test_revision_core
```

The large raw benchmark records are versioned as compressed files under
`integration/artifacts/revision/`. To inspect them without rerunning the
experiments, decompress the required file, for example:

```bash
gzip -dk integration/artifacts/revision/dynamic_simulation_benchmark.json.gz
```

The uncompressed JSON files, model weights, per-seed training histories, and
the duplicate `output/` bundle are intentionally excluded from Git.

---

## Experimental Results

The primary benchmark contains 500 missions in each of six regimes and compares
eight policies on the same tasks and action-duration realizations.

| Method | Tasks on time | Priority utility | Distance (m) | Brier | ECE |
|--------|--------------:|-----------------:|-------------:|------:|----:|
| Spatial-2 | 39.22% | 40.09% | **44.13** | - | - |
| Deterministic RH + update | 43.01% | 48.53% | 44.91 | - | - |
| ProMeta, fixed model | 43.96% | 50.47% | 46.67 | 0.049 | 0.050 |
| **ProMeta** | **45.01%** | **51.86%** | 46.80 | **0.033** | **0.025** |

Relative to adaptive deterministic rolling horizon, ProMeta improves task
on-time rate by 2.08 percentage points and priority utility by 3.33 points.
Both paired effects remain significant after Holm correction over 21 pooled
comparisons. Spatial-2 remains the distance leader, so the result is a
timeliness-distance tradeoff rather than universal dominance.

See `integration/artifacts/revision/EVIDENCE_MANIFEST.md` for the distinction
between simulated, measured, and unsupported evidence.

---

## Citation

If you find this work useful, please cite:

```bibtex
@misc{prometa2026,
  title={ProMeta: Probabilistic Meta-Cognitive Replanning for Dual-Arm Cafe Service Robots},
  author={Chuanyu Da},
  year={2026},
  url={https://github.com/rl-team2026/cafe_service}
}
```

---

## Acknowledgments

- [rabo.cc](https://www.rabo.cc) — Simulation platform and robot SDK
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — Object detection framework
- [ROS2 Nav2](https://github.com/ros-planning/navigation2) — Navigation stack

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
