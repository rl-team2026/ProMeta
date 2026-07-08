# ProMeta: Probabilistic Meta-Cognitive Replanning for Dual-Arm Cafe Service Robots

<div align="center">

**A full-stack autonomous robot system for cafe table delivery — from LLM dialogue to physical cup placement.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)]()
[![ROS2 Jazzy](https://img.shields.io/badge/ROS2-Jazzy-green.svg)]()

</div>

---

## Abstract

We present an integrated autonomous service robot system that performs end-to-end cafe delivery: a customer issues a natural language order (e.g., "send an iced coffee to table 3"), and the robot autonomously navigates to the bar, locates and grasps the target cup via stereo vision, delivers it to the specified table, and returns. The system addresses key challenges in **transparent object detection**, **dual-model disambiguation**, **multi-cup carrying with spatial-temporal optimization**, and **probabilistic time-aware replanning**.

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

This approach achieves sub-pixel center accuracy and naturally handles the **centroid offset** caused by transparent liquid surfaces (measured ~0.12m in world coordinates), which would cause systematic grasping failure if using the bounding box center directly.

### 2. Dual-Model Voting for Cup Type Disambiguation

A single YOLO model often confuses cup types (hot vs. ice) when they share similar shapes. We introduce a **dual-model voting mechanism**:

- Load both the target cup model and the "other" cup model
- For each detection, compute the **confidence ratio**: `target_conf / max(other_conf, ε)`
- Only accept detections where the target model is significantly more confident than the other model
- This effectively eliminates cross-type false positives without requiring a multi-class detector

### 3. Spatial-Temporal RL Scheduler with Multi-Cup Carrying

We formulate the multi-order delivery problem as an MDP and train a DQN agent to optimize delivery sequences:

- **Multi-cup carrying**: The dual-arm robot can carry up to 2 cups simultaneously, reducing round trips to the bar
- **Spatial awareness**: Sinusoidal spatial embeddings encode table positions and zone clustering, enabling the agent to learn that same-side tables should be served consecutively
- **Temporal awareness**: Deadline-urgency features drive priority decisions

| Strategy | Same-side Tables | Distance Saved |
|----------|-----------------|---------------|
| Sequential (baseline) | bar → T2 → bar → T3 | — |
| RL (ours) | bar(2 cups) → T2 → T3 | **40.9%** |

*Table 2→Table 3 same-side: 3.65m direct vs. 6.18m via bar detour*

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
| **State (58-dim)** | Current location (8) + carried cups info (16) + remaining tasks (6) + distance features (8) + spatial embedding (16) + meta features (4) |
| **Action** | 8 discrete: {home, bar, table1-6} |
| **Reward** | Delivery completion (+20), same-side bonus (+5), en-route bonus (+3), distance cost (-d/10), invalid action (-5) |
| **Network** | DQN with 128-dim hidden layers, experience replay (10K buffer), target network update every 10 steps |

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
```

---

## Experimental Results

We evaluate three scheduling strategies across scenarios with varying spatial correlation:

| Scenario | Spatial Correlation | Sequential Distance | RL Distance | Improvement |
|----------|-------------------|--------------------|-------------|-------------|
| Same-side 2 tables | High | Baseline | — | **30-40%** |
| Opposite-side 2 tables | Low | Baseline | — | **10-20%** |
| Mixed 3 tables | Medium | Baseline | — | **20-30%** |
| Same-side 3 tables | High | Baseline | — | **35-45%** |
| 5 tables mixed | Complex | Baseline | — | **25-35%** |

Key findings:
- **Spatial clustering is the dominant factor**: Same-side tables benefit most from multi-cup carrying
- **RL learns TSP-like routing**: Greedy nearest-neighbor + same-side prioritization emerges naturally
- **Bar round-trips are the bottleneck**: Reducing bar visits from N to ⌈N/2⌉ is the primary efficiency gain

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
