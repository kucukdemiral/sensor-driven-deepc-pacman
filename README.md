# Sensor-Driven 2D Pac-Man via Safety-Filtered DeePC (Zero RL)

**A completely reinforcement-learning-free autonomous agent that uses only 2D distance+color raycasts to learn unknown coupled inertial dynamics and fruit score valences live from scratch, clearing 100% of green targets while avoiding red hazards and random walls.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Zero RL](https://img.shields.io/badge/Method-Safety--Filtered%20DeePC-2ea44f)](./deepc_controller.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](./LICENSE)

---

## Live Autonomous Learning & Control Animation

Watch the agent start with **zero prior knowledge** of its own motor dynamics (unknown mass, anisotropic drag, actuator lag, and unknown motor skew angle) or which colors give positive vs. negative rewards:
1. Collects safe micro-excitation samples to build a full-rank Hankel behavioral model (`12-step` prediction error `< 3 × 10⁻¹⁰`),
2. Identifies color valences online via Recursive Least Squares (`Green ≈ +10.0`, `Red ≈ -15.0`, `Wall ≈ -5.0`),
3. Switches to **Safety-Filtered DeePC** (`~6.4 ms/step`, fast Dual Hildreth QP) with live tangent half-space safety barriers to clear **100% of green targets**.

![Live Sensor-Driven Safety-Filtered DeePC Pac-Man](assets/pacman_deepc_live.gif)

---

## 10-Arena Random Benchmark Results

![Multi-Panel Benchmark Diagnostics](assets/deepc_pacman_results.png)

| Controller (`10` Randomized Arenas) | Green Targets Cleared (Mean / Min) | Full Arena Completion Rate | Mean Red Hazards Hit | Mean Score | Mean Step Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VA-SF-DeePC (Proposed, Zero RL)** | **`100.0% / 100.0%`** | **`100.0%`** | **`0.0`** | **`157.5`** | **`6.41 ms`** |
| Uncompensated Geodesic PD (Ablation) | `86.9% / 68.8%` | `20.0%` | `0.4` | — | — |
| Tabula-Rasa Single-Episode Online Run | `100.0% (16/16)` | `100.0%` | `1` (discovery) | `135.0` | `5.87 ms` |

---

## Repository Structure

```text
sensor-driven-deepc-pacman/
├── pacman_env.py          # Continuous 2D arena, random walls, 4th-order coupled plant & M-ray sensor
├── deepc_controller.py    # SafetyFilteredDeePCController (RLS + Hankel LQ + Hildreth QP) & baselines
├── run_experiments.py     # Willems lemma check, tabula-rasa run & 10-arena benchmark script
├── assets/                # Live animation GIF, diagnostic plots & benchmark summary JSON
└── requirements.txt
```

---

## Quick Start

```bash
git clone https://github.com/kucukdemiral/sensor-driven-deepc-pacman.git
cd sensor-driven-deepc-pacman
pip install -r requirements.txt

# Run Willems verification, Tabula-Rasa learning, and 10-arena benchmark
python run_experiments.py
```

---

## License

MIT License — see [LICENSE](./LICENSE).
