# RL Snake — Progressive Reinforcement Learning & Hybrid Vision Architecture

A 12×12 Snake Reinforcement Learning benchmark built in PyTorch (Apple Silicon MPS / CUDA / CPU), progressing systematically from a 10-feature Double DQN to a **Dual-Branch Hybrid Vision CNN + Maze-Spatial PPO** agent that achieves **120.69 mean score** and **56.5% full-board clears (141/141)** on 200 unseen test seeds.

![Full 5-Model Comparison](runs/final_report/full_5model_comparison.png)

---

## Held-Out Test Results (Seeds 1000–1199, 200 Unseen Games)

All models and baselines were evaluated under identical rules (`grid_size=12`, starvation limit `max(160, 6 × free_cells)`).

| Model / Policy | Architecture / Inputs | Mean ± Std | Median | Max | Win % (141/141) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Random** | Uniform random baseline | 0.20 ± 0.45 | 0.0 | 2 | 0.0% |
| **Greedy-Safe** | 1-step collision-avoiding heuristic | 19.57 ± 6.74 | 18.0 | 40 | 0.0% |
| **M1: Basic DQN** | Double DQN (10 egocentric sensors) | 26.92 ± 7.19 | 27.0 | 46 | 0.0% |
| **BFS Baseline** | Shortest-path search (no ML) | 38.88 ± 10.93 | 40.0 | 62 | 0.0% |
| **M4 v1: Scratch CNN** | Pure-Vision PPO (`4×4` adaptive pool) | 59.88 ± 32.43 | 57.0 | 141 | 1.0% |
| **M4 v2: BC Overfit** | Distilled Sharp ResNet CNN (overfit BC) | 65.63 ± 25.40 | 66.0 | 118 | 0.0% |
| **M4 v2.2: BC Fixed** | Distilled Sharp ResNet (stride + mirror + smooth) | 70.86 ± 28.30 | 72.0 | 128 | 0.0% |
| **M3: Dueling Maze** | Dueling Double DQN (25 flood-fill + maze sensors) | 97.69 ± 23.69 | 107.0 | 132 | 0.0% |
| **M2: Spatial DQN** | Double DQN (19 flood-fill sensors) | 103.43 ± 22.57 | 110.0 | 133 | 0.0% |
| **M5: Hybrid PPO** | **Dual-Branch ResNet Vision + 25 Maze MLP (PPO)** | **120.69 ± 33.41** | **141.0** | **141** | **56.5%** |
| **Hamiltonian** | Deterministic full-board cycle (upper bound) | 141.00 ± 0.00 | 141.0 | 141 | 100.0% |

### Key Takeaways
* **Why Pure Vision (M4) stalled around ~71:** Local `3×3` convolutions struggle to verify long, winding graph connectivity (dead-end pockets), leading to early collisions despite 0% starvation.
* **Why Vector-Only DQN (M2/M3) stalled around ~100:** Exact flood-fill prevents early crashes, but without 2D board geometry the snake starves in late-game tail-chasing loops.
* **Why Hybrid PPO (M5) broke through:** Fusing a zero-pooling egocentric ResNet with the 25 flood-fill/maze sensors combines M2/M3's safety floor with M4's global coiling vision, jumping from **0% → 56.5% full-board wins**.

---

## Quick Start (GUI Launcher)

The included `launcher.py` automatically checks your Python version, virtual environment, dependencies, and model weights—providing OS-specific fix commands if anything is missing—before opening the interactive menu.

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python launcher.py
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python launcher.py
```

---

## Direct CLI Commands

```bash
# 8-Model Live Projector Arena (side-by-side race)
python src/showcase.py --mode arena --seed 1000 --fps 28

# 20-Board Generation Evolution Wall (Model 5 progressing Gen 1 -> Best)
python src/showcase.py --mode evolution --seed 1000 --fps 45

# Watch Model 5 individually with live egocentric CNN & sensor panel
python src/play.py --agent hybrid --seed 1000 --fps 30

# Extra algorithmic policies (Dynamic Shortcut Hamiltonian & Compact Sector-Filler)
python src/extra_policies.py --policy shortcut --mode watch --seed 1000 --fps 45
python src/extra_policies.py --policy compact --mode watch --seed 1000 --fps 35

# Run the full 30-test unit suite
pytest -v
```

---

## Project Structure

* `launcher.py` — Pre-flight environment checker & Tkinter GUI launcher
* `src/snake_env.py` — Deterministic 12×12 Snake environment (`basic`, `spatial`, `maze`, and 4-channel grid observations)
* `src/dqn_agent.py` & `src/train.py` — Models 1–3 (Double DQN & Dueling Double DQN)
* `src/ppo_cnn.py`, `src/train_ppo.py`, `src/train_ppo_v2.py` — Model 4 pure-vision PPO & policy distillation experiments
* `src/hybrid_ppo.py` & `src/train_hybrid_ppo.py` — Model 5 Dual-Branch Vision + Maze PPO
* `src/play.py` & `src/showcase.py` — Live Pygame viewers (single-agent brain visualizer, 8-model Arena, 20-board Evolution Wall)
* `src/baselines.py` & `src/extra_policies.py` — Non-ML baselines, Shortcut Hamiltonian, and Compact Sector-Filler
* `src/final_eval.py` — Unified 200-game held-out benchmark & chart generator
* `tests/` — 30 unit tests covering environment mechanics, agents, masking, and checkpointing
* `SPEC.md` — Original locked Phase 1 environment and evaluation specification
