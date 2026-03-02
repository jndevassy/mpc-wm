# Latent-Space MPC for Semantic Navigation

A goal-directed MPC system that plans in the latent space of a frozen V-JEPA2 encoder. The repository supports two implemented planner variants over the same perception/world-model stack: `latent_mpc` and `td_mpc` (TD-MPC2-inspired variant).

## Planner Variants

| Variant | Planner | Objective | Action Selection |
|---|---|---|---|
| `latent_mpc` | Random sampling / CEM (`MPCPlanner`) | Hand-crafted goal distance + memory cost | Hard argmin over sampled sequences |
| `td_mpc` | Discrete MPPI-style (`TDMPCPlanner`) | Learned reward + terminal value (+ optional memory auxiliary) | Soft-weighted logits update, execute argmax at t=0 |

Both variants share:

- frozen V-JEPA2 + AttentionPool perception
- same discrete Habitat action space
- same latent dynamics backbone
- same data and memory modules

## Current Design Choices

- **Frozen perception:** V-JEPA2 is never fine-tuned.
- **Shared dynamics backbone:** tiny Transformer delta model is the core for both variants.
- **TD extension is additive:** `DynamicsHead` now includes reward/value/policy heads; legacy dynamics APIs still work.
- **Config-driven switching:** choose planner/training mode with `latent_mpc` vs `td_mpc`.
- **Discrete planning:** both planners operate in discrete Habitat action space (`MOVE_FORWARD`, `TURN_LEFT`, `TURN_RIGHT`, `STOP`).
- **Current TD reward shaping:** sparse terminal reward targets from episode outcomes.

## Architecture (High-Level)

```
Observation x_t -> Frozen V-JEPA2 -> z_t
                           |
                       DynamicsHead
             (delta; plus reward/value/policy heads)
                           |
                    Planner variant
            - latent_mpc: random/CEM + hand-crafted cost
            - td_mpc: MPPI-style + learned reward/value
                           |
                      execute action
```

## Project Layout

```
mpc-wm/
├── src/
│   ├── perception/          # V-JEPA2 encoder, AttentionPool, goal encoder
│   ├── dynamics/            # DynamicsHead, MultiStepLoss, TDMPCLoss
│   ├── memory/              # Episodic memory bank + embedding
│   ├── planning/            # MPCPlanner, TDMPCPlanner, planner factory
│   ├── data/                # Habitat3 loader + latent trajectory dataset
│   ├── training/            # train_dynamics + train_tdmpc
│   └── evaluation/          # Rollout/control evaluation scaffolding
├── configs/
│   ├── dynamics_config.yaml
│   ├── mpc_config.yaml
│   └── training_config.yaml
├── docs/
│   ├── LATENT_MPC_DESIGN.md
│   └── TD_MPC2_DESIGN.md
└── vjepa2/
```

## Quick Start

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) (Optional) pre-encode episodes

```bash
python scripts/encode_episodes.py --split train --output_path data/latent_episodes.h5
```

### 3) Train `latent_mpc` dynamics path

```bash
python -m src.training.train_dynamics \
  --mode latent_mpc \
  --num_epochs 10 \
  --batch_size 32 \
  --learning_rate 1e-4 \
  --save_dir checkpoints
```

### 4) Train `td_mpc` path

```bash
python -m src.training.train_dynamics \
  --mode td_mpc \
  --num_epochs 10 \
  --batch_size 32 \
  --learning_rate 1e-4 \
  --gamma 0.99 \
  --tau 0.005 \
  --save_dir checkpoints
```

### 5) Build planner by variant

```python
from src.planning import build_planner

planner = build_planner(
    planner_type="td_mpc",   # or "latent_mpc"
    dynamics_model=dynamics_model,
    horizon=5,
    num_samples=100,
)
```

## Configuration

- `configs/mpc_config.yaml`
  - `planner.type: latent_mpc | td_mpc`
  - `td_mpc` block: `temperature`, `num_iterations`, `momentum`, `discount`
- `configs/training_config.yaml`
  - `training.mode: latent_mpc | td_mpc`
  - `training.gamma`, `training.tau`
- `configs/dynamics_config.yaml`
  - shared model/training hyperparameters

## Documentation

- [Latent MPC Design](docs/LATENT_MPC_DESIGN.md): current spec for `latent_mpc`.
- [TD-MPC2 Design](docs/TD_MPC2_DESIGN.md): current spec for the `td_mpc` variant.

## License

See `LICENSE`.
