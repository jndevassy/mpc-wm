# td_mpc: Design and Current Behavior

This document specifies the **td_mpc** variant (TD-MPC2-inspired variant) as currently implemented in this repository.

For the baseline latent-space MPC variant, see `docs/LATENT_MPC_DESIGN.md`.

---

## 1. Purpose and Scope

The `td_mpc` variant extends the latent MPC stack with:

- learned reward prediction
- learned value prediction
- learned policy logits
- discrete MPPI-style action-sequence optimization

The implementation keeps the same core substrate as `latent_mpc`:

- frozen V-JEPA2 perception
- latent dynamics model over discrete Habitat actions
- offline trajectory training from Habitat3 episodes
- optional episodic memory auxiliary planning term

Current non-goals:

- exact reproduction of the full TD-MPC2 paper stack
- online RL data collection loop
- continuous-action control

---

## 2. System Architecture

```
Observation x_t
  -> Frozen V-JEPA2 Encoder + AttentionPool
  -> Latent state z_t

z_t, z_goal
  -> Extended DynamicsHead
     - delta head:      Δz
     - reward head:     R̂
     - value head:      V̂
     - policy head:     π logits

  -> TDMPCPlanner (discrete MPPI-style)
     - initialize per-step logits from policy prior
     - sample action sequences from categorical logits
     - rollout dynamics and score with reward + terminal value
     - optional memory auxiliary cost
     - soft weighting update of logits

  -> execute first action
```

---

## 3. Shared Components with `latent_mpc`

The TD variant uses the same perception/data/memory modules:

- `src/perception/encoder.py`
- `src/perception/goal_encoder.py`
- `src/perception/transforms.py`
- `src/data/hab3_loader.py`
- `src/memory/memory_bank.py`
- `src/memory/embedding.py`

Action space remains the same discrete set:

- `0: MOVE_FORWARD`
- `1: TURN_LEFT`
- `2: TURN_RIGHT`
- `3: STOP`

---

## 4. Extended Dynamics Model (`src/dynamics/model.py`)

The original dynamics backbone remains:

```
(z_t, a_t) -> Δz_t
ẑ_{t+1} = z_t + Δz_t
```

Additions in the TD variant:

- `goal_projection`: optional additive goal bias in token space
- `reward_head`: scalar reward prediction
- `value_head`: scalar value prediction
- `policy_head`: action logits prediction

New methods:

- `predict_reward(z_t, a_t, z_goal=None) -> (B,)`
- `predict_value(z_t, z_goal=None) -> (B,)`
- `predict_policy(z_t, z_goal=None) -> (B, A)`
- `forward_all(z_t, a_t, z_goal=None) -> (delta, reward, value, logits)`

Backward compatibility is preserved:

- `forward`, `predict_next`, and `rollout` still work for baseline dynamics usage
- passing `z_goal=None` preserves goal-agnostic behavior

---

## 5. td_mpc Losses (`src/dynamics/loss.py`)

`MultiStepLoss` remains available for `latent_mpc`.

`TDMPCLoss` is added for `td_mpc` with four terms:

1. Dynamics multi-step loss
2. Reward regression loss
3. TD value loss
4. Policy imitation (cross-entropy on offline actions)

Total objective:

```
L = λ_dyn * L_dyn + λ_reward * L_reward + λ_value * L_value + λ_policy * L_policy
```

Current defaults in code:

- `λ_dyn = 1.0`
- `λ_reward = 0.5`
- `λ_value = 0.5`
- `λ_policy = 0.1`

---

## 6. Dataset Outputs (`src/data/latent_dataset.py`)

Dataset samples now include rewards:

```python
{
  "z": (K+1, D),
  "a": (K,),
  "r": (K,),
  "episode_id": str,
}
```

Current reward scheme is sparse terminal shaping:

- `+1` on final step of a terminal successful segment
- `-1` on final step of a terminal failed segment
- `0` otherwise

This is the currently implemented behavior for offline `td_mpc` training.

---

## 7. Training Modes (`src/training/train_dynamics.py`)

Two training paths are implemented:

- `train_dynamics(...)` for `latent_mpc`
- `train_tdmpc(...)` for `td_mpc`

`train_tdmpc(...)` behavior:

- builds `DynamicsHead` with td_mpc heads
- maintains an EMA target model (`tau`) for value bootstrapping
- unrolls transitions over horizon and computes joint td_mpc loss
- logs loss components (total/dynamics/reward/value/policy)
- writes checkpoints tagged with `training_mode: "td_mpc"`

CLI mode switch:

- `--mode latent_mpc`
- `--mode td_mpc`

TD-specific args:

- `--gamma`
- `--tau`

---

## 8. td_mpc Planner (`src/planning/td_mpc_planner.py`)

`TDMPCPlanner` implements a discrete MPPI-style loop:

1. initialize per-step action logits from `predict_policy`
2. sample `N` sequences from categorical logits
3. evaluate each sequence with rollout return:
   - `Σ γ^k * R̂_k + γ^H * V̂_H`
4. convert to minimization cost (`cost = -return`)
5. optionally add `beta * memory_cost(...)`
6. compute soft weights and update logits with momentum
7. execute `argmax` action from first-step logits

Notes:

- planner keeps `alpha` in `plan(...)` for signature compatibility with `MPCPlanner`
- `alpha` is not used in the TD objective
- `beta` controls optional memory auxiliary influence

---

## 9. Planner Factory and Runtime Switching

`src/planning/__init__.py` exports:

- `MPCPlanner`
- `TDMPCPlanner`
- `build_planner(planner_type, dynamics_model, **kwargs)`

Supported planner types:

- `latent_mpc`
- `td_mpc`

This keeps caller code stable while switching variants by config.

---

## 10. Configuration

`configs/mpc_config.yaml`:

- `planner.type: latent_mpc | td_mpc`
- shared params (`horizon`, `num_samples`, `device`)
- td block (`temperature`, `num_iterations`, `momentum`, `discount`)

`configs/training_config.yaml`:

- `training.mode: latent_mpc | td_mpc`
- `training.gamma`
- `training.tau`

---

## 11. Current Behavior Summary

Implemented and active:

- TD heads on `DynamicsHead`
- `TDMPCLoss`
- reward field in dataset output
- `train_tdmpc(...)` with EMA target updates
- `TDMPCPlanner` discrete MPPI-style planning
- planner factory runtime switching

Intentionally lightweight aspects:

- sparse terminal reward shaping
- policy supervision via behavior-cloning cross-entropy
- `src/evaluation/eval_control.py` remains scaffold-level

---

## 12. Relationship to `latent_mpc`

Both variants are first-class:

- `latent_mpc`: hand-crafted objective + random/CEM search
- `td_mpc`: learned objective + policy-prior MPPI refinement

Use `latent_mpc` for simpler, dynamics-first experimentation.
Use `td_mpc` when learned reward/value shaping and policy-guided planning are needed.
