# Latent MPC: Design and Implementation

This document specifies the **latent_mpc** planning variant -- the foundational system that uses frozen V-JEPA2 perception, a learned latent dynamics model, and sampling-based MPC with hand-crafted goal and memory costs.

For the **td_mpc** variant, see [TD_MPC2_DESIGN.md](TD_MPC2_DESIGN.md).

---

## 1. Purpose and Scope

A **goal-directed, experience-aware, latent-space Model Predictive Control (MPC) system** using a frozen self-supervised visual world model (V-JEPA2) and a trainable action-conditioned latent dynamics model.

The system is designed to:

- Learn world dynamics in latent space, independent of task goals
- Support open-loop imagination and closed-loop control
- Solve semantic navigation and search tasks ("find the exit", "find the laptop")
- Be trainable from offline trajectories (Habitat3 episodes)
- Be evaluable on open-loop world prediction benchmarks

Non-goals:

- End-to-end RL policy learning (see `td_mpc` variant for learned policy)
- Online simulator interaction during training

---

## 2. Core Design Principles

1. **Frozen perception** -- visual representation learning is decoupled from control
2. **Goal-agnostic dynamics** -- the world model predicts what *will* happen, not what *should* happen
3. **Goals live in the cost** -- objectives influence planning, not physics
4. **Closed-loop execution** -- replan after every real observation
5. **Multi-step predictive training** -- dynamics must remain stable under self-rollout

---

## 3. System Architecture

```
Observation x_t
   │
   ▼
Frozen V-JEPA2 Encoder (AttentionPool)
   │
   ▼
Latent State z_t ∈ R^D
   │
   ├──────────────────────────────────┐
   ▼                                  ▼
MPC Planner                    Goal Encoder
├─ Sample N action sequences   ├─ Text → CLIP → Linear(512, D)
├─ Rollout dynamics            ├─ Image → V-JEPA2 → z_g
├─ Evaluate cost               └─ Category → Embedding → Linear(cat_dim, D)
│  C = α·‖ẑ_H - z_g‖                │
│    + β·D_memory(ẑ_H, E)            │
├─ Select best (argmin)               │
   │                                  │
   ▼                                  │
Execute first action a_t              │
   │                                  │
   ▼                                  │
Environment ──────────────────────────┘
   (next observation)
```

---

## 4. Perception Module

### 4.1 V-JEPA2 Encoder (`src/perception/encoder.py`)

- **Model:** Frozen V-JEPA2 (ViT-Giant by default, D=1408)
- **Input:** RGB frame or short video clip
- **Pipeline:** Frame → V-JEPA2 → patch tokens `(B, N_patches, D)` → AttentionPool → `z_t ∈ R^D`
- **AttentionPool:** `AttentivePooler` with learned query tokens and cross-attention. More expressive than mean pooling -- can focus on semantically important spatial regions.
- **Frozen:** All parameters have `requires_grad=False`. No gradient updates during training.

Available model variants:

| Model | Embed Dim (D) | Input Size |
|---|---|---|
| `vit_large` | 1024 | 256 |
| `vit_huge` | 1280 | 256 |
| `vit_giant` | 1408 | 256 |
| `vit_giant_384` | 1408 | 384 |

V-JEPA2 weights: https://huggingface.co/collections/facebook/v-jepa-2
Git repo cloned locally under `vjepa2/`.

### 4.2 Preprocessing (`src/perception/transforms.py`)

- ImageNet normalization (mean/std)
- Resize and center crop to encoder input size
- Matches V-JEPA2 preprocessing requirements (see `vjepa2/notebooks/vjepa2_demo.py`)

### 4.3 Goal Encoder (`src/perception/goal_encoder.py`)

All goal modalities are projected to V-JEPA2 latent dimension D so that `D_goal(ẑ, z_g)` is a meaningful distance.

| Modality | Encoder | Projection |
|---|---|---|
| Text ("find the laptop") | CLIP (frozen, ViT-B/32) | `Linear(512, D)` learned |
| Image (reference photo) | V-JEPA2 + AttentionPool | Identity or `Linear(D, D)` refinement |
| Category (object class ID) | `Embedding(vocab_size, cat_dim)` | `Linear(cat_dim, D)` learned |

Goal embeddings are **never** fed into the dynamics model. Goals affect planning exclusively through the cost function.

---

## 5. Action Space

Matches the discrete actions defined in Habitat3 (`ai-habitat/hab3_episodes`):

| Index | Action |
|---|---|
| 0 | MOVE_FORWARD |
| 1 | TURN_LEFT |
| 2 | TURN_RIGHT |
| 3 | STOP |

Actions are encoded via a **learned embedding table**: `nn.Embedding(4, model_dim)`. Embeddings are trained end-to-end with the dynamics model, allowing it to learn semantic relationships between actions.

---

## 6. Dynamics Head (`src/dynamics/model.py`)

### 6.1 Architecture

A tiny Transformer that predicts latent state deltas:

```
(z_t, a_t) → Δz_t    where ẑ_{t+1} = z_t + Δz_t
```

| Component | Specification |
|---|---|
| State token | `Linear(D, 256)` projection of z_t → `(B, 1, 256)` |
| Action token | `Embedding(4, 256)` lookup → `(B, 1, 256)` |
| Transformer | 2 layers, 4 heads, 256-dim model, 512-dim FFN, GELU, dropout 0.1 |
| Output head | `Linear(256, D)` → `Δz_t` with LayerNorm |

The transformer processes both tokens jointly. The state token output is read by the output head to predict Δz.

### 6.2 Key Methods

- `forward(z_t, a_t) → Δz_t` -- raw delta prediction
- `predict_next(z_t, a_t) → ẑ_{t+1}` -- residual connection: `z_t + Δz_t`
- `rollout(z_init, actions, horizon) → (B, H+1, D)` -- multi-step unrolling, feeding predictions back in (no teacher forcing)

---

## 7. Multi-Step Predictive Training

### 7.1 Loss Function (`src/dynamics/loss.py`)

```
L = Σ_{k=1}^{K} w_k · ‖ẑ_{t+k} - z_{t+k}‖²

w_k = exp(-λ · (k-1))
```

- `K = 5` (prediction horizon, configurable)
- `λ = 0.5` (decay rate -- short horizons dominate, long horizons regularize)
- No teacher forcing beyond step 1: all predictions beyond k=1 consume model-generated latents
- Gradients propagate through the full unrolled computation graph

### 7.2 Training Procedure (`src/training/train_dynamics.py`)

```
for batch in dataloader:
    z_gt = batch["z"]       # (B, K+1, D)
    a    = batch["a"]       # (B, K)

    z_pred = z_gt[:, 0]     # initial state
    z_pred_list = [z_pred]

    for k in range(K):
        z_pred = dynamics.predict_next(z_pred, a[:, k])
        z_pred_list.append(z_pred)

    z_pred = stack(z_pred_list)   # (B, K+1, D)
    loss = MultiStepLoss(z_pred, z_gt)

    loss.backward()
    clip_grad_norm_(params, 1.0)
    optimizer.step()
```

- Optimizer: AdamW, lr=1e-4, weight_decay=1e-6
- Scheduler: Cosine annealing
- Gradient clipping: max_norm=1.0

---

## 8. Data Pipeline

### 8.1 Habitat3 Episode Loader (`src/data/hab3_loader.py`)

- Source: `ai-habitat/hab3_episodes` (Hugging Face)
- Extracts observations (RGB frames), actions (string → index), episode IDs, outcomes
- Action mapping: string labels to discrete indices {0, 1, 2, 3}

### 8.2 Latent Trajectory Dataset (`src/data/latent_dataset.py`)

- Generates sequences `(z_t, a_t, z_{t+1}, ..., z_{t+K})` for K-step prediction training
- Supports pre-encoding (encode all frames once, faster training) or on-the-fly encoding
- Configurable sequence length K=5 and stride
- Returns: `{"z": (K+1, D), "a": (K,), "episode_id": str}`

### 8.3 Pre-encoding Script (`scripts/encode_episodes.py`)

Batch-encodes all episodes with frozen V-JEPA2 and saves latent trajectories to disk. Recommended for faster training iteration.

---

## 9. Episodic Memory Module

### 9.1 Memory Bank (`src/memory/memory_bank.py`)

Each memory entry stores:

```
(z_m, outcome, metadata)
```

- `z_m`: latent state (D-dimensional)
- `outcome`: "success", "failure", or numeric reward
- `metadata`: episode ID, timestamp, etc.

Methods:
- `add_entry(z, outcome, metadata)` -- stores a new memory
- `get_success_embeddings()` → `(M_success, D)` array
- `get_failure_embeddings()` → `(M_fail, D)` array
- Optional FAISS indexing for efficient similarity search
- Optional max_size with FIFO eviction

### 9.2 Memory Embedding (`src/memory/embedding.py`)

Transform function `e_m = g(z_m)` with modes:

- **Identity** (default): `e_m = z_m`
- **MLP**: `e_m = MLP(z_m)` -- learns which aspects of state matter for memory matching
- **Projection**: `e_m = Linear(z_m)` -- dimensionality reduction

---

## 10. MPC Planner

### 10.1 Planning Loop (`src/planning/mpc.py`)

At each timestep t:

1. Observe `x_t`, encode to `z_t = VJEPA2Encoder(x_t)`
2. Encode goal: `z_g = GoalEncoder("find the laptop")`
3. Sample N=100 action sequences of length H=5
4. Roll out dynamics for each sequence: `ẑ_{t+1}, ..., ẑ_{t+H}`
5. Compute cost on the final predicted state `ẑ_{t+H}`
6. Select best sequence (minimum cost), execute first action only
7. Replan from next observation (closed-loop)

### 10.2 Cost Function (`src/planning/cost.py`)

```
C = α · D_goal(ẑ_{t+H}, z_g) + β · D_memory(ẑ_{t+H}, E)
```

**Goal cost:**

```
D_goal = ‖ẑ_{t+H} - z_g‖₂
```

L2 distance in latent space between predicted final state and goal embedding.

**Memory cost (three modes):**

| Mode | Formula | Use case |
|---|---|---|
| Attractive | `min_j ‖ẑ_H - e_success[j]‖₂` | Success regions are reliable, static environment |
| Repulsive | `-min_j ‖ẑ_H - e_fail[j]‖₂` | Hazards repeat, exploration is dangerous |
| Combined | `α · D_attract - β · D_repel` | General-purpose navigation |

Memory cost is computed only on the final predicted state (not intermediate states) for efficiency.

**Action regularization:** Skipped (γ=0) for discrete actions. Goal and memory costs are sufficient for navigation tasks.

### 10.3 Sampling Strategies

**Random sampling** (`plan()`): Uniform random over the 4 discrete actions at each timestep. Simple, no hyperparameters beyond N and H.

**CEM** (`plan_with_cem()`): Iteratively refines a categorical distribution over actions:
1. Start with uniform distribution over actions at each timestep
2. Sample N sequences from current distribution
3. Evaluate costs, select top-k sequences
4. Update distribution toward top-k with momentum (0.9/0.1 blend)
5. Repeat for `cem_steps` iterations
6. Final action: argmax of refined distribution at step 0

### 10.4 Action Selection

Hard argmin -- the single lowest-cost sequence is selected and its first action is executed. All other sequences are discarded.

---

## 11. Evaluation

### 11.1 Open-Loop Prediction (`src/evaluation/eval_rollout.py`)

Benchmarks world model prediction quality without closed-loop control.

Metrics:
- Latent MSE by horizon (1-step, 2-step, ..., K-step)
- Rollout stability: norm growth over unrolled steps
- Action sensitivity: effect of different actions on predictions

### 11.2 Closed-Loop Control (`src/evaluation/eval_control.py`)

Evaluates the full MPC pipeline on navigation tasks.

Metrics:
- Task success rate
- Path efficiency (path length / optimal length)
- Replanning stability (action variance across replanning steps)

---

## 12. Configuration

### `configs/dynamics_config.yaml`

Model architecture, training hyperparameters, data settings (sequence length, stride, pre-encoding).

### `configs/mpc_config.yaml`

Planner settings (horizon, num_samples), cost weights (alpha, beta, memory_mode), CEM settings.

### `configs/training_config.yaml`

Perception model selection, goal encoder settings, memory configuration, evaluation settings.

---

## 13. Design Decisions

### Frozen perception vs. learned encoder

V-JEPA2 is frozen. The dynamics model operates in V-JEPA2's latent space without fine-tuning it. This decouples representation learning from control, prevents catastrophic forgetting of visual features, and allows the same pre-encoded dataset to be used across experiments.

### AttentionPool vs. mean pooling

AttentionPool uses learned query tokens with cross-attention to aggregate patch tokens. It can focus on semantically important spatial regions (e.g., objects relevant to navigation) rather than treating all patches equally.

### Learned action embeddings vs. one-hot

A learned `nn.Embedding(4, 256)` table allows the model to discover semantic relationships between actions (e.g., TURN_LEFT and TURN_RIGHT are related). One-hot encoding treats all actions as equally dissimilar.

### Delta prediction (residual connection)

The dynamics model predicts `Δz_t` rather than `ẑ_{t+1}` directly. The identity shortcut `ẑ_{t+1} = z_t + Δz_t` means the model only needs to learn the *change* caused by an action, which is typically small relative to the full state. This improves training stability and reduces latent drift during multi-step rollouts.

### Goal-agnostic dynamics

The dynamics model has no knowledge of the current goal. It predicts how the world evolves under any action, regardless of task. Goals only affect which action sequence the planner selects via the cost function. This means one trained dynamics model serves all tasks.

### Memory cost on terminal state only

Memory cost is evaluated on `ẑ_{t+H}` rather than intermediate states. This is simpler (one distance computation per rollout), focuses on where the trajectory ends up rather than the path taken, and avoids issues with memory cost dominating intermediate planning steps.

### Action regularization skipped

For discrete actions with 4 choices, penalizing action magnitude is meaningless (action indices 0-3 have no inherent scale). If smoother trajectories are needed, a future extension could penalize action *changes*: `Σ ‖a_{t+1} - a_t‖²`.

### Goal projection to common space

All goal modalities (text, image, category) are projected to V-JEPA2's D-dimensional latent space. This ensures `D_goal(ẑ, z_g)` is a meaningful L2 distance regardless of goal modality. The alternative -- separate dynamics models per modality -- is more complex with no clear benefit.

---

## 14. Failure Modes and Diagnostics

### World model failures

| Failure | Symptom | Diagnostic |
|---|---|---|
| Latent drift | Norm of ẑ grows with rollout length | Plot ‖ẑ_k‖ vs k |
| Mode collapse | Predictions converge to a constant vector | Check variance of ẑ across different action sequences |
| Action blindness | Changing a_t has negligible effect on ẑ_{t+1} | Action sensitivity test: vary a_t, measure ‖Δẑ‖ |

### MPC failures

| Failure | Symptom | Diagnostic |
|---|---|---|
| Oscillatory actions | Agent alternates between TURN_LEFT and TURN_RIGHT | Visualize action sequence over time |
| Memory overfitting | Agent ignores goal, follows memory | Ablate: set β=0, check if behavior improves |
| Myopic behavior | Agent reaches local minimum, ignores distant goal | Increase horizon H or add memory attraction |

### Training failures

| Failure | Symptom | Mitigation |
|---|---|---|
| Divergence | Loss explodes during multi-step training | Reduce K, increase λ, lower learning rate |
| Vanishing gradients | Loss plateaus, long-horizon predictions don't improve | Reduce λ (give more weight to long horizons) |

---

## 15. Implementation Roadmap

1. Encode Habitat3 episodes → latent dataset
2. Train dynamics head with multi-step loss
3. Validate open-loop rollouts (MSE, stability, action sensitivity)
4. Integrate MPC planner with goal cost
5. Add episodic memory and memory cost
6. Evaluate closed-loop control on navigation tasks
7. Iterate on cost weights and planning parameters
