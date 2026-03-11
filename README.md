# Deep Q-Network (DQN) for Atari Game Playing

Implementation of the Deep Q-Network algorithm from:

> Mnih, V. et al. (2015). **Human-level control through deep reinforcement learning.** *Nature*, 518, 529–533.

The agent learns to play Atari games directly from raw pixel input using a convolutional neural network approximating the Q-function, experience replay, and a target network.

---

## Project Structure

```
RL_ROUGH/
├── src/
│   ├── __init__.py         # Package init — exposes make_env, ReplayBuffer, DQN
│   ├── environment.py      # Atari preprocessing wrappers
│   ├── replay_buffer.py    # Experience replay memory
│   └── dqn_model.py        # CNN Q-Network (Nature 2015 architecture)
├── train.py                # Training loop (Algorithm 1, Mnih et al.)
├── evaluate.py             # Model evaluation and visualization
├── requirements.txt        # Python dependencies
├── checkpoints/            # Saved model weights (auto-created during training)
└── plots/                  # Training curves and evaluation plots (auto-created)
```

---

## Setup

```bash
pip install -r requirements.txt
```

> **Note for Windows users:** If `gymnasium[atari]` fails to install, you may need the Microsoft C++ Build Tools from [visualstudio.microsoft.com](https://visualstudio.microsoft.com/visual-cpp-build-tools/).

---

## Quick Sanity Checks

Run these before starting a full training run to confirm everything is installed correctly:

```bash
# Test environment wrappers
python environment.py

# Test model architecture
python dqn_model.py

# Test replay buffer
python replay_buffer.py
```

Expected outputs:
- `environment.py` — prints `Observation shape: (4, 84, 84)`
- `dqn_model.py`   — prints `Q-values shape: (2, 6)` and parameter count
- `replay_buffer.py` — prints sampled batch shapes

---

## Training

### Default run (Pong, 10M steps)
```bash
python train.py --game ALE/Pong-v5 --steps 10000000
```

### Other games
```bash
python train.py --game BreakoutNoFrameskip-v4 --steps 10000000
python train.py --game SpaceInvadersNoFrameskip-v4 --steps 10000000
```

### Shorter training run (for testing, ~30 min on GPU)
```bash
python train.py --game ALE/Pong-v5 --steps 1000000
```

### All arguments

| Argument | Default | Description |
|---|---|---|
| `--game` | `ALE/Pong-v5` | Gymnasium Atari game ID |
| `--steps` | `10000000` | Total environment steps |
| `--checkpoint_dir` | `checkpoints/` | Where to save model `.pth` files |
| `--plot_dir` | `plots/` | Where to save training plots |
| `--seed` | `42` | Random seed |

Training logs are printed every 1,000 steps:
```
      Step | Episode |   Reward |   Avg100 | Epsilon |      Loss
      1000 |       3 |    -21.0 |   -21.00 |  0.9990 |   0.00102  [312 sps]
```
Model checkpoints are saved every 100,000 steps.

---

## Professional Presentation Dashboard

To present the project to a teacher, use the **Dashboard**:
```bash
python demo_dashboard.py --model checkpoints/dqn_ALE_Pong-v5_FINAL.pth
```

This dashboard provides a "Game UI" experience showing:
1.  **Main View**: The game upscaled for visibility.
2.  **AI Vision**: Exactly what the AI sees (the last 4 frames).
3.  **Live Q-Values**: A real-time bar chart showing the AI's "confidence" for every possible action.
4.  **Live Stats**: Total reward and current chosen action.

*Controls: Press **'q'** to quit the dashboard.*

---

## Evaluation

| Argument | Default | Description |
|---|---|---|
| `--model` | *(required)* | Path to saved `.pth` checkpoint |
| `--game` | `ALE/Pong-v5` | Gymnasium game ID |
| `--episodes` | `10` | Number of evaluation episodes |
| `--render` | `False` | Display game window |
| `--plot_history` | `False` | Regenerate training curves from checkpoint |
| `--plot_dir` | `plots/` | Directory for output plots |

---

## Architecture

Exactly as described in Mnih et al. (2015), Table 1:

| Layer | Type | Output Shape | Kernel | Stride |
|---|---|---|---|---|
| Input | — | (4, 84, 84) | — | — |
| Conv1 | Conv2d + ReLU | (32, 20, 20) | 8×8 | 4 |
| Conv2 | Conv2d + ReLU | (64, 9, 9) | 4×4 | 2 |
| Conv3 | Conv2d + ReLU | (64, 7, 7) | 3×3 | 1 |
| FC1 | Linear + ReLU | 512 | — | — |
| Output | Linear | n_actions | — | — |

Total parameters: ~1.69M (for n_actions=6)

---

## Hyperparameters

From Table 1 of Mnih et al. (2015):

| Parameter | Value |
|---|---|
| Replay buffer size | 100,000 (paper: 1M) |
| Batch size | 32 |
| Discount factor γ | 0.99 |
| Learning rate | 0.00025 |
| Optimizer | RMSProp (α=0.95, ε=0.01) |
| ε start | 1.0 |
| ε end | 0.1 |
| ε decay steps | 1,000,000 |
| Target network sync (C) | Every 10,000 steps |
| Training start | 10,000 transitions |

> The replay buffer is set to 100k instead of 1M to allow running on machines with limited RAM. Increase to `1_000_000` in `train.py` for full paper replication.

---

## Experiments (as described in Project Proposal)

After training, run the following to replicate the experiments from the proposal:

**Exp 1** — Baseline reward curve:
```bash
python train.py --game ALE/Pong-v5 --steps 10000000
```

**Exp 2** — Effect of replay buffer size:
Change `REPLAY_BUFFER_CAPACITY` in `train.py` to `10_000`, `50_000`, and `100_000` and compare reward curves.

**Exp 3** — Epsilon decay rate:
Change `EPSILON_DECAY_STEPS` to `500_000` (fast) vs `2_000_000` (slow) and compare.

**Exp 4** — DQN vs Double DQN:
In `compute_loss()` inside `train.py`, replace the max target with Double DQN's decoupled action selection:
```python
# Double DQN (replace the target computation block in compute_loss()):
with torch.no_grad():
    next_actions   = q_network(next_states_t).argmax(dim=1, keepdim=True)
    next_q_values  = target_network(next_states_t).gather(1, next_actions).squeeze(1)
    td_targets     = rewards_t + GAMMA * next_q_values * (1.0 - dones_t)
```

---

## References

- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2013). **Playing Atari with Deep Reinforcement Learning.** *NIPS Deep Learning Workshop.*
- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). **Human-level control through deep reinforcement learning.** *Nature*, 518, 529–533.
- Sutton, R. S., & Barto, A. G. (2018). **Reinforcement Learning: An Introduction** (2nd ed.). MIT Press.
