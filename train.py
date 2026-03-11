import os
import argparse
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from src.environment import make_env
from src.replay_buffer import ReplayBuffer
from src.dqn_model import DQN

REPLAY_BUFFER_CAPACITY = 10_000
BATCH_SIZE             = 32
GAMMA                  = 0.99
LEARNING_RATE          = 0.00025
EPSILON_START          = 1.0
EPSILON_END            = 0.1
EPSILON_DECAY_STEPS    = 100_000
TARGET_UPDATE_FREQ     = 10_000
TRAINING_START         = 10_000
CHECKPOINT_FREQ        = 100_000
LOG_FREQ               = 1_000
GRAD_CLIP              = 10.0

def get_epsilon(step):
    if step >= EPSILON_DECAY_STEPS:
        return EPSILON_END
    slope = (EPSILON_END - EPSILON_START) / EPSILON_DECAY_STEPS
    return EPSILON_START + slope * step

def select_action(state, q_network, epsilon, n_actions, device):
    if random.random() < epsilon:
        return random.randrange(n_actions)
    state_t = torch.tensor(state, dtype=torch.uint8).unsqueeze(0).to(device)
    with torch.no_grad():
        q_values = q_network(state_t)
    return q_values.argmax(dim=1).item()

def compute_loss(batch, q_network, target_network, device):
    states, actions, rewards, next_states, dones = batch

    states_t      = torch.tensor(states,      dtype=torch.uint8).to(device)
    actions_t     = torch.tensor(actions,     dtype=torch.int64).to(device)
    rewards_t     = torch.tensor(rewards,     dtype=torch.float32).to(device)
    next_states_t = torch.tensor(next_states, dtype=torch.uint8).to(device)
    dones_t       = torch.tensor(dones,       dtype=torch.float32).to(device)

    q_values = q_network(states_t)
    q_values = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_values  = target_network(next_states_t)
        max_next_q     = next_q_values.max(dim=1)[0]
        td_targets     = rewards_t + GAMMA * max_next_q * (1.0 - dones_t)

    loss = nn.SmoothL1Loss()(q_values, td_targets)
    return loss

def save_plots(episode_rewards, losses, game_name, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    if len(episode_rewards) >= 10:
        window = min(100, len(episode_rewards))
        moving_avg = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
        plt.plot(moving_avg, color="steelblue", linewidth=1.5)
    plt.plot(episode_rewards, alpha=0.2, color="gray", linewidth=0.5)
    plt.title(f"Episode Reward - {game_name}")
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(losses, color="tomato", linewidth=0.5, alpha=0.7)
    plt.title("Training Loss")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, f"training_curves_{game_name.split('/')[-1]}.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()

def train(game_name, total_steps, checkpoint_dir, plot_dir, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    env = make_env(game_name, clip_rewards=True)
    n_actions = env.action_space.n

    q_network      = DQN(n_actions).to(device)
    target_network = DQN(n_actions).to(device)
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()

    optimizer = optim.RMSprop(
        q_network.parameters(),
        lr=LEARNING_RATE,
        alpha=0.95,
        eps=0.01,
        momentum=0.0
    )

    replay_buffer = ReplayBuffer(capacity=REPLAY_BUFFER_CAPACITY)

    os.makedirs(checkpoint_dir, exist_ok=True)
    episode_rewards = []
    losses          = []
    episode_reward  = 0
    episode_count   = 0
    start_time      = time.time()

    state, _ = env.reset(seed=seed)

    for step in range(1, total_steps + 1):
        epsilon = get_epsilon(step)
        action = select_action(state, q_network, epsilon, n_actions, device)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        episode_reward += reward

        replay_buffer.push(state, action, reward, next_state, done)
        state = next_state

        if done:
            episode_rewards.append(episode_reward)
            episode_count  += 1
            episode_reward  = 0
            state, _        = env.reset()

        if len(replay_buffer) >= TRAINING_START:
            batch = replay_buffer.sample(BATCH_SIZE)
            loss  = compute_loss(batch, q_network, target_network, device)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_network.parameters(), GRAD_CLIP)
            optimizer.step()
            losses.append(loss.item())

        if step % TARGET_UPDATE_FREQ == 0:
            target_network.load_state_dict(q_network.state_dict())

        if step % LOG_FREQ == 0 and len(episode_rewards) > 0:
            avg100 = np.mean(episode_rewards[-100:])
            recent_loss = np.mean(losses[-100:]) if losses else float("nan")
            elapsed = time.time() - start_time
            sps = step / elapsed
            print(f"Step: {step} | Episode: {episode_count} | Reward: {episode_rewards[-1]:.1f} | Avg100: {avg100:.2f} | Epsilon: {epsilon:.4f} | Loss: {recent_loss:.5f} | SPS: {sps:.0f}")

        if step % CHECKPOINT_FREQ == 0:
            model_path = os.path.join(checkpoint_dir, f"dqn_{game_name.replace('/', '_')}_step{step:08d}.pth")
            torch.save({
                "step": step,
                "model_state_dict": q_network.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "episode_rewards": episode_rewards,
                "losses": losses,
            }, model_path)
            save_plots(episode_rewards, losses, game_name, plot_dir)

    final_path = os.path.join(checkpoint_dir, f"dqn_{game_name.replace('/', '_')}_FINAL.pth")
    torch.save({
        "step": total_steps,
        "model_state_dict": q_network.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "episode_rewards": episode_rewards,
        "losses": losses,
    }, final_path)
    save_plots(episode_rewards, losses, game_name, plot_dir)
    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", type=str, default="ALE/Pong-v5")
    parser.add_argument("--steps", type=int, default=10_000_000)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--plot_dir", type=str, default="plots")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        game_name      = args.game,
        total_steps    = args.steps,
        checkpoint_dir = args.checkpoint_dir,
        plot_dir       = args.plot_dir,
        seed           = args.seed,
    )
