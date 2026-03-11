import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

from src.environment import make_env
from src.dqn_model import DQN

def plot_training_history(checkpoint, game_name, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    episode_rewards = checkpoint.get("episode_rewards", [])
    losses          = checkpoint.get("losses", [])
    final_step      = checkpoint.get("step", "?")

    if not episode_rewards:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"DQN Training History - {game_name}")

    ax = axes[0]
    ax.plot(episode_rewards, alpha=0.25, color="steelblue", linewidth=0.7)
    if len(episode_rewards) >= 10:
        window    = min(100, len(episode_rewards))
        moving    = np.convolve(episode_rewards, np.ones(window) / window, mode="valid")
        ax.plot(range(window - 1, len(episode_rewards)), moving, color="steelblue", linewidth=2.0)
    ax.set_title("Episode Reward")
    ax.grid(alpha=0.3)

    ax = axes[1]
    if losses:
        if len(losses) >= 1000:
            smoothed = np.convolve(losses, np.ones(1000) / 1000, mode="valid")
            ax.plot(smoothed, color="tomato", linewidth=1.5)
            ax.plot(losses, alpha=0.1, color="tomato", linewidth=0.3)
        else:
            ax.plot(losses, color="tomato", linewidth=0.8)
    ax.set_title("Training Loss")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"training_history_{game_name.replace('/', '_')}.png")
    plt.savefig(save_path, dpi=150)
    plt.close()

def evaluate(model_path, game_name, n_episodes, render, plot_history, plot_dir, seed):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    if plot_history:
        plot_training_history(checkpoint, game_name, save_dir=plot_dir)

    render_mode = "human" if render else None
    env         = make_env(game_name, clip_rewards=False, render_mode=render_mode)
    n_actions   = env.action_space.n

    model = DQN(n_actions).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    epsilon = 0.05
    episode_rewards = []

    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset(seed=seed + ep)
        done   = False
        total  = 0.0

        while not done:
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = model.get_action(obs, device)

            obs, reward, terminated, truncated, _ = env.step(action)
            done   = terminated or truncated
            total += reward

        episode_rewards.append(total)
        print(f"Episode {ep} | Reward: {total}")

    env.close()

    os.makedirs(plot_dir, exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.bar(range(1, n_episodes + 1), episode_rewards, color="steelblue", alpha=0.8)
    plt.title(f"DQN Evaluation - {game_name}")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    eval_plot_path = os.path.join(plot_dir, f"eval_{game_name.replace('/', '_')}.png")
    plt.savefig(eval_plot_path, dpi=150)
    plt.close()

    return episode_rewards

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--game", type=str, default="ALE/Pong-v5")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--plot_history", action="store_true")
    parser.add_argument("--plot_dir", type=str, default="plots")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    evaluate(
        model_path   = args.model,
        game_name    = args.game,
        n_episodes   = args.episodes,
        render       = args.render,
        plot_history = args.plot_history,
        plot_dir     = args.plot_dir,
        seed         = args.seed,
    )
