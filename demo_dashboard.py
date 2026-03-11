import os
import argparse
import numpy as np
import torch
import cv2
import time

from src.environment import make_env
from src.dqn_model import DQN

def draw_bar_chart(q_values, action_meanings, width=300, height=300):
    q_min, q_max = q_values.min(), q_values.max()
    if q_max == q_min:
        norm_q = np.zeros_like(q_values)
    else:
        norm_q = (q_values - q_min) / (q_max - q_min + 1e-6)

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    n_actions = len(q_values)
    bar_width = width // n_actions
    max_action = np.argmax(q_values)

    for i in range(n_actions):
        bar_height = int(norm_q[i] * (height - 50))
        color = (0, 255, 0) if i == max_action else (200, 200, 200)
        cv2.rectangle(canvas, (i * bar_width + 5, height - bar_height - 30), ((i + 1) * bar_width - 5, height - 30), color, -1)
        label = action_meanings[i][:5]
        cv2.putText(canvas, label, (i * bar_width + 5, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return canvas

def draw_line_plot(data, width=300, height=150, color=(255, 255, 0), title=""):
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if len(data) < 2:
        cv2.putText(canvas, title, (10, height//2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        return canvas
    
    if len(data) > 500:
        indices = np.linspace(0, len(data)-1, 500, dtype=int)
        data = [data[i] for i in indices]

    d_min, d_max = np.min(data), np.max(data)
    if d_max == d_min:
        norm_data = np.zeros_like(data)
    else:
        norm_data = (np.array(data) - d_min) / (d_max - d_min + 1e-6)
    
    points = []
    for i, val in enumerate(norm_data):
        x = int(i * (width / (max(1, len(norm_data) - 1))))
        y = int(height - (val * (height - 30)) - 15)
        points.append((x, y))
    
    for i in range(len(points) - 1):
        cv2.line(canvas, points[i], points[i+1], color, 1)
    
    cv2.putText(canvas, title, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return canvas

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--game", type=str, default="ALE/Pong-v5")
    parser.add_argument("--render_speed", type=float, default=0.02)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    
    env = make_env(args.game, clip_rewards=False, render_mode="rgb_array")
    n_actions = env.action_space.n
    action_meanings = env.unwrapped.get_action_meanings()

    model = DQN(n_actions).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    obs, _ = env.reset()
    done = False
    total_reward = 0
    step_count = 0

    while not done:
        raw_frame = env.unwrapped.render()
        raw_frame = cv2.cvtColor(raw_frame, cv2.COLOR_RGB2BGR)
        raw_frame = cv2.resize(raw_frame, (400, 500))

        state_t = torch.tensor(obs, dtype=torch.uint8).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = model(state_t).cpu().numpy()[0]
        
        action = np.argmax(q_values)
        
        vision_frames = []
        for i in range(4):
            v_frame = obs[i]
            v_frame = cv2.applyColorMap(v_frame, cv2.COLORMAP_VIRIDIS)
            v_frame = cv2.resize(v_frame, (100, 100))
            vision_frames.append(v_frame)
        
        ai_vision = np.hstack(vision_frames)
        q_chart = draw_bar_chart(q_values, action_meanings, width=ai_vision.shape[1], height=200)

        reward_history = checkpoint.get("episode_rewards", [])
        loss_history   = checkpoint.get("losses", [])
        
        rew_plot = draw_line_plot(reward_history, width=ai_vision.shape[1], height=100, color=(0, 255, 255), title="Reward Curve")
        loss_plot = draw_line_plot(loss_history, width=ai_vision.shape[1], height=100, color=(0, 0, 255), title="Loss Curve")

        right_panel = np.zeros((raw_frame.shape[0], ai_vision.shape[1], 3), dtype=np.uint8)
        right_panel[0:100, :] = ai_vision
        right_panel[120:220, :] = rew_plot
        right_panel[230:330, :] = loss_plot
        right_panel[340:480, :] = cv2.resize(q_chart, (ai_vision.shape[1], 140))

        overlay = raw_frame.copy()
        cv2.rectangle(overlay, (5, 5), (200, 80), (0, 0, 0), -1)
        raw_frame = cv2.addWeighted(overlay, 0.6, raw_frame, 0.4, 0)
        
        cv2.putText(raw_frame, f"Reward: {total_reward:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(raw_frame, f"Step: {step_count}", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(raw_frame, f"Action: {action_meanings[action]}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        dashboard = np.hstack((raw_frame, right_panel))
        cv2.imshow("Dashboard", dashboard)
        
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward
        step_count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        time.sleep(args.render_speed)

    cv2.destroyAllWindows()
    env.close()

if __name__ == "__main__":
    main()
