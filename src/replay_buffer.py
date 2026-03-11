import random
import numpy as np
from collections import deque

class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.array(state,      dtype=np.uint8),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.uint8),
            bool(done)
        ))

    def sample(self, batch_size: int):
        assert len(self.buffer) >= batch_size
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states,      dtype=np.uint8),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.uint8),
            np.array(dones,       dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)

    def __repr__(self):
        return f"ReplayBuffer(size={len(self.buffer)}, capacity={self.buffer.maxlen})"
