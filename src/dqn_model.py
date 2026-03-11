import torch
import torch.nn as nn
import numpy as np

class DQN(nn.Module):
    def __init__(self, n_actions: int):
        super(DQN, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() / 255.0
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.uniform_(m.weight, -0.01, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def get_action(self, state: np.ndarray, device: torch.device) -> int:
        state_t = torch.tensor(state, dtype=torch.uint8).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = self.forward(state_t)
        return q_values.argmax(dim=1).item()
