import random
from collections import deque

import torch


class ReplayBuffer:
    def __init__(self, batch_size, max_size=100000, device=None):
        self.replay_buffer = deque(maxlen=max_size)
        self.batch_size = batch_size
        self.device = device if device is not None else torch.device("cpu")

    def __len__(self):
        return len(self.replay_buffer)

    def sample(self):
        samples = random.sample(self.replay_buffer, k=self.batch_size)

        states = torch.stack([s[0] for s in samples]).float().to(self.device)
        actions = torch.stack([s[1] for s in samples]).float().to(self.device)
        rewards = torch.tensor([s[2] for s in samples], dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.stack([s[3] for s in samples]).float().to(self.device)
        dones = torch.tensor([s[4] for s in samples], dtype=torch.float32, device=self.device).unsqueeze(1)
        return states, actions, rewards, next_states, dones

    def add(self, sars):
        state, action, reward, next_state, done = sars
        self.replay_buffer.append(
            (
                state.detach().cpu().float(),
                action.detach().cpu().float(),
                float(reward),
                next_state.detach().cpu().float(),
                float(done),
            )
        )
