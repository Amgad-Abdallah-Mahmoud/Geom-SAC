"""Experience replay buffer for off-policy Multi-Discrete Soft Actor-Critic."""

import random
from collections import deque

import torch


class ReplayBuffer:
    """Fixed-capacity FIFO replay buffer storing encoded MDP transitions.

    Each stored transition is a detached CPU tuple ``(state, action, reward,
    next_state, done)``, where ``state`` and ``next_state`` are graph embeddings
    and ``action`` is the concatenated one-hot vector of the executed
    multi-discrete action.
    """

    def __init__(self, batch_size, max_size=100000, device=None):
        """Initialize the replay buffer.

        Args:
            batch_size (int): Number of transitions returned per mini-batch sample.
            max_size (int): Maximum buffer capacity (Table 2 of Geom-SAC: 100,000).
            device (torch.device | None): Target device for sampled batch tensors.
        """
        self.replay_buffer = deque(maxlen=max_size)
        self.batch_size = batch_size
        self.device = device if device is not None else torch.device("cpu")

    def __len__(self):
        """Return the current number of stored transitions."""
        return len(self.replay_buffer)

    def sample(self):
        """Uniformly sample a random mini-batch of transitions onto ``self.device``.

        Returns:
            tuple[torch.Tensor, ...]: ``(states, actions, rewards, next_states, dones)``
            with shapes ``[B, dim_h]``, ``[B, n_actions]``, ``[B, 1]``,
            ``[B, dim_h]``, and ``[B, 1]`` respectively.
        """
        samples = random.sample(self.replay_buffer, k=self.batch_size)

        states = torch.stack([s[0] for s in samples]).float().to(self.device)
        actions = torch.stack([s[1] for s in samples]).float().to(self.device)
        rewards = torch.tensor(
            [s[2] for s in samples], dtype=torch.float32, device=self.device
        ).unsqueeze(1)
        next_states = torch.stack([s[3] for s in samples]).float().to(self.device)
        dones = torch.tensor(
            [s[4] for s in samples], dtype=torch.float32, device=self.device
        ).unsqueeze(1)
        return states, actions, rewards, next_states, dones

    def add(self, sars):
        """Append a single ``(state, action, reward, next_state, done)`` transition.

        Tensors are explicitly detached and moved to CPU memory to avoid retaining
        autograd graphs or exhausting GPU memory inside the buffer.

        Args:
            sars (tuple): 5-tuple ``(state, action, reward, next_state, done)``.
        """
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
