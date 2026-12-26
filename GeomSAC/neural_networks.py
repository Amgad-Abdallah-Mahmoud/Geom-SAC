import os

import torch
import torch.nn.functional as F
from stable_baselines3.common.distributions import MultiCategoricalDistribution
from torch import nn
from torch.distributions import Categorical
from torch_geometric.nn import global_add_pool
from torch_geometric.nn.models import GAT, GIN


DEFAULT_CHKPT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tmp", "GeomSac"
)


class GraphEncoder(nn.Module):
    """
    Hybrid GATv2 (8-head attention) + GIN molecular graph encoder with global add
    pooling readout, matching Section III-B.1 (Eqs. 4-11) and Table 2 of Geom-SAC.
    """

    def __init__(
        self,
        state_or_num_features=17,
        n_layers=1,
        dim_h=128,
        heads=8,
        edge_dim=4,
        chkpt_dir=DEFAULT_CHKPT_DIR,
        name="encoder_geom_sac",
    ):
        super().__init__()
        if isinstance(state_or_num_features, int):
            num_node_features = state_or_num_features
        else:
            num_node_features = int(state_or_num_features.num_node_features)
            if (
                hasattr(state_or_num_features, "edge_attr")
                and state_or_num_features.edge_attr is not None
                and state_or_num_features.edge_attr.dim() == 2
            ):
                edge_dim = int(state_or_num_features.edge_attr.size(-1))

        self.num_node_features = num_node_features
        self.dim_h = dim_h
        self.heads = heads
        self.edge_dim = edge_dim

        self.conv1 = GAT(
            num_node_features,
            dim_h,
            n_layers,
            v2=True,
            heads=heads,
            edge_dim=edge_dim,
        )
        self.conv2 = GIN(dim_h, dim_h, n_layers)

        self.fc1 = nn.Linear(dim_h, dim_h)
        self.fc2 = nn.Linear(dim_h, dim_h)

        # Prevent dead ReLUs at initialization while keeping exact Eq. (6) architecture
        nn.init.constant_(self.fc1.bias, 0.05)
        nn.init.constant_(self.fc2.bias, 0.05)

        self.chkpt_dir = chkpt_dir
        self.chkpt_file = os.path.join(self.chkpt_dir, name)
        self.checkpoint_file = self.chkpt_file

    def forward(self, state, batch=None):
        x, edge_index = state.x.float(), state.edge_index
        if batch is None and hasattr(state, "batch") and state.batch is not None:
            batch = state.batch

        edge_attr = getattr(state, "edge_attr", None)
        if edge_attr is not None and self.edge_dim is not None:
            h1 = self.conv1(x, edge_index, edge_attr=edge_attr.float())
        else:
            h1 = self.conv1(x, edge_index)

        h2 = self.conv2(h1, edge_index)
        h = global_add_pool(h2, batch)

        out = F.relu(self.fc1(h))
        out = F.relu(self.fc2(out))
        return out

    def save_checkpoint(self, path=None):
        target = path or self.chkpt_file
        os.makedirs(os.path.dirname(target), exist_ok=True)
        torch.save(self.state_dict(), target)

    def load_checkpoint(self, path=None, map_location=None):
        target = path or self.chkpt_file
        state_dict = torch.load(target, map_location=map_location, weights_only=True)
        self.load_state_dict(state_dict)


class StateValueNetwork(nn.Module):
    def __init__(self, states=None, dim_h=128, chkpt_dir=DEFAULT_CHKPT_DIR, name="value_geom_sac"):
        super().__init__()
        if isinstance(states, torch.Tensor) and states.numel() > 0:
            dim_h = int(states.shape[-1])
        self.fc1 = nn.Linear(dim_h, dim_h)
        self.fc2 = nn.Linear(dim_h, 64)
        self.fc3 = nn.Linear(64, 1)
        self.chkpt_dir = chkpt_dir
        self.chkpt_file = os.path.join(self.chkpt_dir, name)
        self.checkpoint_file = self.chkpt_file

    def forward(self, state):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    def save_checkpoint(self, path=None):
        target = path or self.chkpt_file
        os.makedirs(os.path.dirname(target), exist_ok=True)
        torch.save(self.state_dict(), target)

    def load_checkpoint(self, path=None, map_location=None):
        target = path or self.chkpt_file
        self.load_state_dict(torch.load(target, map_location=map_location, weights_only=True))


class ActionValueNetwork(nn.Module):
    def __init__(
        self,
        states,
        n_actions,
        dim_h=128,
        chkpt_dir=DEFAULT_CHKPT_DIR,
        name="critic_geom_sac",
    ):
        super().__init__()
        if isinstance(states, torch.Tensor) and states.numel() > 0:
            dim_h = int(states.shape[-1])
        self.fc1 = nn.Linear(dim_h + n_actions, dim_h)
        self.fc2 = nn.Linear(dim_h, 64)
        self.fc3 = nn.Linear(64, 1)
        self.chkpt_dir = chkpt_dir
        self.chkpt_file = os.path.join(self.chkpt_dir, name)
        self.checkpoint_file = self.chkpt_file

    def forward(self, state, action):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if action.dim() == 1:
            action = action.unsqueeze(0)
        x = F.relu(self.fc1(torch.cat((state, action), dim=-1)))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    def save_checkpoint(self, path=None):
        target = path or self.chkpt_file
        os.makedirs(os.path.dirname(target), exist_ok=True)
        torch.save(self.state_dict(), target)

    def load_checkpoint(self, path=None, map_location=None):
        target = path or self.chkpt_file
        self.load_state_dict(torch.load(target, map_location=map_location, weights_only=True))


class PolicyNetwork(nn.Module):
    def __init__(
        self,
        env,
        states,
        n_actions,
        dim_h=128,
        chkpt_dir=DEFAULT_CHKPT_DIR,
        name="actor_sac",
    ):
        super().__init__()
        if isinstance(states, torch.Tensor) and states.numel() > 0:
            dim_h = int(states.shape[-1])
        self.action_dims = [int(n) for n in env.action_space.nvec.tolist()]
        self.n_actions = int(n_actions)

        self.fc1 = nn.Linear(dim_h, dim_h)
        self.fc2 = nn.Linear(dim_h, self.n_actions)

        self.md = MultiCategoricalDistribution(self.action_dims)
        self.probs_fc = self.md.proba_distribution_net(self.n_actions)

        self.chkpt_dir = chkpt_dir
        self.chkpt_file = os.path.join(self.chkpt_dir, name)
        self.checkpoint_file = self.chkpt_file

    def forward(self, state):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        logits = self.probs_fc(x)
        return logits

    def get_subaction_distributions(self, state):
        logits = self.forward(state)
        split_logits = torch.split(logits, self.action_dims, dim=-1)
        probs_list = [F.softmax(lg, dim=-1) for lg in split_logits]
        log_probs_list = [F.log_softmax(lg, dim=-1) for lg in split_logits]
        return split_logits, probs_list, log_probs_list

    def sample(self, state, action_space=None, epsilon=1e-6):
        """
        Sample a batch of multi-discrete actions and compute exact joint log-probabilities
        and concatenated marginal probabilities across the entire batch.
        """
        split_logits, probs_list, _ = self.get_subaction_distributions(state)
        probabilities = torch.cat(probs_list, dim=-1)

        sampled_subactions = []
        joint_log_prob = None
        for lg in split_logits:
            dist = Categorical(logits=lg)
            a_k = dist.sample()
            lp_k = dist.log_prob(a_k)
            sampled_subactions.append(a_k)
            joint_log_prob = lp_k if joint_log_prob is None else (joint_log_prob + lp_k)

        actions = torch.stack(sampled_subactions, dim=-1)
        return probabilities, actions, joint_log_prob

    def evaluate(self, state, num_samples=8):
        """
        Draw `num_samples` multi-discrete action samples per state for low-variance,
        unbiased policy/value expectations, and compute exact analytical Shannon entropy
        H(pi(.|s)) = -sum_k sum_c pi_k(c|s) log pi_k(c|s) (Eq. 14).
        """
        split_logits, probs_list, log_probs_list = self.get_subaction_distributions(state)

        entropy = None
        for p, lp in zip(probs_list, log_probs_list):
            h_k = -(p * lp).sum(dim=-1)
            entropy = h_k if entropy is None else (entropy + h_k)

        one_hot_parts = []
        joint_log_probs = None
        for lg, dim_k in zip(split_logits, self.action_dims):
            dist = Categorical(logits=lg)
            a_k = dist.sample((num_samples,))  # [M, B]
            lp_k = dist.log_prob(a_k)          # [M, B]
            oh_k = F.one_hot(a_k, num_classes=dim_k).float()  # [M, B, dim_k]
            one_hot_parts.append(oh_k)
            joint_log_probs = lp_k if joint_log_probs is None else (joint_log_probs + lp_k)

        sampled_actions_one_hot = torch.cat(one_hot_parts, dim=-1)  # [M, B, sum(action_dims)]
        return sampled_actions_one_hot, joint_log_probs, entropy

    def encode_actions_one_hot(self, actions):
        """Convert discrete multi-action tensor [..., K] into concatenated one-hot [..., sum(N_k)]."""
        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(actions, dtype=torch.long)
        else:
            actions = actions.long()
        if actions.dim() == 1:
            actions = actions.unsqueeze(0)
        parts = [
            F.one_hot(actions[..., idx], num_classes=dim_k).float()
            for idx, dim_k in enumerate(self.action_dims)
        ]
        return torch.cat(parts, dim=-1)

    def save_checkpoint(self, path=None):
        target = path or self.chkpt_file
        os.makedirs(os.path.dirname(target), exist_ok=True)
        torch.save(self.state_dict(), target)

    def load_checkpoint(self, path=None, map_location=None):
        target = path or self.chkpt_file
        self.load_state_dict(torch.load(target, map_location=map_location, weights_only=True))
