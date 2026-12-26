"""Neural network architectures for Geom-SAC.

Contains:
- :class:`GraphEncoder`: Hybrid 8-head GATv2 + GIN molecular graph encoder
  with global add pooling readout (Section III-B.1, Eqs. 4-11).
- :class:`StateValueNetwork`: State-value critic :math:`V_\\psi(s)` (Section III-B.3).
- :class:`ActionValueNetwork`: Twin action-value critics :math:`Q_{\\theta_i}(s, a)`.
- :class:`PolicyNetwork`: Factored multi-categorical actor :math:`\\pi_\\phi(a|s)`
  supporting multi-discrete sampling, one-hot encoding, and exact analytical
  Shannon entropy computation (Section III-B.4-5, Eq. 14).
"""

import os

import torch
import torch.nn.functional as F
from stable_baselines3.common.distributions import MultiCategoricalDistribution
from torch import nn
from torch.distributions import Categorical
from torch_geometric.nn import global_add_pool
from torch_geometric.nn.models import GAT, GIN

# Default checkpoint directory anchored at <repo_root>/tmp/GeomSac regardless of CWD
DEFAULT_CHKPT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tmp", "GeomSac"
)


class GraphEncoder(nn.Module):
    """Hybrid GATv2 (8-head attention) + GIN molecular graph encoder.

    Encodes a variable-sized molecular graph :math:`(X, I, E)` into a fixed
    ``dim_h``-dimensional state vector via:
    1. Multi-head GATv2 convolution over nodes and bond attributes (Eq. 4).
    2. GIN message passing + global add pooling readout (Eqs. 5, 10-11).
    3. Two ReLU-activated linear projections (Eq. 6).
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
        """Initialize the hybrid GATv2 + GIN graph encoder.

        Args:
            state_or_num_features (int | torch_geometric.data.Data): Either the
                node feature count (e.g. ``17``) or a sample PyG ``Data`` graph
                whose ``num_node_features`` (and ``edge_attr`` width) is inspected.
            n_layers (int): Number of message-passing layers inside GAT and GIN.
            dim_h (int): Hidden and output embedding dimension (Table 2: ``128``).
            heads (int): Number of GATv2 attention heads (Table 2: ``8``).
            edge_dim (int | None): Bond edge-feature dimension (default ``4``).
            chkpt_dir (str): Directory where model checkpoints are saved/loaded.
            name (str): Checkpoint filename inside ``chkpt_dir``.
        """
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

        # Eq. (4): GATv2 with multi-head attention and bond edge features
        self.conv1 = GAT(
            num_node_features,
            dim_h,
            n_layers,
            v2=True,
            heads=heads,
            edge_dim=edge_dim,
        )
        # Eq. (5) & (10): Graph Isomorphism Network for structural discriminability
        self.conv2 = GIN(dim_h, dim_h, n_layers)

        # Eq. (6): Graph-level MLP projection head
        self.fc1 = nn.Linear(dim_h, dim_h)
        self.fc2 = nn.Linear(dim_h, dim_h)

        # Prevent dead ReLUs at initialization while keeping exact Eq. (6) architecture
        nn.init.constant_(self.fc1.bias, 0.05)
        nn.init.constant_(self.fc2.bias, 0.05)

        self.chkpt_dir = chkpt_dir
        self.chkpt_file = os.path.join(self.chkpt_dir, name)
        self.checkpoint_file = self.chkpt_file

    def forward(self, state, batch=None):
        """Encode a single PyG ``Data`` graph or a mini-batch ``Batch`` into ``[B, dim_h]``.

        Args:
            state (torch_geometric.data.Data | Batch): Molecular graph(s).
            batch (torch.Tensor | None): Optional node-to-graph assignment vector.
                Automatically resolved from ``state.batch`` when omitted.

        Returns:
            torch.Tensor: Graph-level embedding tensor of shape ``[B, dim_h]``.
        """
        x, edge_index = state.x.float(), state.edge_index
        if batch is None and hasattr(state, "batch") and state.batch is not None:
            batch = state.batch

        edge_attr = getattr(state, "edge_attr", None)
        if edge_attr is not None and self.edge_dim is not None:
            h1 = self.conv1(x, edge_index, edge_attr=edge_attr.float())
        else:
            h1 = self.conv1(x, edge_index)

        h2 = self.conv2(h1, edge_index)
        # Eq. (11): Global additive readout across all atoms of each graph
        h = global_add_pool(h2, batch)

        out = F.relu(self.fc1(h))
        out = F.relu(self.fc2(out))
        return out

    def save_checkpoint(self, path=None):
        """Save encoder weights to disk.

        Args:
            path (str | None): Optional override path; defaults to ``self.chkpt_file``.
        """
        target = path or self.chkpt_file
        os.makedirs(os.path.dirname(target), exist_ok=True)
        torch.save(self.state_dict(), target)

    def load_checkpoint(self, path=None, map_location=None):
        """Load encoder weights from disk.

        Args:
            path (str | None): Optional override path; defaults to ``self.chkpt_file``.
            map_location (str | torch.device | None): Target device mapping for ``torch.load``.
        """
        target = path or self.chkpt_file
        state_dict = torch.load(target, map_location=map_location, weights_only=True)
        self.load_state_dict(state_dict)


class StateValueNetwork(nn.Module):
    """MLP approximating the soft state-value function :math:`V_\\psi(s)`."""

    def __init__(self, states=None, dim_h=128, chkpt_dir=DEFAULT_CHKPT_DIR, name="value_geom_sac"):
        """Initialize the state-value critic MLP.

        Args:
            states (torch.Tensor | None): Sample encoded state tensor used to
                infer ``dim_h`` automatically when provided.
            dim_h (int): Input and first hidden layer width (Table 2: ``128``).
            chkpt_dir (str): Checkpoint directory path.
            name (str): Checkpoint filename.
        """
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
        """Predict scalar soft state values for a batch of encoded states.

        Args:
            state (torch.Tensor): Encoded graph states of shape ``[B, dim_h]`` or ``[dim_h]``.

        Returns:
            torch.Tensor: Estimated state values of shape ``[B, 1]``.
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    def save_checkpoint(self, path=None):
        """Save state-value network weights to disk.

        Args:
            path (str | None): Optional override path; defaults to ``self.chkpt_file``.
        """
        target = path or self.chkpt_file
        os.makedirs(os.path.dirname(target), exist_ok=True)
        torch.save(self.state_dict(), target)

    def load_checkpoint(self, path=None, map_location=None):
        """Load state-value network weights from disk.

        Args:
            path (str | None): Optional override path; defaults to ``self.chkpt_file``.
            map_location (str | torch.device | None): Target device mapping for ``torch.load``.
        """
        target = path or self.chkpt_file
        self.load_state_dict(torch.load(target, map_location=map_location, weights_only=True))


class ActionValueNetwork(nn.Module):
    """MLP approximating the soft action-value function :math:`Q_{\\theta}(s, a)`."""

    def __init__(
        self,
        states,
        n_actions,
        dim_h=128,
        chkpt_dir=DEFAULT_CHKPT_DIR,
        name="critic_geom_sac",
    ):
        """Initialize the action-value (Q) critic MLP.

        Args:
            states (torch.Tensor | None): Sample encoded state tensor used to infer ``dim_h``.
            n_actions (int): Concatenated one-hot multi-discrete action dimension
                (:math:`\\sum_k N_k`).
            dim_h (int): Hidden layer width (Table 2: ``128``).
            chkpt_dir (str): Checkpoint directory path.
            name (str): Checkpoint filename.
        """
        super().__init__()
        if isinstance(states, torch.Tensor) and states.numel() > 0:
            dim_h = int(states.shape[-1])
        # Concatenate graph embedding h_G with concatenated one-hot action representation
        self.fc1 = nn.Linear(dim_h + n_actions, dim_h)
        self.fc2 = nn.Linear(dim_h, 64)
        self.fc3 = nn.Linear(64, 1)
        self.chkpt_dir = chkpt_dir
        self.chkpt_file = os.path.join(self.chkpt_dir, name)
        self.checkpoint_file = self.chkpt_file

    def forward(self, state, action):
        """Predict soft Q-values for state and one-hot action pairs.

        Args:
            state (torch.Tensor): Encoded graph states of shape ``[B, dim_h]`` or ``[dim_h]``.
            action (torch.Tensor): Concatenated one-hot actions of shape ``[B, n_actions]``
                or ``[n_actions]``.

        Returns:
            torch.Tensor: Estimated Q-values of shape ``[B, 1]``.
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if action.dim() == 1:
            action = action.unsqueeze(0)
        x = F.relu(self.fc1(torch.cat((state, action), dim=-1)))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    def save_checkpoint(self, path=None):
        """Save action-value network weights to disk.

        Args:
            path (str | None): Optional override path; defaults to ``self.chkpt_file``.
        """
        target = path or self.chkpt_file
        os.makedirs(os.path.dirname(target), exist_ok=True)
        torch.save(self.state_dict(), target)

    def load_checkpoint(self, path=None, map_location=None):
        """Load action-value network weights from disk.

        Args:
            path (str | None): Optional override path; defaults to ``self.chkpt_file``.
            map_location (str | torch.device | None): Target device mapping for ``torch.load``.
        """
        target = path or self.chkpt_file
        self.load_state_dict(torch.load(target, map_location=map_location, weights_only=True))


class PolicyNetwork(nn.Module):
    """Factored multi-categorical stochastic policy :math:`\\pi_\\phi(a_0, \\dots, a_4 | s)`."""

    def __init__(
        self,
        env,
        states,
        n_actions,
        dim_h=128,
        chkpt_dir=DEFAULT_CHKPT_DIR,
        name="actor_sac",
    ):
        """Initialize the multi-discrete actor network.

        Args:
            env (gym.Env): Environment exposing a ``MultiDiscrete`` ``action_space``.
            states (torch.Tensor | None): Sample encoded state tensor used to infer ``dim_h``.
            n_actions (int): Sum of all discrete sub-action cardinalities (:math:`\\sum_k N_k`).
            dim_h (int): Hidden layer width (Table 2: ``128``).
            chkpt_dir (str): Checkpoint directory path.
            name (str): Checkpoint filename.
        """
        super().__init__()
        if isinstance(states, torch.Tensor) and states.numel() > 0:
            dim_h = int(states.shape[-1])
        self.action_dims = [int(n) for n in env.action_space.nvec.tolist()]
        self.n_actions = int(n_actions)

        self.fc1 = nn.Linear(dim_h, dim_h)
        self.fc2 = nn.Linear(dim_h, self.n_actions)

        # Stable-Baselines3 multi-categorical projection head producing unnormalized logits
        self.md = MultiCategoricalDistribution(self.action_dims)
        self.probs_fc = self.md.proba_distribution_net(self.n_actions)

        self.chkpt_dir = chkpt_dir
        self.chkpt_file = os.path.join(self.chkpt_dir, name)
        self.checkpoint_file = self.chkpt_file

    def forward(self, state):
        """Compute concatenated unnormalized logits for all discrete sub-actions.

        Args:
            state (torch.Tensor): Encoded states of shape ``[B, dim_h]`` or ``[dim_h]``.

        Returns:
            torch.Tensor: Concatenated sub-action logits of shape ``[B, n_actions]``.
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        logits = self.probs_fc(x)
        return logits

    def get_subaction_distributions(self, state):
        """Split policy logits into per-sub-action logits, probabilities, and log-probabilities.

        Args:
            state (torch.Tensor): Encoded state batch of shape ``[B, dim_h]``.

        Returns:
            tuple[tuple[torch.Tensor, ...], list[torch.Tensor], list[torch.Tensor]]:
            ``(split_logits, probs_list, log_probs_list)`` with one tensor of
            shape ``[B, N_k]`` per sub-action :math:`k`.
        """
        logits = self.forward(state)
        split_logits = torch.split(logits, self.action_dims, dim=-1)
        probs_list = [F.softmax(lg, dim=-1) for lg in split_logits]
        log_probs_list = [F.log_softmax(lg, dim=-1) for lg in split_logits]
        return split_logits, probs_list, log_probs_list

    def sample(self, state, action_space=None, epsilon=1e-6):
        """Sample a batch of multi-discrete actions and compute joint log-probabilities.

        Args:
            state (torch.Tensor): Encoded state batch of shape ``[B, dim_h]``.
            action_space (list[int] | None): Optional unused legacy argument kept
                for backward API compatibility.
            epsilon (float): Unused legacy numerical-stability argument kept for
                backward API compatibility (exact ``log_softmax`` is used instead).

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - ``probabilities``: Concatenated marginal sub-action probabilities ``[B, n_actions]``.
                - ``actions``: Sampled discrete action indices ``[B, K]``.
                - ``joint_log_prob``: Summed joint log-probabilities ``[B]``.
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
            # Independent categorical factors -> joint log-prob is sum of sub-action log-probs
            joint_log_prob = lp_k if joint_log_prob is None else (joint_log_prob + lp_k)

        actions = torch.stack(sampled_subactions, dim=-1)
        return probabilities, actions, joint_log_prob

    def evaluate(self, state, num_samples=8):
        """Draw multi-sample actions and compute exact analytical policy entropy.

        Computes the exact closed-form Shannon entropy across all factored
        categorical sub-actions:
        :math:`\\mathcal{H}(\\pi(\\cdot|s)) = -\\sum_k \\sum_c \\pi_k(c|s) \\log \\pi_k(c|s)` (Eq. 14).

        Args:
            state (torch.Tensor): Encoded state batch of shape ``[B, dim_h]``.
            num_samples (int): Number of Monte Carlo joint action samples :math:`M`
                drawn per state for unbiased value/actor expectations.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - ``sampled_actions_one_hot``: Shape ``[M, B, n_actions]``.
                - ``joint_log_probs``: Shape ``[M, B]`` (differentiable w.r.t. policy params).
                - ``entropy``: Exact analytical entropy of shape ``[B]`` (differentiable).
        """
        split_logits, probs_list, log_probs_list = self.get_subaction_distributions(state)

        # Exact closed-form entropy sum across independent categorical heads (Eq. 14)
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
        """Convert discrete multi-action indices into concatenated one-hot vectors.

        Args:
            actions (torch.Tensor | Sequence[int]): Action indices of shape
                ``[..., K]`` where :math:`K = \\text{len}(action\\_dims)`.

        Returns:
            torch.Tensor: Concatenated float one-hot representation of shape
            ``[..., n_actions]``.
        """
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
        """Save policy network weights to disk.

        Args:
            path (str | None): Optional override path; defaults to ``self.chkpt_file``.
        """
        target = path or self.chkpt_file
        os.makedirs(os.path.dirname(target), exist_ok=True)
        torch.save(self.state_dict(), target)

    def load_checkpoint(self, path=None, map_location=None):
        """Load policy network weights from disk.

        Args:
            path (str | None): Optional override path; defaults to ``self.chkpt_file``.
            map_location (str | torch.device | None): Target device mapping for ``torch.load``.
        """
        target = path or self.chkpt_file
        self.load_state_dict(torch.load(target, map_location=map_location, weights_only=True))
