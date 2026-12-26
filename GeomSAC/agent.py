"""Multi-Discrete Soft Actor-Critic (Geom-SAC) agent implementation.

Implements Section III-B, Algorithm 1, and Table 2 hyperparameters of the
*IEEE Access* paper, including twin Q-critics, a target-smoothed state-value
critic, exact analytical multi-categorical entropy regularization, unbiased
leave-one-out policy gradient updates, and automatic entropy temperature tuning.
"""

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

try:
    from .buffer import ReplayBuffer
    from .neural_networks import (
        ActionValueNetwork,
        DEFAULT_CHKPT_DIR,
        PolicyNetwork,
        StateValueNetwork,
    )
except ImportError:
    from buffer import ReplayBuffer
    from neural_networks import (
        ActionValueNetwork,
        DEFAULT_CHKPT_DIR,
        PolicyNetwork,
        StateValueNetwork,
    )


class SoftActorCriticAgent:
    """Geometric Multi-Discrete Soft Actor-Critic (Geom-SAC) RL agent.

    Maintains a stochastic multi-categorical actor (:math:`\\pi_\\phi`), twin
    action-value critics (:math:`Q_{\\theta_1}, Q_{\\theta_2}`), a state-value
    network (:math:`V_\\psi`) with its Polyak-averaged target (:math:`\\bar{V}_\\psi`),
    a learnable entropy temperature (:math:`\\alpha`), and an off-policy replay buffer.
    """

    def __init__(
        self,
        env,
        state,
        lr=3e-4,
        gamma=0.99,
        tau=0.005,
        batch_size=16,
        buffer_size=100000,
        reward_scale=10.0,
        init_alpha=0.02,
        target_entropy_ratio=0.35,
        num_mc_samples=8,
        warmup_steps=80,
        chkpt_dir=DEFAULT_CHKPT_DIR,
        device=None,
    ):
        """Initialize the Geom-SAC agent networks, optimizers, and replay buffer.

        Args:
            env (gym.Env): Molecular graph MDP environment with ``MultiDiscrete`` action space.
            state (torch.Tensor): Sample encoded graph state ``[1, dim_h]`` used to size MLPs.
            lr (float): Adam learning rate for actor, critics, and temperature (Table 2: ``3e-4``).
            gamma (float): MDP discount factor :math:`\\gamma` (Table 2: ``0.99``).
            tau (float): Polyak soft target update coefficient :math:`\\tau` (Table 2: ``0.005``).
            batch_size (int): Replay mini-batch size (Table 2: ``16``).
            buffer_size (int): Maximum replay buffer capacity (Table 2: ``100000``).
            reward_scale (float): Scalar multiplier applied to immediate rewards (Table 2: ``10``).
            init_alpha (float): Initial entropy temperature :math:`\\alpha_0`.
            target_entropy_ratio (float): Target entropy fraction of maximum multi-discrete
                entropy :math:`\\sum_k \\ln N_k`.
            num_mc_samples (int): Number of Monte Carlo action samples per state (:math:`\\ge 2`)
                for low-variance unbiased actor and V-network expectations.
            warmup_steps (int): Minimum transitions required in the buffer before gradient updates.
            chkpt_dir (str): Directory for saving/loading agent checkpoints.
            device (torch.device | None): Compute device (defaults to CUDA if available else CPU).
        """
        self.env = env
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.action_space = [int(n) for n in env.action_space.nvec.tolist()]
        self.n_actions = int(sum(self.action_space))
        self.num_mc_samples = max(2, int(num_mc_samples))
        self.ac_loss, self.q_loss, self.v_loss, self.alpha_history = [], [], [], []

        # Instantiate value, target-value, twin Q-critic, and policy networks
        self.critic_v = StateValueNetwork(
            state, chkpt_dir=chkpt_dir, name="value_geom_sac"
        ).to(self.device)
        self.critic_v_target = StateValueNetwork(
            state, chkpt_dir=chkpt_dir, name="value_target_geom_sac"
        ).to(self.device)
        self.critic_q_1 = ActionValueNetwork(
            state, self.n_actions, chkpt_dir=chkpt_dir, name="critic_q1_geom_sac"
        ).to(self.device)
        self.critic_q_2 = ActionValueNetwork(
            state, self.n_actions, chkpt_dir=chkpt_dir, name="critic_q2_geom_sac"
        ).to(self.device)
        self.actor = PolicyNetwork(
            env, state, self.n_actions, chkpt_dir=chkpt_dir, name="actor_sac"
        ).to(self.device)

        # Table 2: Learning rate = 0.0003 (3e-4), Adam optimizer
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=lr)
        self.v_optim = optim.Adam(self.critic_v.parameters(), lr=lr)
        self.q1_optim = optim.Adam(self.critic_q_1.parameters(), lr=lr)
        self.q2_optim = optim.Adam(self.critic_q_2.parameters(), lr=lr)

        # Section III-B.9 & Algorithm 1 Line 16: Automatic entropy temperature tuning
        max_entropy = float(sum(np.log(n) for n in self.action_space))
        self.target_entropy = target_entropy_ratio * max_entropy
        self.log_alpha = torch.tensor(
            np.log(init_alpha), dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.alpha_optim = optim.Adam([self.log_alpha], lr=lr)

        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.warmup_steps = max(batch_size, int(warmup_steps))
        self.reward_scale = reward_scale
        self.max_grad_norm = 5.0
        self.replay_buffer = ReplayBuffer(
            batch_size=self.batch_size, max_size=buffer_size, device=self.device
        )
        # Hard-copy initial V weights into target V network
        self.update_target(1.0)

    @property
    def alpha(self):
        """Return the current positive entropy temperature :math:`\\alpha = \\exp(\\log \\alpha)`."""
        return self.log_alpha.exp()

    def encode_action(self, actions):
        """Encode discrete multi-action indices into a 1D concatenated one-hot vector.

        Args:
            actions (torch.Tensor | Sequence[int]): Multi-discrete action indices ``[K]``.

        Returns:
            torch.Tensor: Concatenated one-hot action tensor of shape ``[n_actions]``.
        """
        return self.actor.encode_actions_one_hot(actions).squeeze(0)

    def select_actions(self, state, reparam=True):
        """Sample a multi-discrete action from the current policy without tracking gradients.

        Args:
            state (torch.Tensor): Encoded molecular graph state ``[1, dim_h]`` or ``[dim_h]``.
            reparam (bool): Legacy flag retained for API compatibility.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            ``(probabilities, actions, log_p)`` sampled from :class:`PolicyNetwork`.
        """
        self.actor.eval()
        with torch.no_grad():
            state_t = state.to(self.device)
            probabilities, actions, log_p = self.actor.sample(state_t, self.action_space)
        self.actor.train()
        return probabilities, actions, log_p

    def remember(self, state, actions, reward, next_state, done):
        """Store an environment transition ``(s, one_hot(a), r, s', done)`` in the replay buffer.

        Accepts either discrete action indices of length ``len(action_space)``
        (automatically converted to concatenated one-hot) or an already-encoded
        one-hot vector of length ``n_actions``.

        Args:
            state (torch.Tensor): Encoded current state ``[1, dim_h]`` or ``[dim_h]``.
            actions (torch.Tensor | Sequence[int]): Executed multi-discrete action or one-hot vector.
            reward (float): Immediate transition reward from ``env.step``.
            next_state (torch.Tensor): Encoded next state ``[1, dim_h]`` or ``[dim_h]``.
            done (bool): Episode termination flag.

        Raises:
            ValueError: If ``actions`` does not match the discrete or one-hot action size.
        """
        if not isinstance(actions, torch.Tensor):
            actions_t = torch.as_tensor(actions)
        else:
            actions_t = actions.detach().cpu()

        if actions_t.numel() == len(self.action_space):
            action_vec = self.encode_action(actions_t)
        elif actions_t.numel() == self.n_actions:
            action_vec = actions_t.float().view(-1)
        else:
            raise ValueError(
                f"Unexpected action tensor shape {tuple(actions_t.shape)} for action space {self.action_space}"
            )

        self.replay_buffer.add(
            (state.view(-1), action_vec.view(-1), reward, next_state.view(-1), done)
        )

    def train(self):
        """Perform one off-policy Multi-Discrete SAC gradient update step.

        Updates twin Q-critics, state-value critic :math:`V`, multi-categorical
        actor :math:`\\pi`, entropy temperature :math:`\\alpha`, and the Polyak
        target network :math:`\\bar{V}` (Algorithm 1 Lines 13-17).

        Returns:
            dict[str, float] | None: Training metrics (``actor_loss``, ``q1_loss``,
            ``q2_loss``, ``v_loss``, ``alpha``) or ``None`` while the replay buffer
            is still below ``warmup_steps``.
        """
        if len(self.replay_buffer) < self.warmup_steps:
            return None

        states, actions_one_hot, rewards, next_states, dones = self.replay_buffer.sample()
        batch_sz = states.size(0)
        num_mc = self.num_mc_samples

        # 1. Twin Q-Critic update: minimize soft Bellman residual (Eq. 15, Alg. 1 Line 14)
        with torch.no_grad():
            next_v = self.critic_v_target(next_states)
            target_q = rewards * self.reward_scale + self.gamma * (1.0 - dones) * next_v

        current_q_1 = self.critic_q_1(states, actions_one_hot)
        current_q_2 = self.critic_q_2(states, actions_one_hot)

        q1_loss = F.mse_loss(current_q_1, target_q)
        q2_loss = F.mse_loss(current_q_2, target_q)

        self.q1_optim.zero_grad()
        q1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_q_1.parameters(), self.max_grad_norm)
        self.q1_optim.step()

        self.q2_optim.zero_grad()
        q2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_q_2.parameters(), self.max_grad_norm)
        self.q2_optim.step()

        self.q_loss.append((q1_loss.item(), q2_loss.item()))

        # 2. Sample M actions from CURRENT policy & compute exact analytical entropy H(pi(.|s))
        sampled_one_hot, sampled_log_p, entropy = self.actor.evaluate(
            states, num_samples=num_mc
        )  # [M, B, n_actions], [M, B], [B]

        # Evaluate updated twin critics across all M x B sampled actions without actor grads
        with torch.no_grad():
            states_rep = (
                states.unsqueeze(0)
                .expand(num_mc, batch_sz, -1)
                .reshape(num_mc * batch_sz, -1)
            )
            actions_rep = sampled_one_hot.reshape(num_mc * batch_sz, -1)
            q1_pi = self.critic_q_1(states_rep, actions_rep).view(num_mc, batch_sz)
            q2_pi = self.critic_q_2(states_rep, actions_rep).view(num_mc, batch_sz)
            min_q_pi = torch.min(q1_pi, q2_pi)  # [M, B]

        alpha = self.alpha.detach()

        # 3. State-Value V(s) update: V(s) -> E_{a~pi}[min Q(s,a)] + alpha * H(pi(.|s)) (Alg. 1 Line 13)
        current_v = self.critic_v(states)
        target_v = (min_q_pi.mean(dim=0) + alpha * entropy.detach()).unsqueeze(1)
        v_loss = F.mse_loss(current_v, target_v.detach())

        self.v_optim.zero_grad()
        v_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_v.parameters(), self.max_grad_norm)
        self.v_optim.step()
        self.v_loss.append(v_loss.item())

        # 4. Actor update: minimize E_s[ -alpha * H(pi(.|s)) - E_{a~pi}[min Q(s,a)] ] (Eq. 12-14, Alg. 1 Line 15)
        # Uses exact analytical gradient for entropy and unbiased leave-one-out control-variate estimator for E[Q]
        loo_baseline = (min_q_pi.sum(dim=0, keepdim=True) - min_q_pi) / (num_mc - 1)
        advantage = (min_q_pi - loo_baseline).detach()
        pg_surrogate = -(advantage * sampled_log_p).mean(dim=0)
        q_expectation = min_q_pi.mean(dim=0).detach()

        # Value equals true SAC objective (-alpha * H - E[Q]); gradient equals exact unbiased SAC gradient
        actor_loss = (
            -alpha * entropy - q_expectation + (pg_surrogate - pg_surrogate.detach())
        ).mean()

        self.actor_optim.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optim.step()
        self.ac_loss.append(actor_loss.item())

        # 5. Automatic temperature alpha update (Section III-B.9 & Alg. 1 Line 16)
        alpha_loss = (self.log_alpha * (entropy.detach() - self.target_entropy)).mean()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()
        with torch.no_grad():
            self.log_alpha.clamp_(min=float(np.log(1e-4)), max=float(np.log(0.15)))
        self.alpha_history.append(self.alpha.item())

        # 6. Polyak soft update for target value network
        self.update_target(self.tau)

        return {
            "actor_loss": actor_loss.item(),
            "q1_loss": q1_loss.item(),
            "q2_loss": q2_loss.item(),
            "v_loss": v_loss.item(),
            "alpha": self.alpha.item(),
        }

    def update_target(self, tau):
        """Soft-update target state-value network parameters via Polyak averaging.

        Args:
            tau (float): Interpolation weight in ``[0, 1]`` where ``1.0`` performs
                a hard copy from ``critic_v`` to ``critic_v_target``.
        """
        with torch.no_grad():
            for target_param, param in zip(
                self.critic_v_target.parameters(), self.critic_v.parameters()
            ):
                target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

    def save_models(self):
        """Persist actor, state-value, target-value, and twin Q-critic checkpoints."""
        self.actor.save_checkpoint()
        self.critic_v.save_checkpoint()
        self.critic_v_target.save_checkpoint()
        self.critic_q_1.save_checkpoint()
        self.critic_q_2.save_checkpoint()

    def load_models(self):
        """Restore actor, state-value, target-value, and twin Q-critic checkpoints."""
        self.actor.load_checkpoint(map_location=self.device)
        self.critic_v.load_checkpoint(map_location=self.device)
        self.critic_v_target.load_checkpoint(map_location=self.device)
        self.critic_q_1.load_checkpoint(map_location=self.device)
        self.critic_q_2.load_checkpoint(map_location=self.device)


# Alias matching the Zenodo archive class name
GeomSac = SoftActorCriticAgent
