"""Main reinforcement learning training entry point for Geom-SAC.

Loads a pre-trained hybrid GATv2 + GIN :class:`GraphEncoder` once (or
automatically runs :func:`train_graph_encoder` if no checkpoint exists),
freezes it for stationary state encoding, and trains a persistent
:class:`SoftActorCriticAgent` across episodes on :class:`MolecularGraphEnv`.
"""

import argparse
import os

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import QED

try:
    from .MolGraphEnv import MolecularGraphEnv
    from .agent import SoftActorCriticAgent
    from .neural_networks import DEFAULT_CHKPT_DIR, GraphEncoder
    from .train_encoder import train_graph_encoder
    from .utils import get_final_mols
except ImportError:
    from MolGraphEnv import MolecularGraphEnv
    from agent import SoftActorCriticAgent
    from neural_networks import DEFAULT_CHKPT_DIR, GraphEncoder
    from train_encoder import train_graph_encoder
    from utils import get_final_mols


def run_training(
    n_episodes=5000,
    init_smiles="O=C1CSC(=Nc2cc(F)ccc2Cc2cncs2)N1",
    ref_smiles="CC(=CCC1=CC2=C(C(=C1OC)O)C(=O)C3=C(O2)C=CC(=C3)O)C",
    target_sim=0.4,
    max_atom=40,
    max_action=50,
    chkpt_dir=DEFAULT_CHKPT_DIR,
    encoder_name="encoder_geom_sac",
    pretrain_encoder_if_missing=True,
    log_interval=10,
    seed=42,
):
    """Run the end-to-end Geom-SAC reinforcement learning training loop.

    Supports all three experimental tasks from Section IV of the paper:
    - Task (a) *De novo* generation: set ``init_smiles=None`` and ``ref_smiles=None``.
    - Task (b) Scaffold optimization: set ``init_smiles`` (e.g. ``"c1ccccc1"``)
      and ``ref_smiles=None``.
    - Task (c) Activity/similarity-guided lead optimization: set both
      ``init_smiles`` and ``ref_smiles`` with ``target_sim``.

    Args:
        n_episodes (int): Total number of training episodes (horizon :math:`M`).
        init_smiles (str | None): Starting molecule SMILES or ``None`` for de novo mode.
        ref_smiles (str | None): Optional reference active compound SMILES.
        target_sim (float): Target Morgan Tanimoto similarity when ``ref_smiles`` is set.
        max_atom (int): Maximum allowed heavy atoms per molecule.
        max_action (int): Maximum modification steps per episode.
        chkpt_dir (str): Directory for loading the encoder and saving agent checkpoints.
        encoder_name (str): Pre-trained encoder checkpoint filename.
        pretrain_encoder_if_missing (bool): If ``True``, automatically pre-trains
            :class:`GraphEncoder` when no saved checkpoint is found.
        log_interval (int): Episode interval for printing rolling metrics.
        seed (int): Random seed for NumPy and PyTorch.

    Returns:
        dict[str, list]: Training summary containing ``scores``, ``mols``, ``top``
        (unique molecules with ``QED > 0.79``), ``actor_loss``, and ``critic_loss``.

    Raises:
        FileNotFoundError: If ``pretrain_encoder_if_missing`` is ``False`` and the
            encoder checkpoint file does not exist.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    init_mol = Chem.MolFromSmiles(init_smiles) if init_smiles else None
    ref_mol = Chem.MolFromSmiles(ref_smiles) if ref_smiles else None

    # 1. Instantiate MDP environment ONCE outside the episode loop
    env = MolecularGraphEnv(
        mol_g=init_mol,
        reference_mol=ref_mol,
        target_sim=target_sim if ref_mol is not None else None,
        max_atom=max_atom,
        max_action=max_action,
    )
    init_obs = env.reset(frame_work="pyg")

    # 2. Load pre-trained GraphEncoder ONCE outside the episode loop (train first if missing)
    graph_encoder = GraphEncoder(
        init_obs,
        dim_h=128,
        heads=8,
        chkpt_dir=chkpt_dir,
        name=encoder_name,
    ).to(device)

    if os.path.isfile(graph_encoder.chkpt_file):
        graph_encoder.load_checkpoint(map_location=device)
        print(f"[Geom-SAC] Loaded pre-trained GraphEncoder from {graph_encoder.chkpt_file}")
    elif pretrain_encoder_if_missing:
        print(
            f"[Geom-SAC] No encoder checkpoint found at {graph_encoder.chkpt_file}. "
            "Pre-training GraphEncoder first..."
        )
        graph_encoder, _ = train_graph_encoder(
            chkpt_dir=chkpt_dir,
            encoder_name=encoder_name,
            dim_h=128,
            heads=8,
            device=device,
        )
    else:
        raise FileNotFoundError(
            f"Trained GraphEncoder checkpoint not found at {graph_encoder.chkpt_file}. "
            "Run `python train_encoder.py` first."
        )

    # Freeze encoder weights so state embeddings remain stationary across replay transitions
    graph_encoder.eval()
    for param in graph_encoder.parameters():
        param.requires_grad_(False)

    with torch.no_grad():
        encoded_init_state = graph_encoder(init_obs.to(device))

    # 3. Instantiate SoftActorCriticAgent ONCE outside the episode loop so weights & replay buffer persist
    agent = SoftActorCriticAgent(
        env=env,
        state=encoded_init_state,
        chkpt_dir=chkpt_dir,
        device=device,
    )

    scores = []
    qeds = []
    mols = []
    top = []
    actor_loss_history = []
    critic_loss_history = []
    best_avg_score = -float("inf")

    for episode in range(1, n_episodes + 1):
        obs = env.reset(frame_work="pyg")
        with torch.no_grad():
            state = graph_encoder(obs.to(device))

        episode_return = 0.0
        done = False
        steps = 0
        ep_actor_losses = []
        ep_critic_losses = []

        while not done:
            steps += 1
            _, actions, _ = agent.select_actions(state)
            action_np = actions[0].detach().cpu().numpy()

            next_obs, reward, done, info = env.step(action_np)
            with torch.no_grad():
                next_state = graph_encoder(next_obs.to(device))

            # Store executed discrete action (encoded as one-hot) and perform one SAC update
            agent.remember(state, actions[0], reward, next_state, done)
            metrics = agent.train()
            if metrics is not None:
                ep_actor_losses.append(metrics["actor_loss"])
                ep_critic_losses.append(0.5 * (metrics["q1_loss"] + metrics["q2_loss"]))

            state = next_state
            episode_return += reward

        scores.append(episode_return)
        mean_ep_ac = float(np.mean(ep_actor_losses)) if ep_actor_losses else float("nan")
        mean_ep_q = float(np.mean(ep_critic_losses)) if ep_critic_losses else float("nan")
        actor_loss_history.append(mean_ep_ac)
        critic_loss_history.append(mean_ep_q)

        # Record terminal molecule SMILES and collect unique high-QED candidates (> 0.79)
        try:
            final_mol = env.get_final_mol()
            final_smi = Chem.MolToSmiles(final_mol, isomericSmiles=True, canonical=True)
            final_qed = float(QED.qed(final_mol))
            mols.append(final_smi)
            if final_qed > 0.79 and final_smi not in top:
                top.append(final_smi)
            largest_mol = get_final_mols(final_mol)
            if float(QED.qed(largest_mol)) > 0.79:
                largest_smi = Chem.MolToSmiles(largest_mol, isomericSmiles=True, canonical=True)
                if largest_smi not in top:
                    top.append(largest_smi)
        except Exception:
            final_qed = 0.0
        qeds.append(final_qed)

        # Persist agent checkpoints when the 50-episode rolling return hits a new high
        running_avg = float(np.mean(scores[-50:]))
        avg_qed = float(np.mean(qeds[-50:]))
        if len(scores) >= 10 and running_avg > best_avg_score:
            best_avg_score = running_avg
            agent.save_models()

        if episode == 1 or episode % log_interval == 0 or episode == n_episodes:
            valid_ac = [v for v in actor_loss_history[-50:] if not np.isnan(v)]
            valid_q = [v for v in critic_loss_history[-50:] if not np.isnan(v)]
            avg_ac = float(np.mean(valid_ac)) if valid_ac else float("nan")
            avg_q = float(np.mean(valid_q)) if valid_q else float("nan")
            print(
                f"Episode {episode:4d}/{n_episodes} | Steps: {steps:3d} | "
                f"Return: {episode_return:7.3f} | Avg50 Return: {running_avg:7.3f} | "
                f"Avg50 Actor Loss: {avg_ac:8.3f} | Avg50 Critic Loss: {avg_q:8.3f} | "
                f"Avg50 QED: {avg_qed:.4f} (Top>0.79: {len(top)}) | Alpha: {agent.alpha.item():.4f}",
                flush=True,
            )

    return {
        "scores": scores,
        "mols": mols,
        "top": top,
        "actor_loss": actor_loss_history,
        "critic_loss": critic_loss_history,
    }


def parse_args():
    """Parse CLI arguments for Geom-SAC reinforcement learning training.

    Returns:
        argparse.Namespace: Parsed training hyperparameters and task options.
    """
    parser = argparse.ArgumentParser(
        description="Train the Geom-SAC agent for 3D molecular generation / lead optimization."
    )
    parser.add_argument("--episodes", type=int, default=5000, help="Number of RL training episodes.")
    parser.add_argument(
        "--init_smiles",
        type=str,
        default="O=C1CSC(=Nc2cc(F)ccc2Cc2cncs2)N1",
        help="Initial molecule SMILES (pass '' for de novo generation from scratch).",
    )
    parser.add_argument(
        "--ref_smiles",
        type=str,
        default="CC(=CCC1=CC2=C(C(=C1OC)O)C(=O)C3=C(O2)C=CC(=C3)O)C",
        help="Optional reference active molecule SMILES (pass '' to disable similarity objective).",
    )
    parser.add_argument("--target_sim", type=float, default=0.4, help="Target Tanimoto similarity in [0, 1].")
    parser.add_argument("--max_atom", type=int, default=40, help="Maximum heavy atoms.")
    parser.add_argument("--max_action", type=int, default=50, help="Maximum steps per episode.")
    parser.add_argument("--chkpt_dir", type=str, default=DEFAULT_CHKPT_DIR, help="Checkpoint directory.")
    parser.add_argument("--encoder_name", type=str, default="encoder_geom_sac", help="Encoder checkpoint name.")
    parser.add_argument("--log_interval", type=int, default=10, help="Episode logging frequency.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(
        n_episodes=args.episodes,
        init_smiles=args.init_smiles or None,
        ref_smiles=args.ref_smiles or None,
        target_sim=args.target_sim,
        max_atom=args.max_atom,
        max_action=args.max_action,
        chkpt_dir=args.chkpt_dir,
        encoder_name=args.encoder_name,
        log_interval=args.log_interval,
        seed=args.seed,
    )
