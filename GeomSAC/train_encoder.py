"""Standalone pre-training pipeline for the Geom-SAC hybrid GATv2 + GIN encoder.

Pre-trains :class:`GraphEncoder` on 2D drug-likeness, 3D MMFF94 geometric
properties, and optional target bioactivity labels using the exact 17-node /
4-edge featurization shared with :class:`MolecularGraphEnv`. The best encoder
weights are saved so :mod:`main` can load them to produce stationary graph state
embeddings for the Multi-Discrete SAC agent.
"""

import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import Crippen, QED, rdMolDescriptors
from torch import nn
from torch_geometric.loader import DataLoader

try:
    from .MolGraphEnv import MolecularGraphEnv
    from .neural_networks import DEFAULT_CHKPT_DIR, GraphEncoder
    from .utils import DEFAULT_ALLOWED_ATOMS, check_mmff94_3d, mol_to_pyg_data
except ImportError:
    from MolGraphEnv import MolecularGraphEnv
    from neural_networks import DEFAULT_CHKPT_DIR, GraphEncoder
    from utils import DEFAULT_ALLOWED_ATOMS, check_mmff94_3d, mol_to_pyg_data


# Diverse drug-like and bioactive scaffold corpus (all within DEFAULT_ALLOWED_ATOMS)
BUILTIN_DRUG_SMILES = [
    "c1ccccc1",
    "c1ccncc1",
    "c1ccc2ccccc2c1",
    "c1ccc2[nH]ccc2c1",
    "c1ccc2ncncc2c1",
    "c1cnc2ccccc2n1",
    "O=C1CSC(=Nc2cc(F)ccc2Cc2cncs2)N1",
    "CC(=CCC1=CC2=C(C(=C1OC)O)C(=O)C3=C(O2)C=CC(=C3)O)C",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC1=C(C(=O)N(N1C)c2ccccc2)N(C)C",
    "O=C(O)c1ccccc1Nc2cccc(C(F)(F)F)c2",
    "Clc1ccc(C(c2ccc(Cl)cc2)C(Cl)(Cl)Cl)cc1",
    "FC(F)(F)c1ccc(Nc2nccc(-c3cccnc3)n2)cc1",
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN4CCOCC4",
    "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc4nccc(-c5cccnc5)n4",
    "CCN(CC)CCNC(=O)c1c(C)[nH]c(C=C2C(=O)Nc3ccc(F)cc23)c1C",
    "CS(=O)(=O)c1ccc(-c2cc(C(F)(F)F)nn2-c3ccc(S(N)(=O)=O)cc3)cc1",
    "CC(C)c1c(C(=O)Nc2ccccc2)c(-c3ccccc3)c(-c4ccc(F)cc4)n1CCC(O)CC(O)CC(=O)O",
    "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc5ccc(F)cc5)CC2)cc1",
    "O=C1CCc2ccc(OCCCCN3CCN(c4cccc(Cl)c4Cl)CC3)cc2N1",
    "CN1CCC(=C2c3ccccc3CCc4cccnc24)CC1",
    "Clc1ccc2c(c1)C(=NCc3nncn3C2)c4ccccc4F",
    "CC1=NN(c2ccc(S(N)(=O)=O)cc2)C(=C1)c3ccc(C)cc3",
    "O=C(Nc1ccc(Cl)cc1)Nc2ccc(C(F)(F)F)c(Cl)c2",
    "COc1cc(Nc2c(C#N)cnc3cc(OCCCN4CCN(C)CC4)c(OC)cc23)c(Cl)cc1Cl",
    "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N4CCN(CCO)CC4)n1",
    "O=C1NC(=O)c2cc(-c3ccc(F)cc3)ccc21",
    "CC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CCOCC5)c([N+](=O)[O-])c4)c(Oc6cnc7[nH]ccc7c6)c3)CC2)=C(c8ccc(Cl)cc8)C1",
    "COc1ccc(-c2nc3ccccn3c2-c4CCN(C)CC4)cc1",
    "CC(C)(C)c1nc(-c2cccc(NS(=O)(=O)c3c(F)cccc3F)c2F)c(-c4ccnc(N)n4)s1",
    "Cn1cnc2c(F)c(Nc3ccc(Br)cc3Cl)c(C(=O)NOCCO)cc21",
    "O=C(C1CCCCC1)N2CC3C(=O)NCc4ccccc4C3C2",
    "CC1CCN(C(=O)CC#N)CC1N(C)c2ncnc3[nH]ccc23",
    "COc1cc(C2=NOC(C)(C2)c3ccc(Cl)cc3)ccc1N4CCOCC4",
    "O=C(O)c1cn(C2CC2)c3cc(N4CCNCC4)c(F)cc3c1=O",
    "CC1=C(CCN2CCC(c3noc4cc(F)ccc34)CC2)C(=O)N5CCCCC5=N1",
    "Nc1ncnc2c1ncn2C3OC(CO)C(O)C3O",
    "CC(O)c1ccccc1",
    "O=Cc1ccc(O)c(OC)c1",
    "CC(=O)c1ccc(F)cc1",
    "O=C(O)Cc1ccc(N)cc1",
    "c1ccc(-c2ccccc2)cc1",
    "C1CCNCC1",
    "C1CCOCC1",
    "c1ccoc1",
    "c1ccsc1",
    "c1cn[nH]c1",
    "c1cncnc1",
    "O=C1CCCCN1",
    "CC1=CC(=O)CC(C)(C)C1",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "CCOC(=O)C1=C(COCCN)NC(C)=C(C(=O)OC)C1c2ccccc2Cl",
    "CN(C)CCCN1c2ccccc2Sc3ccc(Cl)cc13",
    "O=C1CN=C(c2ccccc2)c3cc(Cl)ccc3N1",
    "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",
    "Cc1onc(-c2ccccc2)c1C(=O)NC3C4SC(C)(C)C(C(=O)O)N4C3=O",
]


class EncoderPropertyPredictor(nn.Module):
    """Multi-task pre-training wrapper around :class:`GraphEncoder`.

    Attaches a lightweight 2-layer MLP regression head on top of the graph
    embedding :math:`h_G` to predict molecular & 3D geometric properties. After
    training, the head is discarded and only ``self.encoder`` is saved for RL.
    """

    def __init__(self, encoder: GraphEncoder, out_dim: int):
        """Initialize the encoder wrapper and property-prediction head.

        Args:
            encoder (GraphEncoder): Hybrid GATv2 + GIN molecular graph encoder.
            out_dim (int): Number of regression targets per molecule.
        """
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(encoder.dim_h, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, data):
        """Compute property predictions and latent graph embeddings for a batch.

        Args:
            data (torch_geometric.data.Batch | Data): Batched molecular graphs.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``(pred, h_g)`` of shapes
            ``[B, out_dim]`` and ``[B, dim_h]``.
        """
        h_g = self.encoder(data)
        pred = self.head(h_g)
        return pred, h_g


def compute_molecular_targets(mol, custom_target=None):
    """Compute 2D drug-likeness and 3D MMFF94 geometric regression targets.

    Targets per molecule are:
    ``[QED, tanh(LogP / 5), min(TPSA / 150, 2.0), MMFF94_3D_valid, min(Rg_3D / 5, 2.0)]``
    optionally extended with a user-supplied bioactivity value ``custom_target``.

    Args:
        mol (Chem.Mol): Sanitized RDKit molecule.
        custom_target (float | None): Optional supervised bioactivity label
            (e.g., pIC50 or activity) for implicit target learning.

    Returns:
        tuple[list[float], torch.Tensor | None]: ``(targets, pos)`` where ``pos``
        holds the MMFF94 heavy-atom 3D coordinates (or ``None`` if 3D failed).
    """
    qed_val = float(QED.qed(mol))
    logp_norm = float(np.tanh(Crippen.MolLogP(mol) / 5.0))
    tpsa_norm = float(min(rdMolDescriptors.CalcTPSA(mol) / 150.0, 2.0))

    mmff_ok, pos = check_mmff94_3d(mol)
    mmff_flag = 1.0 if mmff_ok else 0.0
    if pos is not None and pos.size(0) > 1:
        # 3D radius of gyration captures spatial compactness of the conformer
        centroid = pos.mean(dim=0, keepdim=True)
        rg = float(torch.sqrt(((pos - centroid) ** 2).sum(dim=-1).mean()).item())
        rg_norm = min(rg / 5.0, 2.0)
    else:
        rg_norm = 0.0

    targets = [qed_val, logp_norm, tpsa_norm, mmff_flag, rg_norm]
    if custom_target is not None:
        targets.append(float(custom_target))
    return targets, pos


def load_smiles_records(data_path=None, smiles_col="smiles", target_col=None, max_mols=2000):
    """Load ``(smiles, optional_target)`` pairs from disk or the built-in corpus.

    Supports ``.csv``, ``.tsv``, and whitespace-delimited ``.smi``/``.txt`` files.
    Falls back to :data:`BUILTIN_DRUG_SMILES` when ``data_path`` is omitted.

    Args:
        data_path (str | None): Path to a molecule dataset file.
        smiles_col (str): Column header for SMILES strings in CSV/TSV files.
        target_col (str | None): Optional target bioactivity column name.
        max_mols (int): Upper bound on the number of records read from file.

    Returns:
        list[tuple[str, float | None]]: List of ``(smiles, target)`` tuples.
    """
    records = []
    if data_path is not None and os.path.isfile(data_path):
        ext = os.path.splitext(data_path)[1].lower()
        if ext in {".csv", ".tsv"}:
            delimiter = "\t" if ext == ".tsv" else ","
            with open(data_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f, delimiter=delimiter)
                field_map = {k.lower().strip(): k for k in (reader.fieldnames or [])}
                s_key = field_map.get(
                    smiles_col.lower(), reader.fieldnames[0] if reader.fieldnames else None
                )
                t_key = field_map.get(target_col.lower()) if target_col else None
                for row in reader:
                    smi = row.get(s_key, "").strip() if s_key else ""
                    if not smi:
                        continue
                    tgt = None
                    if t_key and row.get(t_key, "") != "":
                        try:
                            tgt = float(row[t_key])
                        except ValueError:
                            continue
                    records.append((smi, tgt))
                    if len(records) >= max_mols:
                        break
        else:
            with open(data_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    smi = parts[0]
                    tgt = None
                    if target_col is not None and len(parts) > 1:
                        try:
                            tgt = float(parts[1])
                        except ValueError:
                            tgt = None
                    records.append((smi, tgt))
                    if len(records) >= max_mols:
                        break
    else:
        records = [(smi, None) for smi in BUILTIN_DRUG_SMILES]
    return records


def build_encoder_dataset(
    records,
    allowed_atoms=None,
    augment_env_trajectories=True,
    num_env_samples=160,
    seed=42,
):
    """Build a deduplicated PyG dataset aligned with :class:`MolecularGraphEnv`.

    Filters molecules to ``allowed_atoms``, computes 2D/3D regression targets,
    featurizes via :func:`mol_to_pyg_data`, and optionally augments the dataset
    with intermediate molecular graphs sampled from random MDP rollouts so the
    encoder generalizes across both partial growing scaffolds and complete drugs.

    Args:
        records (list[tuple[str, float | None]]): Input ``(smiles, target)`` pairs.
        allowed_atoms (list[str] | None): Permitted element vocabulary.
        augment_env_trajectories (bool): Whether to sample additional intermediate
            MDP states when no custom bioactivity label is required.
        num_env_samples (int): Target number of unique intermediate MDP states to add.
        seed (int): Random seed for trajectory sampling.

    Returns:
        list[torch_geometric.data.Data]: Featurized graphs with target tensor ``data.y``.
    """
    if allowed_atoms is None:
        allowed_atoms = list(DEFAULT_ALLOWED_ATOMS)
    allowed_set = set(allowed_atoms)

    rng = np.random.RandomState(seed)
    has_custom_target = any(tgt is not None for _, tgt in records)
    dataset = []
    seen_smiles = set()

    for smi, tgt in records:
        if has_custom_target and tgt is None:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        # Ensure atom feature schema matches MolecularGraphEnv's allowed_atoms
        if any(atom.GetSymbol() not in allowed_set for atom in mol.GetAtoms()):
            continue
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        if can_smi in seen_smiles:
            continue
        seen_smiles.add(can_smi)

        try:
            targets, pos = compute_molecular_targets(mol, custom_target=tgt)
            data = mol_to_pyg_data(
                mol,
                allowed_atoms=allowed_atoms,
                cached_pos=pos,
                compute_3d=(pos is None),
            )
            data.y = torch.tensor([targets], dtype=torch.float32)
            dataset.append(data)
        except Exception:
            continue

    # Augment with intermediate & evolved MDP states when no external bioactivity label is required
    if augment_env_trajectories and not has_custom_target and num_env_samples > 0:
        seed_mols = [None]
        for smi, _ in records[:15]:
            m = Chem.MolFromSmiles(smi)
            if m is not None and m.GetNumAtoms() <= 28 and all(
                a.GetSymbol() in allowed_set for a in m.GetAtoms()
            ):
                seed_mols.append(smi)

        collected = 0
        attempts = 0
        while collected < num_env_samples and attempts < num_env_samples * 4:
            attempts += 1
            init_choice = seed_mols[attempts % len(seed_mols)]
            env = MolecularGraphEnv(
                mol_g=init_choice,
                max_atom=35,
                max_action=15,
                allowed_atoms=allowed_atoms,
            )
            env.reset(frame_work="pyg")
            for _ in range(rng.randint(2, 10)):
                rand_action = [
                    int(rng.randint(0, n)) for n in env.action_space.nvec
                ]
                _, _, done, _ = env.step(rand_action)
                mol_cur = env.get_final_mol()
                can_smi = Chem.MolToSmiles(mol_cur, isomericSmiles=True, canonical=True)
                if can_smi not in seen_smiles and mol_cur.GetNumAtoms() >= 2:
                    seen_smiles.add(can_smi)
                    try:
                        targets, pos = compute_molecular_targets(mol_cur)
                        data = mol_to_pyg_data(
                            mol_cur,
                            allowed_atoms=allowed_atoms,
                            cached_pos=pos,
                            compute_3d=(pos is None),
                        )
                        data.y = torch.tensor([targets], dtype=torch.float32)
                        dataset.append(data)
                        collected += 1
                        if collected >= num_env_samples:
                            break
                    except Exception:
                        pass
                if done:
                    break

    return dataset


def train_graph_encoder(
    data_path=None,
    smiles_col="smiles",
    target_col=None,
    chkpt_dir=DEFAULT_CHKPT_DIR,
    encoder_name="encoder_geom_sac",
    dim_h=128,
    heads=8,
    n_layers=1,
    epochs=40,
    batch_size=16,
    lr=1e-3,
    num_env_samples=160,
    seed=42,
    device=None,
    verbose=True,
):
    """Pre-train :class:`GraphEncoder` and save its best validation checkpoint.

    Optimizes MSE over 2D/3D molecular properties (plus an optional bioactivity
    target) combined with a mild per-dimension variance floor on :math:`h_G` to
    prevent ReLU representation collapse.

    Args:
        data_path (str | None): Optional CSV/TSV/SMI dataset path.
        smiles_col (str): SMILES column name for CSV/TSV files.
        target_col (str | None): Optional target activity column name.
        chkpt_dir (str): Destination checkpoint directory.
        encoder_name (str): Encoder checkpoint filename.
        dim_h (int): Graph embedding dimension (Table 2: ``128``).
        heads (int): Number of GATv2 attention heads (Table 2: ``8``).
        n_layers (int): Number of layers inside GATv2 and GIN blocks.
        epochs (int): Number of training epochs.
        batch_size (int): PyG mini-batch size.
        lr (float): Initial Adam learning rate.
        num_env_samples (int): Number of intermediate MDP trajectory graphs to sample.
        seed (int): Random seed for reproducibility.
        device (torch.device | None): Compute device (defaults to CUDA if available).
        verbose (bool): Whether to print training progress logs.

    Returns:
        tuple[GraphEncoder, dict[str, list[float]]]: Best trained ``GraphEncoder``
        in ``eval()`` mode and loss history dictionary (``train_loss``, ``val_loss``).

    Raises:
        RuntimeError: If fewer than 4 valid molecules remain after filtering.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = load_smiles_records(
        data_path=data_path,
        smiles_col=smiles_col,
        target_col=target_col,
    )
    dataset = build_encoder_dataset(
        records,
        allowed_atoms=DEFAULT_ALLOWED_ATOMS,
        augment_env_trajectories=(target_col is None),
        num_env_samples=num_env_samples,
        seed=seed,
    )
    if len(dataset) < 4:
        raise RuntimeError(f"Insufficient valid molecules ({len(dataset)}) to train GraphEncoder.")

    # Split 85% train / 15% validation
    random.shuffle(dataset)
    val_size = max(2, int(0.15 * len(dataset)))
    train_data = dataset[val_size:]
    val_data = dataset[:val_size]

    train_loader = DataLoader(train_data, batch_size=min(batch_size, len(train_data)), shuffle=True)
    val_loader = DataLoader(val_data, batch_size=min(batch_size, len(val_data)), shuffle=False)

    sample_graph = dataset[0]
    out_dim = int(sample_graph.y.size(-1))

    encoder = GraphEncoder(
        sample_graph,
        n_layers=n_layers,
        dim_h=dim_h,
        heads=heads,
        chkpt_dir=chkpt_dir,
        name=encoder_name,
    ).to(device)
    model = EncoderPropertyPredictor(encoder, out_dim=out_dim).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=6
    )

    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}

    if verbose:
        print(
            f"[GraphEncoder Pre-training] Molecules: {len(dataset)} "
            f"(train={len(train_data)}, val={len(val_data)}), "
            f"node_features={encoder.num_node_features}, heads={heads}, dim_h={dim_h}, targets={out_dim}"
        )

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        n_train = 0

        for batch in train_loader:
            batch = batch.to(device)
            pred, h_g = model(batch)
            reg_loss = F.mse_loss(pred, batch.y)

            # Variance floor prevents ReLU representation collapse across embedding dimensions
            if h_g.size(0) > 1:
                std_per_dim = torch.sqrt(h_g.var(dim=0, unbiased=False) + 1e-4)
                var_reg = F.relu(0.1 - std_per_dim).mean()
            else:
                var_reg = 0.0

            loss = reg_loss + 0.05 * var_reg
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_train_loss += reg_loss.item() * batch.num_graphs
            n_train += batch.num_graphs

        avg_train_loss = total_train_loss / max(1, n_train)

        # Validation pass (MSE on property predictions only)
        model.eval()
        total_val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                pred, _ = model(batch)
                v_loss = F.mse_loss(pred, batch.y)
                total_val_loss += v_loss.item() * batch.num_graphs
                n_val += batch.num_graphs

        avg_val_loss = total_val_loss / max(1, n_val)
        scheduler.step(avg_val_loss)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)

        # Save pure GraphEncoder state_dict whenever validation error reaches a new best
        if avg_val_loss <= best_val_loss:
            best_val_loss = avg_val_loss
            encoder.save_checkpoint()

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"Train MSE: {avg_train_loss:.5f} | Val MSE: {avg_val_loss:.5f} | "
                f"Best Val MSE: {best_val_loss:.5f}",
                flush=True,
            )

    # Reload best-performing weights before returning to caller
    encoder.load_checkpoint(map_location=device)
    encoder.eval()
    if verbose:
        print(f"[GraphEncoder Pre-training] Saved trained encoder checkpoint to: {encoder.chkpt_file}")
    return encoder, history


def parse_args():
    """Parse CLI arguments for standalone ``GraphEncoder`` pre-training.

    Returns:
        argparse.Namespace: Parsed command-line configuration options.
    """
    parser = argparse.ArgumentParser(
        description="Pre-train the Geom-SAC hybrid GATv2+GIN GraphEncoder for molecular state encoding."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Optional CSV/TSV/SMI file of molecules (uses built-in drug scaffold + MDP corpus if omitted).",
    )
    parser.add_argument("--smiles_col", type=str, default="smiles", help="SMILES column name for CSV/TSV.")
    parser.add_argument(
        "--target_col",
        type=str,
        default=None,
        help="Optional bioactivity column (e.g., pIC50 / activity) for target-specific implicit learning.",
    )
    parser.add_argument("--chkpt_dir", type=str, default=DEFAULT_CHKPT_DIR, help="Directory to save encoder checkpoint.")
    parser.add_argument("--encoder_name", type=str, default="encoder_geom_sac", help="Checkpoint filename.")
    parser.add_argument("--dim_h", type=int, default=128, help="Hidden embedding dimension (Table 2: 128).")
    parser.add_argument("--heads", type=int, default=8, help="Number of GATv2 attention heads (Table 2: 8).")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--num_env_samples", type=int, default=160, help="Number of intermediate MDP states to sample.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_graph_encoder(
        data_path=args.data_path,
        smiles_col=args.smiles_col,
        target_col=args.target_col,
        chkpt_dir=args.chkpt_dir,
        encoder_name=args.encoder_name,
        dim_h=args.dim_h,
        heads=args.heads,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_env_samples=args.num_env_samples,
        seed=args.seed,
    )
