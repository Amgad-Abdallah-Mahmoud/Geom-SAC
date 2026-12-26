import copy

import networkx as nx
import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED
from torch.nn.functional import one_hot
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx, to_networkx

RDLogger.DisableLog("rdApp.*")

DEFAULT_ALLOWED_ATOMS = ["C", "Cl", "F", "I", "K", "N", "Na", "O", "S", "Br"]
DEFAULT_BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]


def convert_radical_electrons_to_hydrogens(mol):
    """Convert any free radical electrons on atoms into explicit hydrogens."""
    m = copy.deepcopy(mol)
    m.UpdatePropertyCache(strict=False)
    if Descriptors.NumRadicalElectrons(m) == 0:
        return m
    for a in m.GetAtoms():
        num_radical_e = a.GetNumRadicalElectrons()
        if num_radical_e > 0:
            a.SetNumRadicalElectrons(0)
            a.SetNumExplicitHs(a.GetNumExplicitHs() + num_radical_e)
    m.UpdatePropertyCache(strict=False)
    return m


def get_final_mols(m):
    """Return the largest connected molecular fragment from a molecule."""
    mols = list(Chem.rdmolops.GetMolFrags(m, asMols=True, sanitizeFrags=False))
    if not mols:
        return m
    mols.sort(reverse=True, key=lambda frag: frag.GetNumAtoms())
    largest = copy.deepcopy(mols[0])
    largest.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(largest, catchErrors=True)
    return largest


def check_mmff94_3d(mol, max_iters=200, seed=42):
    """
    Validate 3D embeddability and MMFF94 force-field convergence.
    Returns (converged: bool, heavy_atom_positions: Optional[torch.Tensor]).
    """
    try:
        rw = Chem.RWMol(copy.deepcopy(mol))
        if Chem.SanitizeMol(rw, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
            return False, None
        num_heavy = rw.GetNumAtoms()
        if num_heavy == 0:
            return False, None
        m3 = Chem.AddHs(rw)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.useRandomCoords = False
        params.maxIterations = 30
        embed_res = AllChem.EmbedMolecule(m3, params)
        if embed_res != 0 or m3.GetNumConformers() == 0:
            return False, None
        if not AllChem.MMFFHasAllMoleculeParams(m3):
            return False, None
        opt_res = AllChem.MMFFOptimizeMolecule(m3, maxIters=max_iters)
        if opt_res != 0:
            return False, None
        conf = m3.GetConformer()
        pos = torch.tensor(conf.GetPositions()[:num_heavy], dtype=torch.float32)
        return True, pos
    except Exception:
        return False, None


def mol_to_pyg_data(
    mol,
    allowed_atoms=None,
    possible_bond_types=None,
    cached_pos=None,
    compute_3d=True,
):
    """
    Convert an RDKit Mol/RWMol into a PyTorch Geometric Data object using the
    exact Geom-SAC node (17-dim by default) and bond (4-dim) feature schema.
    """
    if allowed_atoms is None:
        allowed_atoms = DEFAULT_ALLOWED_ATOMS
    if possible_bond_types is None:
        possible_bond_types = DEFAULT_BOND_TYPES

    mol_ob = copy.deepcopy(mol)
    mol_ob.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol_ob)
    Chem.SanitizeMol(
        mol_ob,
        sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
        catchErrors=True,
    )
    mol_ob.UpdatePropertyCache(strict=False)

    atom_types = list(allowed_atoms)
    types = {sym: idx for idx, sym in enumerate(atom_types)}
    bonds = {bt: idx for idx, bt in enumerate(possible_bond_types[:4])}

    num_atoms = mol_ob.GetNumAtoms()
    type_idx = []
    atomic_number = []
    aromatic = []
    sp = []
    sp2 = []
    sp3 = []
    num_hs = []
    atom_degree = []

    for atom in mol_ob.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in types:
            raise ValueError(f"Atom symbol '{symbol}' is not in allowed_atoms={atom_types}")
        type_idx.append(types[symbol])
        atomic_number.append(atom.GetAtomicNum())
        aromatic.append(1 if atom.GetIsAromatic() else 0)
        hybridization = atom.GetHybridization()
        sp.append(1 if hybridization == Chem.rdchem.HybridizationType.SP else 0)
        sp2.append(1 if hybridization == Chem.rdchem.HybridizationType.SP2 else 0)
        sp3.append(1 if hybridization == Chem.rdchem.HybridizationType.SP3 else 0)
        num_hs.append(float(atom.GetTotalNumHs(includeNeighbors=True)))
        atom_degree.append(float(atom.GetDegree()))

    if cached_pos is not None and cached_pos.size(0) == num_atoms:
        pos = cached_pos.clone()
        stereo_ok = True
    elif compute_3d:
        stereo_ok, pos = check_mmff94_3d(mol_ob)
        if pos is None:
            pos = torch.zeros((num_atoms, 3), dtype=torch.float32)
    else:
        stereo_ok = True
        pos = torch.zeros((num_atoms, 3), dtype=torch.float32)

    row, col, edge_type = [], [], []
    for bond in mol_ob.GetBonds():
        bt = bond.GetBondType()
        if bt not in bonds:
            continue
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        row += [start, end]
        col += [end, start]
        edge_type += 2 * [bonds[bt]]

    if len(row) > 0:
        edge_index = torch.tensor([row, col], dtype=torch.long)
        edge_type_t = torch.tensor(edge_type, dtype=torch.long)
        edge_attr = one_hot(edge_type_t, num_classes=len(possible_bond_types[:4])).to(torch.float32)
        perm = (edge_index[0] * num_atoms + edge_index[1]).argsort()
        edge_index = edge_index[:, perm]
        edge_attr = edge_attr[perm]
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, len(possible_bond_types[:4])), dtype=torch.float32)

    x1 = one_hot(torch.tensor(type_idx, dtype=torch.long), num_classes=len(types)).to(torch.float32)
    x2 = (
        torch.tensor(
            [atomic_number, aromatic, sp, sp2, sp3, num_hs, atom_degree],
            dtype=torch.float32,
        )
        .t()
        .contiguous()
    )
    x = torch.cat([x1, x2], dim=-1)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, pos=pos)
    data.stereo_ok = stereo_ok
    return data


def mol_to_nx(mol):
    G = nx.Graph()
    for atom in mol.GetAtoms():
        G.add_node(
            atom.GetIdx(),
            atomic_num=atom.GetAtomicNum(),
            formal_charge=atom.GetFormalCharge(),
            chiral_tag=atom.GetChiralTag(),
            hybridization=atom.GetHybridization(),
            num_explicit_hs=atom.GetNumExplicitHs(),
            is_aromatic=atom.GetIsAromatic(),
        )
    for bond in mol.GetBonds():
        G.add_edge(
            bond.GetBeginAtomIdx(),
            bond.GetEndAtomIdx(),
            bond_type=bond.GetBondType(),
        )
    return G


def nx_to_mol(G):
    mol = Chem.RWMol()
    atomic_nums = nx.get_node_attributes(G, "atomic_num")
    chiral_tags = nx.get_node_attributes(G, "chiral_tag")
    formal_charges = nx.get_node_attributes(G, "formal_charge")
    node_is_aromatics = nx.get_node_attributes(G, "is_aromatic")
    node_hybridizations = nx.get_node_attributes(G, "hybridization")
    num_explicit_hss = nx.get_node_attributes(G, "num_explicit_hs")
    node_to_idx = {}
    for node in G.nodes():
        a = Chem.Atom(atomic_nums[node])
        a.SetChiralTag(chiral_tags[node])
        a.SetFormalCharge(formal_charges[node])
        a.SetIsAromatic(node_is_aromatics[node])
        a.SetHybridization(node_hybridizations[node])
        a.SetNumExplicitHs(num_explicit_hss[node])
        idx = mol.AddAtom(a)
        node_to_idx[node] = idx

    bond_types = nx.get_edge_attributes(G, "bond_type")
    for first, second in G.edges():
        mol.AddBond(node_to_idx[first], node_to_idx[second], bond_types[first, second])

    Chem.SanitizeMol(mol)
    return mol


def graph_featurizer(pyg_data):
    g = to_networkx(pyg_data, node_attrs=["x"], edge_attrs=["edge_attr"])
    node_degree = [deg for _, deg in nx.degree(g)]
    eig_centrality = [
        round(val, 2) for val in nx.eigenvector_centrality_numpy(g).values()
    ]

    for i in range(len(g.nodes)):
        g.nodes[i]["x"] = list(g.nodes[i]["x"]) + [
            float(node_degree[i]),
            float(f"{eig_centrality[i]:.2f}"),
        ]

    data = from_networkx(g)
    for attr in ("y", "pos", "z", "name", "idx"):
        if hasattr(pyg_data, attr):
            setattr(data, attr, getattr(pyg_data, attr))
    return data


def plot_learning_curve(x, scores, figure_file):
    import matplotlib.pyplot as plt

    running_avg = np.zeros(len(scores))
    for i in range(len(running_avg)):
        running_avg[i] = np.mean(scores[max(0, i - 100) : (i + 1)])
    plt.figure()
    plt.plot(x, running_avg)
    plt.title("Running average of previous 100 scores")
    plt.savefig(figure_file)
    plt.close()
