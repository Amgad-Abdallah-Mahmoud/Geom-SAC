"""Molecular Graph Markov Decision Process (MDP) environment for Geom-SAC.

Implements the Gymnasium-compatible molecular generation and lead-optimization
environment described in Section III-A of the *IEEE Access* paper, supporting:
- Multi-discrete graph modification actions ``(a0, a1, a2, a3, a4)``.
- Strict RDKit valency, chemical sanitization, and 3D MMFF94 embeddability checks.
- QED reward shaping (Eq. 3) and optional radius-2 Morgan Tanimoto similarity
  biasing toward a reference active compound.
"""

import copy
from abc import ABC

import gymnasium as gym
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, QED, rdFingerprintGenerator

try:
    from .utils import (
        DEFAULT_ALLOWED_ATOMS,
        DEFAULT_BOND_TYPES,
        check_mmff94_3d,
        convert_radical_electrons_to_hydrogens,
        get_final_mols,
        mol_to_pyg_data,
    )
except ImportError:
    from utils import (
        DEFAULT_ALLOWED_ATOMS,
        DEFAULT_BOND_TYPES,
        check_mmff94_3d,
        convert_radical_electrons_to_hydrogens,
        get_final_mols,
        mol_to_pyg_data,
    )


class MolecularGraphEnv(gym.Env, ABC):
    """Gymnasium MDP environment for 3D-valid molecular graph generation & optimization.

    Action space is a 5-tuple ``MultiDiscrete([|A|, max_atom, max_atom, |B|, 4])``:
    - ``a0``: Atom type index from ``allowed_atoms``.
    - ``a1``, ``a2``: Atom node indices in ``[0, max_atom - 1]``.
    - ``a3``: Bond type index (SINGLE, DOUBLE, TRIPLE, AROMATIC).
    - ``a4``: Graph operation (0: add bond/atom, 1: alter bond, 2: remove bond,
      3: connect fragments heuristic).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        mol_g=None,
        max_atom=35,
        reward_type="qed",
        min_action=21,
        max_action=130,
        allowed_atoms=None,
        reference_mol=None,
        target_sim=None,
        max_invalid_ratio=0.4,
        max_worse_steps=6,
    ):
        """Initialize the molecular graph environment.

        Args:
            mol_g (str | Chem.Mol | None): Starting molecule as SMILES or RDKit
                ``Mol`` for scaffold/lead optimization, or ``None`` for *de novo*
                generation from a random 2-atom seed (Task a).
            max_atom (int): Maximum heavy-atom limit per molecule.
            reward_type (str): Primary optimization objective (``"qed"``).
            min_action (int): Minimum steps before max-atom termination triggers.
            max_action (int): Maximum steps per episode.
            allowed_atoms (list[str] | None): Permitted element symbols (defaults
                to :data:`DEFAULT_ALLOWED_ATOMS`).
            reference_mol (str | Chem.Mol | None): Optional active reference
                molecule for similarity-guided lead optimization (Task c).
            target_sim (float | None): Desired Morgan Tanimoto similarity in ``(0, 1]``.
            max_invalid_ratio (float): Fraction of ``max_action`` invalid actions
                that triggers early termination (Algorithm 1 Line 7).
            max_worse_steps (int): Consecutive QED-worsening valid steps before
                early-stopping the trajectory and retaining the best evolved molecule.

        Raises:
            ValueError: If ``mol_g`` is an unparseable SMILES or unsupported type.
        """
        super().__init__()
        if allowed_atoms is None:
            allowed_atoms = list(DEFAULT_ALLOWED_ATOMS)

        self.allowed_atoms = list(allowed_atoms)
        self.possible_atom_types = np.array(self.allowed_atoms)
        self.possible_bond_types = np.array(DEFAULT_BOND_TYPES, dtype=object)

        self.reward_type = reward_type
        self.min_action = int(min_action)
        self.max_action = int(max_action)
        self.max_atom = int(max_atom)
        self.max_invalid_ratio = float(max_invalid_ratio)
        self.max_worse_steps = int(max_worse_steps)

        # Preserve an immutable template of the initial molecule so reset() restores cleanly
        if mol_g is None:
            self._init_mol_template = None
        elif isinstance(mol_g, str):
            parsed = Chem.MolFromSmiles(mol_g)
            if parsed is None:
                raise ValueError(f"Invalid initial SMILES string: {mol_g}")
            self._init_mol_template = parsed
        elif isinstance(mol_g, Chem.rdchem.Mol):
            self._init_mol_template = copy.deepcopy(mol_g)
        else:
            raise ValueError(f"Unsupported mol_g type: {type(mol_g)}")

        if isinstance(reference_mol, str):
            reference_mol = Chem.MolFromSmiles(reference_mol)
        self.reference_mol = copy.deepcopy(reference_mol) if reference_mol is not None else None
        self.target_sim = float(target_sim) if target_sim is not None else None

        # Precompute reference radius-2 Morgan fingerprint once for fast step evaluations
        self._fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self._ref_fp = (
            self._fp_gen.GetFingerprint(self.reference_mol)
            if self.reference_mol is not None
            else None
        )

        # MMFF94-compatible organic subset within allowed_atoms for de novo seed initialization
        self._seed_atom_indices = [
            idx
            for idx, sym in enumerate(self.allowed_atoms)
            if sym in {"C", "N", "O", "S", "F", "Cl", "Br", "I"}
        ] or [0]

        self.action_space = gym.spaces.MultiDiscrete(
            [
                len(self.possible_atom_types),
                self.max_atom,
                self.max_atom,
                len(self.possible_bond_types),
                4,
            ]
        )

        self.counter = 0
        self.invalid_actions = 0
        self.worse_steps = 0
        self.reward_step = 0.0
        self.stop = False
        self._cached_pos = None
        self._best_pos = None

        self.mol_g = self._build_initial_mol()
        self.total_bonds = self.mol_g.GetNumBonds()
        self.init_qed = self._safe_qed(self.mol_g)
        self.prev_qed = self.init_qed
        self.best_qed = self.init_qed
        self.best_mol = copy.deepcopy(self.mol_g)

    def _build_initial_mol(self):
        """Construct a fresh starting ``Chem.RWMol`` for a new episode.

        If ``_init_mol_template`` is set, returns a sanitized deep copy of it;
        otherwise creates a 2-atom seed consisting of a carbon bonded to a random
        MMFF94-compatible atom (Section IV-a).

        Returns:
            Chem.RWMol: Initialized editable molecule.
        """
        if self._init_mol_template is not None:
            mol = Chem.RWMol(copy.deepcopy(self._init_mol_template))
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(mol, catchErrors=True)
            return mol

        # Section IV(a): De novo generation starts from a carbon atom connected to a random atom
        mol = Chem.RWMol()
        c_symbol = "C" if "C" in self.allowed_atoms else self.allowed_atoms[0]
        second_idx = int(np.random.choice(self._seed_atom_indices))
        second_symbol = self.allowed_atoms[second_idx]
        mol.AddAtom(Chem.Atom(c_symbol))
        mol.AddAtom(Chem.Atom(second_symbol))

        if second_symbol in {"C", "N", "O", "S"}:
            bond_choices = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE]
            bond_order = bond_choices[int(np.random.randint(len(bond_choices)))]
        else:
            bond_order = Chem.rdchem.BondType.SINGLE
        mol.AddBond(0, 1, order=bond_order)
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol, catchErrors=True)
        return mol

    def _canonical_smiles(self, mol):
        """Return canonical isomeric SMILES for a valid molecule, or ``""`` if invalid.

        Args:
            mol (Chem.Mol): Molecule to canonicalize.

        Returns:
            str: Canonical SMILES string or empty string on sanitization failure.
        """
        try:
            m = convert_radical_electrons_to_hydrogens(mol)
            if Chem.SanitizeMol(m, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
                return ""
            return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
        except Exception:
            return ""

    def _safe_qed(self, mol):
        """Compute RDKit QED safely, returning ``0.0`` if sanitization fails.

        Args:
            mol (Chem.Mol): Molecule to score.

        Returns:
            float: Quantitative Estimate of Drug-likeness in ``[0.0, 1.0]``.
        """
        try:
            m = convert_radical_electrons_to_hydrogens(mol)
            if Chem.SanitizeMol(m, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
                return 0.0
            return float(QED.qed(m))
        except Exception:
            return 0.0

    def reset(self, frame_work="pyg", seed=None, options=None):
        """Reset the environment to its initial molecule and clear episode counters.

        Args:
            frame_work (str): Graph framework format (``"pyg"`` or ``"dgl"``).
            seed (int | None): Optional NumPy RNG seed.
            options (dict | None): Unused Gymnasium options placeholder.

        Returns:
            torch_geometric.data.Data | dgl.DGLGraph: Initial graph observation.
        """
        if seed is not None:
            np.random.seed(seed)

        self.mol_g = self._build_initial_mol()
        self.total_bonds = self.mol_g.GetNumBonds()
        self.counter = 0
        self.invalid_actions = 0
        self.worse_steps = 0
        self.reward_step = 0.0
        self.stop = False

        # Cache initial 3D coordinates and baseline QED for trajectory tracking
        _, pos = check_mmff94_3d(self.mol_g)
        self._cached_pos = pos
        self.init_qed = self._safe_qed(self.mol_g)
        self.prev_qed = self.init_qed
        self.best_qed = self.init_qed
        self.best_mol = copy.deepcopy(self.mol_g)
        self._best_pos = pos

        return self.get_observation(frame_work=frame_work)

    def step(self, action):
        """Execute one multi-discrete graph modification step and return the MDP transition.

        Maps out-of-range node indices to legal indices with a penalty, validates
        valency, sanitization, connectivity, and 3D MMFF94 convergence before
        accepting or rolling back the edit, computes the Markovian step reward
        (plus terminal reward when done), and returns the next graph observation.

        Args:
            action (Sequence[int]): 5-element multi-discrete action ``[a0, a1, a2, a3, a4]``.

        Returns:
            tuple[Data, float, bool, dict]: ``(observation, reward, done, info)``.
        """
        info = {}
        mol_old = copy.deepcopy(self.mol_g)
        old_pos = self._cached_pos
        old_smiles = self._canonical_smiles(mol_old)
        old_n = mol_old.GetNumAtoms()
        init_num_frags = len(Chem.GetMolFrags(mol_old))

        # Per-transition Markovian step reward (never accumulate across steps)
        reward_step = 0.0
        illegal_mapped = False

        a0 = int(action[0])
        a1 = int(action[1])
        a2 = int(action[2])
        a3 = int(action[3])
        a4 = int(action[4])

        # Apply the selected molecular graph operation (Section III-A.3-6)
        try:
            if a4 == 0:
                # Section III-A.3: Adding a bond (ring closure) or attaching new atom a0
                if a1 < old_n and a2 < old_n and a1 != a2:
                    if self.mol_g.GetBondBetweenAtoms(a1, a2) is None:
                        self._add_bond(action, a1, a2)
                    elif old_n < self.max_atom:
                        self._add_atom(a0)
                        self._add_bond(action, a1, old_n)
                    else:
                        illegal_mapped = True
                elif (a1 < old_n <= a2 or a2 < old_n <= a1) and old_n < self.max_atom:
                    anchor = a1 if a1 < old_n else a2
                    oob = a2 if a1 < old_n else a1
                    if oob > old_n:
                        illegal_mapped = True
                    self._add_atom(a0)
                    self._add_bond(action, anchor, old_n)
                else:
                    # Remap illegal index pairs to a valid attachment or bond addition
                    illegal_mapped = True
                    if old_n < self.max_atom and old_n >= 1:
                        anchor = a1 % old_n
                        self._add_atom(a0)
                        self._add_bond(action, anchor, old_n)
                    elif old_n >= 2:
                        u = a1 % old_n
                        v = (a2 if (a2 % old_n) != u else (u + 1)) % old_n
                        self._add_bond(action, u, v)

            elif a4 == 1:
                # Section III-A.4: Altering bond type (or creating bond if absent)
                if a1 < old_n and a2 < old_n and a1 != a2:
                    node_1, node_2 = a1, a2
                else:
                    illegal_mapped = True
                    if old_n >= 2:
                        node_1 = min(a1, old_n - 1)
                        node_2 = a2 if (a2 < old_n and a2 != node_1) else ((node_1 + 1) % old_n)
                    else:
                        node_1, node_2 = None, None
                if node_1 is not None:
                    self._alter_bond(action, node_1, node_2)

            elif a4 == 2:
                # Section III-A.5: Removing a bond and pruning any detached degree-0 atom
                if a1 < old_n and a2 < old_n and a1 != a2:
                    node_1, node_2 = a1, a2
                else:
                    illegal_mapped = True
                    if old_n >= 2:
                        node_1 = min(a1, old_n - 1)
                        node_2 = a2 if (a2 < old_n and a2 != node_1) else ((node_1 + 1) % old_n)
                    else:
                        node_1, node_2 = None, None
                if node_1 is not None:
                    removed = self._remove_bond(node_1, node_2)
                    if not removed:
                        illegal_mapped = True
                    else:
                        self._prune_isolated_atoms()

            elif a4 == 3:
                # Section III-A.6: Heuristic connection of fragments maximizing QED & 3D validity
                if len(Chem.GetMolFrags(self.mol_g)) > 1:
                    self.mol_g = self._connect_mol_frags()
                elif old_n < self.max_atom:
                    self._add_atom(a0)
                    self.mol_g = self._connect_mol_frags()
                else:
                    illegal_mapped = True
        except Exception:
            illegal_mapped = True
            self.mol_g = copy.deepcopy(mol_old)

        if illegal_mapped:
            reward_step -= 0.5 / self.max_action

        # Validate modified molecular graph BEFORE deciding whether to accept or revert
        no_isolated = (self.mol_g.GetNumAtoms() <= 1) or all(
            atom.GetDegree() > 0 for atom in self.mol_g.GetAtoms()
        )
        curr_num_frags = len(Chem.GetMolFrags(self.mol_g))
        conn_ok = curr_num_frags <= max(1, init_num_frags)
        valency_ok = self.check_valency()
        chem_valid_ok = self.check_chemical_validity()

        if no_isolated and conn_ok and valency_ok and chem_valid_ok:
            stereo_ok, new_pos = check_mmff94_3d(self.mol_g)
        else:
            stereo_ok, new_pos = False, None

        if valency_ok and chem_valid_ok and no_isolated and conn_ok and stereo_ok:
            new_smiles = self._canonical_smiles(self.mol_g)
            if new_smiles == "" or new_smiles == old_smiles:
                # Action resulted in no structural change (no-op)
                self.mol_g = mol_old
                self._cached_pos = old_pos
                self.invalid_actions += 1
                reward_step -= 1.0 / self.max_action
            else:
                if illegal_mapped:
                    self.invalid_actions += 1
                self._cached_pos = new_pos

                # Step validity + valency + MMFF94 3D bonus
                reward_step += 2.0 / self.max_action

                # Eq. (3) QED step reward + potential-based QED improvement shaping
                new_qed = self._safe_qed(self.mol_g)
                qed_term = np.clip(1.5 - np.sqrt(1.0 / (new_qed + 1e-4)), -2.0, 0.5) / 20.0
                reward_step += float(qed_term) + 0.5 * float(new_qed - self.prev_qed)

                if new_qed < self.prev_qed - 1e-4:
                    self.worse_steps += 1
                else:
                    self.worse_steps = 0

                if new_qed >= self.best_qed:
                    self.best_qed = new_qed
                    self.best_mol = copy.deepcopy(self.mol_g)
                    self._best_pos = new_pos
                self.prev_qed = new_qed

                # Similarity step reward when biasing toward a reference active molecule
                if self._ref_fp is not None and self.target_sim is not None:
                    sim_score = self.get_similarity()
                    sim_term = np.clip(1.5 - np.sqrt(1.0 / (sim_score + 1e-4)), -2.0, 0.5) / 20.0
                    reward_step += float(sim_term)
        else:
            # Revert invalid or non-3D-embeddable modification and penalize
            self.mol_g = mol_old
            self._cached_pos = old_pos
            self.invalid_actions += 1
            reward_step -= 2.0 / self.max_action

        self.counter += 1
        self.reward_step = reward_step

        # Algorithm 1 Line 7 & Section III-A terminal conditions
        max_invalid = max(1, int(self.max_action * self.max_invalid_ratio))
        reached_max_steps = self.counter >= self.max_action
        reached_max_invalid = self.invalid_actions >= max_invalid
        reached_max_atoms = (
            self.mol_g.GetNumAtoms() >= self.max_atom
            and self.counter >= min(self.min_action, self.max_action)
        )
        too_many_worse = self.worse_steps >= self.max_worse_steps

        done = bool(
            self.stop
            or reached_max_steps
            or reached_max_invalid
            or reached_max_atoms
            or too_many_worse
        )
        self.stop = done

        if done:
            # Section III-A: If evolution is early-stopped after consecutive worsening steps,
            # retain the best 3D-valid molecule evolved along the episode trajectory.
            if too_many_worse and self.best_mol is not None:
                self.mol_g = copy.deepcopy(self.best_mol)
                self._cached_pos = self._best_pos

            chem_ok = self.check_chemical_validity()
            val_ok = self.check_valency()
            geom_ok = self._cached_pos is not None or self.check_stereo()

            reward_valid = 0.5 if (chem_ok and val_ok) else -2.0
            reward_geom = 0.5 if geom_ok else -2.0
            reward_qed = 0.0
            reward_sim = 0.0

            if chem_ok:
                final_mol = self.get_final_mol()
                reward_qed = float(QED.qed(final_mol))
                if self._ref_fp is not None and self.target_sim is not None:
                    reward_sim = float(self.get_similarity(mol=final_mol))

            valid_step_ratio = max(
                0.0, 1.0 - (self.invalid_actions / float(max(1, self.counter)))
            )
            reward_final = reward_valid + reward_geom
            if self.reward_type == "qed":
                # Centered at paper's 0.44 threshold (Section III-A.7) + net improvement over initial scaffold
                reward_final += 4.0 * (reward_qed - 0.44) + 3.0 * (reward_qed - self.init_qed)
            if self._ref_fp is not None and self.target_sim is not None:
                reward_final += 2.0 * (reward_sim - 0.44)

            if reward_final > 0:
                reward_final *= 0.4 + 0.6 * valid_step_ratio
            if reached_max_invalid:
                reward_final -= 1.0

            reward = float(reward_step + reward_final)
            info["reward_valid"] = reward_valid
            info["reward_qed"] = reward_qed
            info["reward_structure"] = reward_geom
            info["reward_similarity"] = reward_sim
            info["final_stat"] = reward_final
            info["reward"] = reward
            info["stop"] = self.stop
        else:
            reward = float(reward_step)

        ob = self.get_observation()
        return ob, reward, done, info

    def _add_atom(self, atom_id):
        """Append a new atom of type ``possible_atom_types[atom_id]`` to ``self.mol_g``.

        Args:
            atom_id (int): Index into ``self.possible_atom_types``.
        """
        atom_symbol = str(self.possible_atom_types[int(atom_id)])
        self.mol_g = Chem.RWMol(self.mol_g)
        self.mol_g.AddAtom(Chem.Atom(atom_symbol))

    def _add_bond(self, action, node_id_1, node_id_2):
        """Add a new covalent bond between two distinct atoms if none already exists.

        Args:
            action (Sequence[int]): Multi-discrete action whose index ``3`` selects bond order.
            node_id_1 (int): First atom index.
            node_id_2 (int): Second atom index.

        Returns:
            bool: ``True`` if a bond was added, ``False`` if identical atoms or bond exists.
        """
        if int(node_id_1) == int(node_id_2):
            return False
        bond_type = self.possible_bond_types[int(action[3])]
        bond = self.mol_g.GetBondBetweenAtoms(int(node_id_1), int(node_id_2))
        if bond is not None:
            return False
        self.mol_g.AddBond(int(node_id_1), int(node_id_2), order=bond_type)
        return True

    def _alter_bond(self, action, node_id_1, node_id_2):
        """Modify an existing bond's order, or create a new bond if none exists.

        Args:
            action (Sequence[int]): Multi-discrete action whose index ``3`` selects bond order.
            node_id_1 (int): First atom index.
            node_id_2 (int): Second atom index.

        Returns:
            bool: ``True`` if the bond was updated/created, ``False`` for self-loops.
        """
        if int(node_id_1) == int(node_id_2):
            return False
        bond_type = self.possible_bond_types[int(action[3])]
        bond = self.mol_g.GetBondBetweenAtoms(int(node_id_1), int(node_id_2))
        if bond is not None:
            bond.SetBondType(bond_type)
        else:
            self.mol_g.AddBond(int(node_id_1), int(node_id_2), order=bond_type)
        return True

    def _remove_bond(self, node_id_1, node_id_2):
        """Remove an existing bond between two atoms if present.

        Args:
            node_id_1 (int): First atom index.
            node_id_2 (int): Second atom index.

        Returns:
            bool: ``True`` if an existing bond was removed, ``False`` otherwise.
        """
        if int(node_id_1) == int(node_id_2):
            return False
        bond = self.mol_g.GetBondBetweenAtoms(int(node_id_1), int(node_id_2))
        if bond is not None:
            self.mol_g.RemoveBond(int(node_id_1), int(node_id_2))
            return True
        return False

    def _prune_isolated_atoms(self):
        """Remove degree-0 isolated single atoms when the main graph still has bonded atoms."""
        if self.mol_g.GetNumAtoms() <= 1:
            return
        # Remove from highest index downward so lower atom indices remain stable
        isolated = sorted(
            [a.GetIdx() for a in self.mol_g.GetAtoms() if a.GetDegree() == 0],
            reverse=True,
        )
        if 0 < len(isolated) < self.mol_g.GetNumAtoms():
            rw = Chem.RWMol(self.mol_g)
            for idx in isolated:
                rw.RemoveAtom(idx)
            self.mol_g = rw

    def _connect_mol_frags(self):
        """Connect disconnected fragments at open-valence sites to maximize QED and 3D validity.

        Implements the heuristic linking action described in Section III-A.6 of
        the paper. Chemically valid candidate bonds are first ranked by QED and
        then filtered for 3D MMFF94 convergence in descending QED order.

        Returns:
            Chem.RWMol: Single connected, sanitized molecule (or largest fragment
            fallback if no open-valence bond is chemically feasible).
        """
        pt = Chem.GetPeriodicTable()
        cur_mol = Chem.RWMol(copy.deepcopy(self.mol_g))
        cur_mol.UpdatePropertyCache(strict=False)
        frags = Chem.GetMolFrags(cur_mol)
        if len(frags) <= 1:
            return cur_mol

        candidate_bonds = [
            Chem.rdchem.BondType.SINGLE,
            Chem.rdchem.BondType.DOUBLE,
            Chem.rdchem.BondType.TRIPLE,
        ]

        while len(frags) > 1:
            cur_mol.UpdatePropertyCache(strict=False)
            open_atoms = set()
            for atom in cur_mol.GetAtoms():
                default_val = pt.GetDefaultValence(atom.GetAtomicNum())
                max_val = max(pt.GetValenceList(atom.GetAtomicNum()))
                target_val = max(default_val, max_val)
                if hasattr(Chem, "ValenceType"):
                    exp_val = atom.GetValence(Chem.ValenceType.EXPLICIT)
                else:
                    exp_val = atom.GetExplicitValence()
                if exp_val < target_val:
                    open_atoms.add(atom.GetIdx())

            frag_a = [idx for idx in frags[0] if idx in open_atoms]
            frag_b = [idx for idx in frags[1] if idx in open_atoms]
            if not frag_a or not frag_b:
                return Chem.RWMol(get_final_mols(cur_mol))

            # Enumerate up to 24 cross-fragment atom pairs x 3 bond orders
            scored_candidates = []
            pair_count = 0
            for u in frag_a:
                for v in frag_b:
                    if pair_count >= 24:
                        break
                    pair_count += 1
                    for bt in candidate_bonds:
                        cand = Chem.RWMol(copy.deepcopy(cur_mol))
                        cand.AddBond(int(u), int(v), order=bt)
                        if (
                            Chem.SanitizeMol(cand, catchErrors=True)
                            == Chem.SanitizeFlags.SANITIZE_NONE
                        ):
                            try:
                                cand_full = convert_radical_electrons_to_hydrogens(cand)
                                Chem.SanitizeMol(cand_full, catchErrors=True)
                                q_val = float(QED.qed(cand_full))
                                scored_candidates.append((q_val, cand))
                            except Exception:
                                continue
                if pair_count >= 24:
                    break

            if not scored_candidates:
                return Chem.RWMol(get_final_mols(cur_mol))

            # Select the highest-QED candidate that also converges under MMFF94 in 3D
            scored_candidates.sort(key=lambda item: item[0], reverse=True)
            chosen = None
            for _, cand in scored_candidates[:8]:
                if len(Chem.GetMolFrags(cand)) == 1:
                    ok, _ = check_mmff94_3d(cand)
                    if ok:
                        chosen = cand
                        break
                else:
                    chosen = cand
                    break

            if chosen is None:
                chosen = scored_candidates[0][1]
            cur_mol = chosen
            frags = Chem.GetMolFrags(cur_mol)

        Chem.SanitizeMol(cur_mol, catchErrors=True)
        return cur_mol

    def get_num_atoms(self):
        """Return the number of heavy atoms in the current molecular graph."""
        return self.mol_g.GetNumAtoms()

    def get_num_bonds(self):
        """Return the number of covalent bonds in the current molecular graph."""
        return self.mol_g.GetNumBonds()

    def check_chemical_validity(self):
        """Check full RDKit chemical sanitization and SMILES round-trip validity.

        Note:
            ``Chem.SanitizeMol`` returns ``SanitizeFlags.SANITIZE_NONE`` (``0``)
            upon success; comparing directly against ``SANITIZE_NONE`` avoids
            treating valid molecules as falsy.

        Returns:
            bool: ``True`` if the molecule sanitizes cleanly and round-trips via SMILES.
        """
        try:
            m = convert_radical_electrons_to_hydrogens(self.mol_g)
            if m.GetNumAtoms() == 0:
                return False
            res = Chem.SanitizeMol(m, catchErrors=True)
            if res != Chem.SanitizeFlags.SANITIZE_NONE:
                return False
            s = Chem.MolToSmiles(m, isomericSmiles=True)
            parsed = Chem.MolFromSmiles(s)
            return parsed is not None and parsed.GetNumAtoms() > 0
        except Exception:
            return False

    def check_stereo(self):
        """Check 3D ETKDGv3 embeddability and MMFF94 force-field convergence.

        Caches the resulting heavy-atom 3D coordinates on ``self._cached_pos``
        when successful.

        Returns:
            bool: ``True`` if 3D embedding and MMFF94 optimization converge.
        """
        ok, pos = check_mmff94_3d(self.mol_g)
        if ok:
            self._cached_pos = pos
        return ok

    def check_mol_conn(self):
        """Return the number of disconnected molecular fragments in the current molecule."""
        return len(Chem.GetMolFrags(self.get_final_mol()))

    def check_valency(self):
        """Validate atomic valency constraints using RDKit property sanitization.

        Returns:
            bool: ``True`` if all atoms obey legal chemical valency rules.
        """
        try:
            m = copy.deepcopy(self.mol_g)
            m.UpdatePropertyCache(strict=True)
            res = Chem.SanitizeMol(
                m,
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_PROPERTIES,
                catchErrors=True,
            )
            return res == Chem.SanitizeFlags.SANITIZE_NONE
        except Exception:
            return False

    def get_final_mol(self):
        """Return a finalized, radical-saturated, sanitized RDKit molecule.

        Falls back to the largest connected fragment via :func:`get_final_mols`
        if full sanitization encounters errors.

        Returns:
            Chem.Mol: Sanitized RDKit molecule representing the current state.
        """
        m = convert_radical_electrons_to_hydrogens(self.mol_g)
        if Chem.SanitizeMol(m, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
            m = get_final_mols(m)
        return m

    def get_similarity(self, mol=None):
        """Compute bounded ``[0, 1]`` Morgan (radius=2) Tanimoto similarity score.

        Measures closeness of the current Tanimoto coefficient to ``target_sim``
        while remaining strictly finite: equals ``0.0`` when Tanimoto similarity
        is ``0``, and ``1.0`` when ``curr_sim == target_sim``.

        Args:
            mol (Chem.Mol | None): Optional molecule to compare; defaults to
                :meth:`get_final_mol`.

        Returns:
            float: Similarity score in ``[0.0, 1.0]`` (or ``0.0`` if no reference is set).
        """
        if self._ref_fp is None or self.target_sim is None:
            return 0.0
        target_mol = mol if mol is not None else self.get_final_mol()
        fp_m = self._fp_gen.GetFingerprint(target_mol)
        curr_sim = float(DataStructs.TanimotoSimilarity(self._ref_fp, fp_m))
        denom = max(self.target_sim, curr_sim, 1e-6)
        return float(np.clip(1.0 - abs(self.target_sim - curr_sim) / denom, 0.0, 1.0))

    def get_observation(self, frame_work="pyg"):
        """Encode the current molecular graph as a PyG ``Data`` or DGL graph observation.

        Args:
            frame_work (str): Output graph backend (``"pyg"`` or ``"dgl"``).

        Returns:
            torch_geometric.data.Data | dgl.DGLGraph: Featurized molecular graph state.
        """
        data = mol_to_pyg_data(
            self.mol_g,
            allowed_atoms=self.allowed_atoms,
            possible_bond_types=self.possible_bond_types,
            cached_pos=self._cached_pos,
            compute_3d=(self._cached_pos is None),
        )
        if frame_work == "dgl":
            import dgl

            row, col = data.edge_index
            ob = dgl.graph((row, col), num_nodes=data.x.size(0))
            ob.ndata["x"] = data.x
            ob.edata["edge_attr"] = data.edge_attr
            return ob
        return data
