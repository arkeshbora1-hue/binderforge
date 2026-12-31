"""Stage 2 - inverse folding with ProteinMPNN.

This is the real network and the real published weights (Dauparas et al.,
Science 378:49, 2022), run in complex mode: the target chain is supplied as
context and held fixed, only the binder chain is designed. That context is the
whole point - a sequence designed against the backbone alone would not know
there is a protein pressed against one of its faces.

Features are built in memory rather than by writing PDBs to disk, because the
funnel calls this tens of thousands of times.
"""

from __future__ import annotations

import os
import sys

import numpy as np

from . import chem

_VENDOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "vendor", "proteinmpnn")

MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

# Positions designed as binder core/surface can be biased. By default we only
# forbid cysteine (disulfide bookkeeping is out of scope for a demo funnel)
# and methionine at position 1 is left alone.
DEFAULT_OMIT = "CX"


def _import_vendor():
    if _VENDOR not in sys.path:
        sys.path.insert(0, _VENDOR)
    import protein_mpnn_utils as U
    return U


class ProteinMPNNDesigner:
    """Fixed-backbone sequence design for a binder:target complex."""

    name = "ProteinMPNN v_48_020"

    def __init__(self, weights="weights/v_48_020.pt", device="cpu",
                 omit_aas=DEFAULT_OMIT, seed=None):
        import torch
        self.torch = torch
        self.U = _import_vendor()
        self.device = torch.device(device)
        ck = torch.load(weights, map_location=self.device, weights_only=False)
        self.k_neighbors = ck["num_edges"]
        model = self.U.ProteinMPNN(
            ca_only=False, num_letters=21, node_features=128,
            edge_features=128, hidden_dim=128, num_encoder_layers=3,
            num_decoder_layers=3, augment_eps=0.0,
            k_neighbors=self.k_neighbors)
        model.load_state_dict(ck["model_state_dict"])
        model.to(self.device).eval()
        self.model = model
        self.omit_idx = np.array(
            [MPNN_ALPHABET.index(a) for a in omit_aas if a in MPNN_ALPHABET])
        self.omit_np = np.zeros(21, dtype=np.float32)
        self.omit_np[self.omit_idx] = 1.0
        self.noise_level = ck.get("noise_level")

    # -- feature construction -------------------------------------------
    @staticmethod
    def _chain_entry(struct, letter):
        """Build the per-chain dict that tied_featurize expects."""
        n = len(struct)
        coords = {f"N_chain_{letter}": [], f"CA_chain_{letter}": [],
                  f"C_chain_{letter}": [], f"O_chain_{letter}": []}
        seq = []
        for r in struct.residues:
            for nm in ("N", "CA", "C", "O"):
                xyz = r.atoms.get(nm)
                if xyz is None:
                    xyz = r.atoms.get("CA", np.zeros(3))
                coords[f"{nm}_chain_{letter}"].append(
                    [float(xyz[0]), float(xyz[1]), float(xyz[2])])
            o = r.one
            seq.append(o if o in MPNN_ALPHABET else "X")
        return coords, "".join(seq), n

    def _batch(self, binder, targets, binder_letter="A", target_letter="B"):
        """One protein dict describing the binder:target complex."""
        bco, bseq, _ = self._chain_entry(binder, binder_letter)
        tco, tseq, _ = self._chain_entry(targets, target_letter)
        entry = {"name": "design",
                 f"coords_chain_{binder_letter}": bco,
                 f"coords_chain_{target_letter}": tco}
        entry[f"seq_chain_{binder_letter}"] = bseq
        entry[f"seq_chain_{target_letter}"] = tseq
        entry["num_of_chains"] = 2
        entry["seq"] = bseq + tseq
        return entry

    # -- design ----------------------------------------------------------
    def design(self, binder, target_struct, n_seq=8, temperature=0.1,
               rng=None, binder_letter="A", target_letter="B",
               exact_score=True):
        """Sample `n_seq` sequences for the binder chain, as one batch.

        All n_seq sequences are decoded in a single batched call; on CPU this
        is several times faster than looping, because the per-layer GEMMs get
        big enough for BLAS to work with.

        exact_score=False skips the teacher-forced second pass and reports the
        decoding-time likelihood instead - roughly half the cost, and good
        enough for triage at the wide end of the funnel.

        Returns list of dicts with sequence and score (mean NLL over designed
        positions; lower is better).
        """
        torch = self.torch
        rng = rng or np.random.default_rng()
        entry = self._batch(binder, target_struct, binder_letter, target_letter)
        # designed chains first, fixed chains second
        chain_dict = {"design": ([binder_letter], [target_letter])}

        with torch.no_grad():
            feats = self.U.tied_featurize([entry] * n_seq, self.device,
                                          chain_dict, None, None, None, None,
                                          None, ca_only=False)
            (X, S, mask, lengths, chain_M, chain_encoding_all, _, _, _, _,
             chain_M_pos, omit_AA_mask, residue_idx, _, _, pssm_coef,
             pssm_bias, pssm_log_odds_all, bias_by_res_all, tied_beta) = feats

            nb = len(binder)
            randn = torch.from_numpy(
                rng.standard_normal((n_seq, X.shape[1])).astype(np.float32)
            ).to(self.device)
            sample = self.model.sample(
                X, randn, S, chain_M, chain_encoding_all, residue_idx,
                mask=mask, temperature=temperature,
                omit_AAs_np=self.omit_np,
                bias_AAs_np=np.zeros(21, np.float32),
                chain_M_pos=chain_M_pos, omit_AA_mask=omit_AA_mask,
                pssm_coef=pssm_coef, pssm_bias=pssm_bias, pssm_multi=0.0,
                pssm_log_odds_flag=False,
                pssm_log_odds_mask=(pssm_log_odds_all > 0.0).float(),
                pssm_bias_flag=False, bias_by_res=bias_by_res_all)
            S_sample = sample["S"]
            mask_des = mask * chain_M * chain_M_pos

            if exact_score:
                log_probs = self.model(
                    X, S_sample, mask, chain_M * chain_M_pos, residue_idx,
                    chain_encoding_all, randn, use_input_decoding_order=True,
                    decoding_order=sample["decoding_order"])
                nll = self.U._scores(S_sample, log_probs, mask_des)
                nll = nll.cpu().numpy()
            else:
                lp = torch.log(sample["probs"] + 1e-8)
                nll = self.U._scores(S_sample, lp, mask_des).cpu().numpy()

            out = []
            for b in range(n_seq):
                seq_full = self.U._S_to_seq(S_sample[b], chain_M[b])
                out.append({"sequence": seq_full[:nb],
                            "score": float(nll[b]),
                            "temperature": temperature})
        return out

    def score_sequence(self, binder, target_struct, sequence,
                       binder_letter="A", target_letter="B", n_rep=3,
                       rng=None):
        """Mean NLL of a given sequence on a given backbone (in complex).

        Used as the cheap self-consistency signal: a sequence that the network
        considers unlikely on its own backbone rarely refolds to it.
        """
        torch = self.torch
        rng = rng or np.random.default_rng()
        import copy
        b2 = copy.deepcopy(binder)
        for r, aa in zip(b2.residues, sequence):
            r.resname = chem.ONE_TO_THREE.get(aa, "GLY")
        entry = self._batch(b2, target_struct, binder_letter, target_letter)
        chain_dict = {"design": ([binder_letter], [target_letter])}
        with torch.no_grad():
            feats = self.U.tied_featurize([entry], self.device, chain_dict,
                                          None, None, None, None, None,
                                          ca_only=False)
            (X, S, mask, lengths, chain_M, chain_encoding_all, _, _, _, _,
             chain_M_pos, omit_AA_mask, residue_idx, _, _, *_rest) = feats
            scores = []
            for _ in range(n_rep):
                randn = torch.from_numpy(
                    rng.standard_normal((1, X.shape[1])).astype(np.float32)
                ).to(self.device)
                log_probs = self.model(X, S, mask, chain_M * chain_M_pos,
                                       residue_idx, chain_encoding_all, randn)
                nll = self.U._scores(S, log_probs, mask * chain_M * chain_M_pos)
                scores.append(float(nll.cpu().numpy()[0]))
        return float(np.mean(scores))


    def score_sequence_monomer(self, binder, sequence, n_rep=2, rng=None):
        """NLL of a sequence on its own backbone with NO target present.

        This is the self-consistency signal the surrogate refolder uses: if the
        network only finds the sequence plausible when the target is pressed
        against it, the monomer is unlikely to fold on its own.
        """
        torch = self.torch
        rng = rng or np.random.default_rng()
        b2 = apply_sequence(binder, sequence)
        letter = "A"
        co, seq, _ = self._chain_entry(b2, letter)
        entry = {"name": "mono", f"coords_chain_{letter}": co,
                 f"seq_chain_{letter}": seq, "num_of_chains": 1, "seq": seq}
        chain_dict = {"mono": ([letter], [])}
        with torch.no_grad():
            feats = self.U.tied_featurize([entry] * n_rep, self.device,
                                          chain_dict, None, None, None, None,
                                          None, ca_only=False)
            (X, S, mask, lengths, chain_M, chain_encoding_all, _, _, _, _,
             chain_M_pos, omit_AA_mask, residue_idx, *_rest) = feats
            randn = torch.from_numpy(
                rng.standard_normal((n_rep, X.shape[1])).astype(np.float32)
            ).to(self.device)
            log_probs = self.model(X, S, mask, chain_M * chain_M_pos,
                                   residue_idx, chain_encoding_all, randn)
            nll = self.U._scores(S, log_probs, mask * chain_M * chain_M_pos)
        return float(np.mean(nll.cpu().numpy()))


def apply_sequence(binder, sequence):
    """Return a copy of the binder backbone relabelled with `sequence`."""
    import copy
    out = copy.deepcopy(binder)
    for r, aa in zip(out.residues, sequence):
        r.resname = chem.ONE_TO_THREE.get(aa, "GLY")
        if aa == "G":
            r.atoms.pop("CB", None)
        elif "CB" not in r.atoms and r.has_backbone():
            from .pdb import ideal_cb
            r.atoms["CB"] = ideal_cb(r.atoms["N"], r.atoms["CA"],
                                     r.atoms["C"])
    return out
