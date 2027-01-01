"""Stage 3 - refolding and self-consistency.

What this stage is *for*: a sequence that ProteinMPNN likes on a backbone does
not necessarily encode that backbone. The standard check is to fold the
designed sequence on its own and ask whether it comes back to the design -
self-consistency RMSD (scRMSD < 2 A) and confidence (pLDDT > 80) are the
filters used in real campaigns.

Backends, in descending order of truthfulness:

  LocalESMFoldRefolder   real ESMFold, needs fair-esm + openfold + a GPU.
                         Not available in this environment: esmfold pulls in
                         openfold's structure module, triangular attention and
                         data transforms, which need a source build.
  RemoteFoldRefolder     real ESMFold2 over HTTP. Needs an API key supplied
                         through the BIOHUB_API_KEY environment variable
                         (never written into the repo).
  SurrogateRefolder      NOT structure prediction. A local triage score built
                         from secondary-structure propensity agreement and
                         ProteinMPNN monomer likelihood. It can reject
                         sequences that plainly do not encode their designed
                         fold; it cannot confirm that one does, and it
                         produces no scRMSD.

Every backend reports `fold_backend` so the funnel report can state which
numbers are predictions and which are proxies. Nothing downstream is allowed
to call a surrogate score a pLDDT.
"""

from __future__ import annotations

import os

import numpy as np

from . import chem, geom

# Chou & Fasman (1978) conformational parameters: P(alpha), P(beta).
CF_HELIX = {
    "E": 1.51, "M": 1.45, "A": 1.42, "L": 1.21, "K": 1.16, "F": 1.13,
    "Q": 1.11, "W": 1.08, "I": 1.08, "V": 1.06, "D": 1.01, "H": 1.00,
    "R": 0.98, "T": 0.83, "S": 0.77, "C": 0.70, "Y": 0.69, "N": 0.67,
    "P": 0.57, "G": 0.57,
}
CF_SHEET = {
    "V": 1.70, "I": 1.60, "Y": 1.47, "C": 1.19, "W": 1.37, "F": 1.38,
    "L": 1.30, "T": 1.19, "M": 1.05, "Q": 1.10, "R": 0.93, "N": 0.89,
    "H": 0.87, "A": 0.83, "S": 0.75, "G": 0.75, "K": 0.74, "P": 0.55,
    "D": 0.54, "E": 0.37,
}

# Helix N-cap preferences (Richardson & Richardson 1988): these residues are
# strongly favoured at the N-terminus of a helix.
GOOD_NCAP = set("STNDG")


class SurrogateRefolder:
    """Local triage. Explicitly not a structure predictor."""

    name = "surrogate_ss_propensity"
    is_structure_prediction = False

    def __init__(self, designer=None, target_struct=None):
        # `designer` is an optional ProteinMPNNDesigner used for the monomer
        # self-consistency term (sequence scored on its backbone with NO target
        # present). Without it we fall back to propensity only.
        self.designer = designer
        self.target_struct = target_struct

    def refold(self, sequence, binder_struct, designed_ss=None, rng=None):
        seq = sequence
        n = max(len(seq), 1)
        ss = designed_ss or geom.dssp_like(binder_struct)

        hpos = [i for i, c in enumerate(ss) if c == "H" and i < len(seq)]
        epos = [i for i, c in enumerate(ss) if c == "E" and i < len(seq)]

        pa = float(np.mean([CF_HELIX.get(seq[i], 1.0) for i in hpos])) \
            if hpos else 1.0
        pb = float(np.mean([CF_SHEET.get(seq[i], 1.0) for i in epos])) \
            if epos else 1.0

        # helix breakers inside helices are the clearest local failure mode
        breakers = sum(1 for i in hpos if seq[i] in "PG")
        breaker_frac = breakers / max(len(hpos), 1)

        # N-cap quality at the start of each helical run
        ncaps, good = 0, 0
        for i in range(len(ss)):
            if ss[i] == "H" and (i == 0 or ss[i - 1] != "H"):
                ncaps += 1
                j = i - 1
                if j >= 0 and j < len(seq) and seq[j] in GOOD_NCAP:
                    good += 1
        ncap_frac = good / max(ncaps, 1)

        monomer_nll = None
        if self.designer is not None:
            try:
                monomer_nll = self.designer.score_sequence_monomer(
                    binder_struct, seq, rng=rng)
            except Exception:
                monomer_nll = None

        # Composite triage score in [0, 1]. Deliberately NOT called pLDDT.
        comp = (0.45 * np.clip((pa - 0.85) / 0.45, 0, 1)
                + 0.20 * (1.0 - np.clip(breaker_frac / 0.12, 0, 1))
                + 0.10 * ncap_frac
                + 0.25 * (np.clip((1.45 - monomer_nll) / 0.6, 0, 1)
                          if monomer_nll is not None else 0.6))
        return {
            "fold_backend": self.name,
            "is_structure_prediction": False,
            "fold_confidence_proxy": float(np.clip(comp, 0, 1)),
            "helix_propensity": pa,
            "sheet_propensity": pb,
            "helix_breaker_frac": float(breaker_frac),
            "ncap_frac": float(ncap_frac),
            "monomer_nll": (float(monomer_nll) if monomer_nll is not None
                            else float("nan")),
            "scrmsd": float("nan"),
            "plddt": float("nan"),
        }


class RemoteFoldRefolder:
    """Real ESMFold2 via HTTP. Requires BIOHUB_API_KEY in the environment."""

    name = "esmfold2_remote"
    is_structure_prediction = True
    URL = "https://biohub.ai/api/v1/fold"

    def __init__(self, api_key_env="BIOHUB_API_KEY", timeout=180):
        self.api_key = os.environ.get(api_key_env)
        self.timeout = timeout
        self.available = bool(self.api_key)

    def refold(self, sequence, binder_struct, designed_ss=None, rng=None):
        if not self.available:
            raise RuntimeError(
                "no API key: set BIOHUB_API_KEY in the environment")
        import json
        import urllib.request
        req = urllib.request.Request(
            self.URL,
            data=json.dumps({"sequence": sequence}).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as fh:
            payload = json.loads(fh.read().decode())
        pdb_text = payload.get("pdb") or payload.get("pdb_string") or ""
        plddt, scrmsd = float("nan"), float("nan")
        if pdb_text:
            import tempfile

            from . import pdb as pdbmod
            with tempfile.NamedTemporaryFile("w", suffix=".pdb",
                                             delete=False) as tf:
                tf.write(pdb_text)
                tmp = tf.name
            try:
                pred = pdbmod.read_pdb(tmp)
                bf = [r.bfactors.get("CA", 0.0) for r in pred.residues]
                plddt = float(np.mean(bf)) if bf else float("nan")
                a = pred.ca_coords()
                b = binder_struct.ca_coords()
                m = min(len(a), len(b))
                if m > 3:
                    scrmsd = geom.rmsd_after_fit(a[:m], b[:m])
            finally:
                os.unlink(tmp)
        return {
            "fold_backend": self.name,
            "is_structure_prediction": True,
            "plddt": plddt,
            "scrmsd": scrmsd,
            "fold_confidence_proxy": (plddt / 100.0
                                      if plddt == plddt else float("nan")),
        }


class HFESMFoldRefolder:
    """Real ESMFold, via HuggingFace transformers.

    transformers ships a native `EsmForProteinFolding` that vendors the
    structure module, triangular attention and rigid utilities, so it needs no
    openfold source build - which is what made a real folder reachable here.

    Memory: ESM-2 3B dominates. At fp16 it is ~6.1 GB, which fits an 8 GB card
    only with the language model halved and the trunk chunked; both are done
    below. Because one process holds the whole model, refolding must run
    single-process (the pipeline serialises this stage).

    scRMSD is computed between the predicted monomer CA trace and the designed
    backbone - the standard self-consistency check. It is a real number here,
    unlike the surrogate's NaN.
    """

    name = "esmfold_v1_hf"
    is_structure_prediction = True

    def __init__(self, device=None, chunk_size=64, half_lm=True,
                 model_id="facebook/esmfold_v1"):
        import torch
        from transformers import AutoTokenizer, EsmForProteinFolding
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = EsmForProteinFolding.from_pretrained(
            model_id, low_cpu_mem_usage=True).to(self.device)
        if self.device == "cuda":
            if half_lm:
                self.model.esm = self.model.esm.half()
            self.model.trunk.set_chunk_size(chunk_size)
            torch.backends.cuda.matmul.allow_tf32 = True
        self.model.eval()

    def refold(self, sequence, binder_struct, designed_ss=None, rng=None):
        torch = self.torch
        try:
            with torch.no_grad():
                inp = self.tok([sequence], return_tensors="pt",
                               add_special_tokens=False).to(self.device)
                out = self.model(**inp)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return {"fold_backend": self.name + "_oom",
                    "is_structure_prediction": False,
                    "plddt": float("nan"), "scrmsd": float("nan"),
                    "fold_confidence_proxy": float("nan"),
                    "fold_error": "CUDA OOM"}

        # positions: (..., batch, residues, atom, 3); atom index 1 is CA
        pos = out["positions"]
        ca = pos[-1, 0, :, 1].float().cpu().numpy()

        pl = out["plddt"]
        plddt = float(pl[0, :, 1].mean())
        if plddt <= 1.01:                 # some versions report 0-1
            plddt *= 100.0

        des = binder_struct.ca_coords()
        m = min(len(ca), len(des))
        scrmsd = geom.rmsd_after_fit(ca[:m], des[:m]) if m > 3 else float("nan")

        if self.device == "cuda":
            torch.cuda.empty_cache()
        return {"fold_backend": self.name,
                "is_structure_prediction": True,
                "plddt": plddt,
                "scrmsd": float(scrmsd),
                "fold_confidence_proxy": plddt / 100.0,
                "n_pred_res": int(len(ca))}

    def to_pdb(self, sequence):
        """Predicted monomer as a PDB string (for inspecting survivors)."""
        torch = self.torch
        with torch.no_grad():
            inp = self.tok([sequence], return_tensors="pt",
                           add_special_tokens=False).to(self.device)
            out = self.model(**inp)
        return self.model.output_to_pdb(out)[0]


class LocalESMFoldRefolder:
    """Real local ESMFold via fair-esm. Needs an openfold source build."""

    name = "esmfold_local"
    is_structure_prediction = True

    def __init__(self, device="cuda"):
        import esm
        self.model = esm.pretrained.esmfold_v1().eval().to(device)
        self.device = device

    def refold(self, sequence, binder_struct, designed_ss=None, rng=None):
        import torch
        with torch.no_grad():
            out = self.model.infer([sequence])
        plddt = float(out["mean_plddt"][0])
        ca = out["positions"][-1, 0, :, 1].cpu().numpy()
        b = binder_struct.ca_coords()
        m = min(len(ca), len(b))
        scrmsd = geom.rmsd_after_fit(ca[:m], b[:m]) if m > 3 else float("nan")
        return {"fold_backend": self.name, "is_structure_prediction": True,
                "plddt": plddt, "scrmsd": scrmsd,
                "fold_confidence_proxy": plddt / 100.0}


def best_available_refolder(designer=None, verbose=True, allow_hf=True):
    """Pick the most truthful refolder this environment can actually run.

    Order: local real prediction, then remote real prediction, then the
    surrogate. Local is preferred over remote because it needs no key and
    leaves nothing to a network round trip.
    """
    if allow_hf:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            r = HFESMFoldRefolder()
            if verbose:
                print(f"[fold] using REAL ESMFold (transformers) on "
                      f"{r.device}")
            return r
        except Exception as e:
            if verbose:
                print(f"[fold] transformers ESMFold unavailable "
                      f"({type(e).__name__}: {str(e)[:80]})")
    remote = RemoteFoldRefolder()
    if remote.available:
        if verbose:
            print("[fold] using real ESMFold2 (remote, API key found)")
        return remote
    try:
        import esm  # noqa: F401
        import openfold  # noqa: F401
        r = LocalESMFoldRefolder()
        if verbose:
            print("[fold] using real local ESMFold (fair-esm)")
        return r
    except Exception:
        pass
    if verbose:
        print("[fold] NO structure predictor available -> surrogate triage "
              "only (no scRMSD, no pLDDT). Set BIOHUB_API_KEY for real "
              "ESMFold2.")
    return SurrogateRefolder(designer=designer)
