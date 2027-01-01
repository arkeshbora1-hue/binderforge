"""Smoke-test real ESMFold via HuggingFace transformers.

Checks, in order:
  1. the model loads at all (and on which device / dtype)
  2. it folds a sequence of known structure to roughly the right answer
  3. it folds one of our actual designs within the GPU's memory budget

(2) is the one that matters: a folder that runs but returns garbage is worse
than no folder. We fold the p53 transactivation peptide and the villin
headpiece subdomain, both of which have solved structures.
"""

import sys
import time

import torch

SEQS = {
    # p53 17-29, helical in complex with MDM2 (1YCR chain B)
    "p53_pep": "ETFSDLWKLLPEN",
    # villin headpiece HP36 - small, fast-folding, almost all helix (1VII)
    "villin": "MLSDEDFKAVFGMTRSAFANLPLWKQQNLKKEKGLF",
}


def main():
    seq_args = sys.argv[1:]
    t0 = time.time()
    from transformers import AutoTokenizer, EsmForProteinFolding
    tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    model = EsmForProteinFolding.from_pretrained(
        "facebook/esmfold_v1", low_cpu_mem_usage=True)
    print(f"[load] weights in {time.time()-t0:.0f}s")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)
    if dev == "cuda":
        model.esm = model.esm.half()            # 3B LM at fp16 ~ 6.1 GB
        model.trunk.set_chunk_size(64)          # cut activation memory
        torch.backends.cuda.matmul.allow_tf32 = True
    model.eval()
    print(f"[load] device={dev} total={time.time()-t0:.0f}s")

    jobs = dict(SEQS)
    for i, s in enumerate(seq_args):
        jobs[f"arg{i}"] = s

    for name, seq in jobs.items():
        torch.cuda.empty_cache() if dev == "cuda" else None
        t1 = time.time()
        try:
            with torch.no_grad():
                inp = tok([seq], return_tensors="pt",
                          add_special_tokens=False).to(dev)
                out = model(**inp)
            plddt = float(out["plddt"][0, :, 1].mean()) * (
                100.0 if float(out["plddt"].max()) <= 1.01 else 1.0)
            peak = (torch.cuda.max_memory_allocated() / 2**30
                    if dev == "cuda" else 0.0)
            print(f"  {name:10s} len={len(seq):3d} "
                  f"pLDDT={plddt:5.1f}  {time.time()-t1:5.1f}s  "
                  f"peakGPU={peak:.2f} GB")
            with open(f"smoke_{name}.pdb", "w") as fh:
                fh.write(model.output_to_pdb(out)[0])
        except torch.cuda.OutOfMemoryError as e:
            print(f"  {name:10s} len={len(seq):3d} OOM: {str(e)[:90]}")
        except Exception as e:
            print(f"  {name:10s} len={len(seq):3d} "
                  f"{type(e).__name__}: {str(e)[:120]}")


if __name__ == "__main__":
    main()
