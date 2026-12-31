"""Stage 1b - rigid-body docking of a scaffold onto the epitope.

The scaffold generator makes backbones in isolation; this places them against
the target so that the hotspots get covered. It is a coarse, CB-level search
(the sequence does not exist yet, so there are no side chains to pack) in the
spirit of RIF-dock's scaffold placement stage.

Search strategy
  1. Coarse: a batch of uniform random orientations crossed with a slide along
     the epitope normal, scored by hotspot coverage, contact count and clash,
     all evaluated in one vectorised pass.
  2. Refine: Metropolis Monte Carlo on the best pose with shrinking steps.

RFdiffusion would fold steps 1 and 2 into conditional generation; keeping them
separate is what lets this run without a GPU.
"""

from __future__ import annotations

import numpy as np

from . import geom

CONTACT_CUTOFF = 8.0      # CB-CB, the usual contact definition
CLASH_CB = 4.2            # CB-CB closer than this is a real backbone clash


class EpitopeDocker:
    def __init__(self, target, contact_cutoff=CONTACT_CUTOFF,
                 clash_cutoff=CLASH_CB, shell=18.0):
        self.target = target
        self.contact_cutoff = contact_cutoff
        self.clash_cutoff = clash_cutoff

        self.epi_cb = np.array([r.cb for r in target.epitope_residues])
        self.hot_cb = np.array([r.cb for r in target.hotspot_residues])
        self.normal = target.surface_normal()
        self.anchor = target.hotspot_centroid()

        # only target residues near the epitope can clash with a docked binder
        all_cb = target.structure.cb_coords()
        d = np.linalg.norm(all_cb - self.anchor, axis=1)
        self.near_cb = all_cb[d <= shell + 12.0]

        # a local frame on the epitope: normal plus two tangents
        n = self.normal
        tmp = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(tmp, n)) > 0.9:
            tmp = np.array([1.0, 0.0, 0.0])
        self.t1 = np.cross(n, tmp); self.t1 /= np.linalg.norm(self.t1)
        self.t2 = np.cross(n, self.t1)

    # -- scoring ---------------------------------------------------------
    def score_poses(self, cb_poses):
        """Score a batch of binder CB coordinate sets.

        cb_poses : (K, nres, 3)
        Returns dict of arrays, plus the combined score (lower is better).
        """
        K = len(cb_poses)
        # distances to the epitope patch
        d_epi = np.sqrt(((cb_poses[:, :, None, :]
                          - self.epi_cb[None, None, :, :]) ** 2).sum(-1))
        # per binder residue, closest epitope residue
        res_min = d_epi.min(2)                                  # (K, nres)
        n_contact_res = (res_min <= self.contact_cutoff).sum(1)
        n_pair_contacts = (d_epi <= self.contact_cutoff).sum((1, 2))

        # hotspot coverage: does any binder residue reach each hotspot?
        d_hot = np.sqrt(((cb_poses[:, :, None, :]
                          - self.hot_cb[None, None, :, :]) ** 2).sum(-1))
        hot_min = d_hot.min(1)                                  # (K, nhot)
        hot_covered = (hot_min <= self.contact_cutoff).sum(1)
        hot_depth = np.clip(self.contact_cutoff - hot_min, 0, None).sum(1)

        # clash against the local target surface
        d_near = np.sqrt(((cb_poses[:, :, None, :]
                           - self.near_cb[None, None, :, :]) ** 2).sum(-1))
        clashes = (d_near < self.clash_cutoff).sum((1, 2))
        worst = d_near.reshape(K, -1).min(1)

        score = (- 1.0 * n_pair_contacts
                 - 14.0 * hot_covered
                 - 2.0 * hot_depth
                 + 25.0 * clashes
                 + 40.0 * np.clip(self.clash_cutoff - worst, 0, None))
        return {"score": score, "contacts": n_pair_contacts,
                "contact_res": n_contact_res, "hot_covered": hot_covered,
                "hot_depth": hot_depth, "clashes": clashes,
                "min_dist": worst}

    # -- search ----------------------------------------------------------
    def dock(self, binder_cb, rng, n_orient=96, n_slide=16, slide_lo=4.0,
             slide_hi=16.0, n_lateral=3, lateral_sigma=3.5,
             mc_steps=120, mc_T=2.0):
        """Find a placement for a binder given its CB coordinates.

        Returns (R, t, info) mapping the binder's original coordinates:
            new = (old - centroid) @ R.T + t
        """
        b0 = binder_cb - binder_cb.mean(0)

        Rs = np.stack([geom.random_rotation(rng) for _ in range(n_orient)])
        rot = np.einsum("kij,nj->kni", Rs, b0)                  # (K,n,3)

        slides = np.linspace(slide_lo, slide_hi, n_slide)
        lat = np.zeros((n_lateral, 3))
        if n_lateral > 1:
            off = rng.normal(0, lateral_sigma, (n_lateral - 1, 2))
            lat[1:] = off[:, 0:1] * self.t1 + off[:, 1:2] * self.t2
        bases = (self.anchor[None, None, :]
                 + slides[:, None, None] * self.normal[None, None, :]
                 + lat[None, :, :])                             # (S,Lat,3)
        bases = bases.reshape(-1, 3)                            # (M,3)

        # ---- coarse pass: hotspot reach and burrowing only --------------
        # Scoring every orientation x translation against the whole local
        # surface is ~10x more work than it is worth, because most poses fail
        # on hotspot reach alone. Five distance columns decide that.
        poses = rot[:, None, :, :] + bases[None, :, None, :]     # (K,M,n,3)
        KM = poses.shape[0] * poses.shape[1]
        d_hot = np.sqrt(((poses[:, :, :, None, :]
                          - self.hot_cb[None, None, None, :, :]) ** 2).sum(-1))
        hot_min = d_hot.min(2)                                   # (K,M,nhot)
        covered = (hot_min <= self.contact_cutoff).sum(-1)
        depth = np.clip(self.contact_cutoff - hot_min, 0, None).sum(-1)
        # burrowing: how far any residue sits behind the epitope plane
        proj = np.einsum("kmnj,j->kmn", poses - self.anchor, self.normal)
        burrow = np.clip(-proj.min(2), 0, None)
        coarse = -14.0 * covered - 2.0 * depth + 6.0 * burrow

        n_keep = min(64, KM)
        flat = coarse.reshape(-1)
        keep = np.argpartition(flat, n_keep - 1)[:n_keep]
        ki, mi = np.unravel_index(keep, coarse.shape)

        # ---- fine pass: full scoring on the survivors -------------------
        cand = poses[ki, mi]                                     # (n_keep,n,3)
        s = self.score_poses(cand)
        j = int(np.argmin(s["score"]))
        score = float(s["score"][j])
        R = Rs[ki[j]].copy()
        t = bases[mi[j]].copy()
        info = {k: (v[j].item() if np.ndim(v[j]) == 0 else v[j])
                for k, v in s.items()}

        # Metropolis refinement
        cur_R, cur_t, cur_s = R, t, score
        bst_R, bst_t, bst_s, bst_i = R, t, score, info
        for step in range(mc_steps):
            frac = 1.0 - step / max(mc_steps, 1)
            ang = np.deg2rad(12.0 * frac + 1.5)
            dR = geom.rot_axis_angle(rng.normal(size=3), rng.normal(0, ang))
            nR = dR @ cur_R
            nt = cur_t + rng.normal(0, 1.4 * frac + 0.25, 3)
            pose = (b0 @ nR.T + nt)[None, :, :]
            s = self.score_poses(pose)
            ns = float(s["score"][0])
            if ns < cur_s or rng.random() < np.exp(-(ns - cur_s) / mc_T):
                cur_R, cur_t, cur_s = nR, nt, ns
                if ns < bst_s:
                    bst_R, bst_t, bst_s = nR, nt, ns
                    bst_i = {k: (v[0].item() if np.ndim(v[0]) == 0 else v[0])
                             for k, v in s.items()}
        bst_i["score"] = bst_s
        bst_i["centroid"] = binder_cb.mean(0)
        return bst_R, bst_t, bst_i


def apply_pose(structure, centroid, R, t):
    """Return a new Structure with the rigid pose applied."""
    import copy
    out = copy.deepcopy(structure)
    for r in out.residues:
        for k in list(r.atoms):
            r.atoms[k] = (r.atoms[k] - centroid) @ R.T + t
    return out
