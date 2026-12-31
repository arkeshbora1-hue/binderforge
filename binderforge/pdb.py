"""Minimal, dependency-light PDB reader/writer.

Deliberately not Biopython: the pipeline only needs fixed-column ATOM parsing,
chain selection, altloc resolution and writing. Keeping it local means the
funnel runs anywhere numpy runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import chem


@dataclass
class Residue:
    chain: str
    resseq: int
    icode: str
    resname: str           # three letter, as found
    atoms: dict            # atom name -> np.ndarray(3,)
    elements: dict = field(default_factory=dict)
    bfactors: dict = field(default_factory=dict)
    hetero: bool = False

    @property
    def one(self) -> str:
        return chem.THREE_TO_ONE.get(self.resname.upper(), "X")

    @property
    def key(self) -> tuple:
        return (self.chain, self.resseq, self.icode)

    @property
    def label(self) -> str:
        return f"{self.chain}{self.resseq}{self.icode.strip()}"

    def has_backbone(self) -> bool:
        return all(a in self.atoms for a in ("N", "CA", "C"))

    def xyz(self, name: str):
        return self.atoms.get(name)

    @property
    def ca(self):
        return self.atoms.get("CA")

    @property
    def cb(self):
        """Real CB, or the ideal position built from backbone (Gly included)."""
        if "CB" in self.atoms:
            return self.atoms["CB"]
        if self.has_backbone():
            return ideal_cb(self.atoms["N"], self.atoms["CA"], self.atoms["C"])
        return self.atoms.get("CA")

    def sidechain_atoms(self):
        return {k: v for k, v in self.atoms.items()
                if k not in ("N", "CA", "C", "O", "OXT")}


@dataclass
class Structure:
    residues: list                    # list[Residue], in file order
    name: str = ""

    def chains(self):
        seen = []
        for r in self.residues:
            if r.chain not in seen:
                seen.append(r.chain)
        return seen

    def chain(self, ch: str) -> "Structure":
        return Structure([r for r in self.residues if r.chain == ch],
                         name=f"{self.name}_{ch}")

    def select(self, pred) -> "Structure":
        return Structure([r for r in self.residues if pred(r)], name=self.name)

    def sequence(self) -> str:
        return "".join(r.one for r in self.residues)

    def ca_coords(self) -> np.ndarray:
        return np.array([r.ca for r in self.residues if r.ca is not None],
                        dtype=float)

    def cb_coords(self) -> np.ndarray:
        return np.array([r.cb for r in self.residues], dtype=float)

    def atom_arrays(self, heavy_only: bool = True):
        """Flatten to (coords, radii, residue_index, atom_names)."""
        coords, radii, ridx, names = [], [], [], []
        for i, r in enumerate(self.residues):
            for an, xyz in r.atoms.items():
                el = chem.element_of(an, r.elements.get(an, ""))
                if heavy_only and el == "H":
                    continue
                coords.append(xyz)
                radii.append(chem.VDW_RADII.get(el, chem.DEFAULT_VDW))
                ridx.append(i)
                names.append(an)
        return (np.array(coords, dtype=float),
                np.array(radii, dtype=float),
                np.array(ridx, dtype=int),
                names)

    def __len__(self):
        return len(self.residues)

    def __iter__(self):
        return iter(self.residues)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def read_pdb(path, chains=None, model=1, keep_hetero=False,
             keep_water=False) -> Structure:
    """Parse a PDB file.

    chains: iterable of chain ids to keep, or None for all.
    Altlocs: the highest-occupancy altloc per atom wins; ties go to the first.
    """
    want = set(chains) if chains else None
    residues: dict = {}
    order: list = []
    occ_seen: dict = {}
    cur_model = 0

    with open(path, "r", errors="replace") as fh:
        for line in fh:
            rec = line[:6]
            if rec == "MODEL ":
                try:
                    cur_model = int(line[10:14])
                except ValueError:
                    cur_model += 1
                continue
            if rec == "ENDMDL":
                if model is not None and cur_model >= model:
                    break
                continue
            is_atom = rec == "ATOM  "
            is_het = rec == "HETATM"
            if not (is_atom or is_het):
                continue
            if model is not None and cur_model not in (0, model):
                continue

            resname = line[17:20].strip().upper()
            if is_het:
                if resname == "HOH" and not keep_water:
                    continue
                # MSE and friends are really residues; keep them as such.
                if resname not in chem.THREE_TO_ONE and not keep_hetero:
                    continue

            ch = line[21]
            if want is not None and ch not in want:
                continue

            try:
                resseq = int(line[22:26])
            except ValueError:
                continue
            icode = line[26]
            atom = line[12:16].strip()
            altloc = line[16]
            try:
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            except ValueError:
                continue
            try:
                occ = float(line[54:60])
            except ValueError:
                occ = 1.0
            try:
                bf = float(line[60:66])
            except ValueError:
                bf = 0.0
            element = line[76:78].strip() if len(line) >= 78 else ""

            rkey = (ch, resseq, icode)
            if rkey not in residues:
                residues[rkey] = Residue(chain=ch, resseq=resseq, icode=icode,
                                         resname=resname, atoms={},
                                         elements={}, bfactors={},
                                         hetero=is_het)
                order.append(rkey)
            res = residues[rkey]

            akey = (rkey, atom)
            if altloc != " ":
                if akey in occ_seen and occ_seen[akey] >= occ:
                    continue
                occ_seen[akey] = occ
            res.atoms[atom] = np.array([x, y, z], dtype=float)
            res.elements[atom] = element
            res.bfactors[atom] = bf

    name = str(path).split("/")[-1].split("\\")[-1].rsplit(".", 1)[0]
    return Structure([residues[k] for k in order], name=name)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

_ATOM_FMT = ("{rec:<6}{serial:>5} {name:<4}{alt:1}{resname:>3} {chain:1}"
             "{resseq:>4}{icode:1}   {x:>8.3f}{y:>8.3f}{z:>8.3f}"
             "{occ:>6.2f}{bf:>6.2f}          {el:>2}")


def _fmt_atom_name(name: str, element: str) -> str:
    """PDB atom-name justification: one-letter elements start in column 14."""
    n = name.strip()
    if len(n) >= 4:
        return n[:4]
    if len(element.strip()) == 1 or (n and n[0] in "CNOSHP"):
        return " " + n
    return n


def write_pdb(path, chains_structs, remarks=None):
    """Write one or more Structures as chains.

    chains_structs: list of (chain_id, Structure) or a single Structure.
    Chain ids on the Residue objects are overridden by the given id.
    """
    if isinstance(chains_structs, Structure):
        chains_structs = [(chains_structs.residues[0].chain
                           if chains_structs.residues else "A",
                           chains_structs)]
    lines = []
    for rk in (remarks or []):
        for ln in str(rk).splitlines():
            lines.append(f"REMARK 999 {ln}"[:80])
    serial = 1
    for ch, st in chains_structs:
        for r in st.residues:
            rec = "HETATM" if r.hetero else "ATOM  "
            for an, xyz in r.atoms.items():
                el = chem.element_of(an, r.elements.get(an, ""))
                lines.append(_ATOM_FMT.format(
                    rec=rec, serial=serial % 100000,
                    name=_fmt_atom_name(an, el), alt=" ",
                    resname=r.resname[:3], chain=ch,
                    resseq=r.resseq, icode=r.icode or " ",
                    x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]),
                    occ=1.0, bf=r.bfactors.get(an, 0.0), el=el))
                serial += 1
        lines.append(f"TER   {serial % 100000:>5}")
        serial += 1
    lines.append("END")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------------------
# Backbone geometry helpers
# ---------------------------------------------------------------------------

def ideal_cb(n, ca, c):
    """Place CB from backbone using ideal tetrahedral geometry.

    Standard trick: CB lies in the frame defined by N-CA and C-CA with fixed
    coefficients fitted to high-resolution structures (as used by AlphaFold and
    ProteinMPNN).
    """
    b = ca - n
    cc = c - ca
    a = np.cross(b, cc)
    return (-0.58273431 * a + 0.56802827 * b - 0.54067466 * cc) + ca


def build_residue_from_backbone(chain, resseq, one_letter, n, ca, c, o=None):
    """Make a Residue with N/CA/C/O(/CB) from coordinates."""
    resname = chem.ONE_TO_THREE.get(one_letter, "GLY")
    atoms = {"N": np.asarray(n, float), "CA": np.asarray(ca, float),
             "C": np.asarray(c, float)}
    if o is not None:
        atoms["O"] = np.asarray(o, float)
    if one_letter != "G":
        atoms["CB"] = ideal_cb(atoms["N"], atoms["CA"], atoms["C"])
    return Residue(chain=chain, resseq=resseq, icode=" ", resname=resname,
                   atoms=atoms, elements={k: k[0] for k in atoms},
                   bfactors={k: 0.0 for k in atoms})


def place_carbonyl_O(ca, c, n_next, bond=1.231):
    """Place the backbone O in the peptide plane, anti to the next N."""
    v1 = ca - c
    v2 = n_next - c
    v1 /= (np.linalg.norm(v1) + 1e-9)
    v2 /= (np.linalg.norm(v2) + 1e-9)
    bisect = v1 + v2
    nb = np.linalg.norm(bisect)
    if nb < 1e-6:
        # degenerate; pick any perpendicular
        ref = np.array([0.0, 0.0, 1.0])
        bisect = np.cross(v1, ref)
        nb = np.linalg.norm(bisect) + 1e-9
    return c - bond * (bisect / nb)
