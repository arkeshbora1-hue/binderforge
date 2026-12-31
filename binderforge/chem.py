"""Amino-acid and atom chemistry tables.

Kept dependency-free and in one place so every stage of the funnel agrees on
radii, naming and polarity. Values are standard literature values; sources are
noted per table.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Residue naming
# ---------------------------------------------------------------------------

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # common modified / alternate names mapped to parent
    "MSE": "M", "HSD": "H", "HSE": "H", "HSP": "H", "CYX": "C",
    "SEC": "C", "PYL": "K",
}

ONE_TO_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

# Canonical ProteinMPNN / AlphaFold alphabet order.
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA_ALPHABET)}

BACKBONE_ATOMS = ("N", "CA", "C", "O")


# ---------------------------------------------------------------------------
# Van der Waals radii (Angstrom)
# Bondi, J. Phys. Chem. 68:441 (1964), with Tsai et al. protein-specific values.
# ---------------------------------------------------------------------------

VDW_RADII = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "H": 1.20,
    "F": 1.47,
    "SE": 1.90,
}
DEFAULT_VDW = 1.70


def element_of(atom_name: str, declared: str = "") -> str:
    """Infer element from a PDB atom name, trusting the element column if set."""
    declared = (declared or "").strip().upper()
    if declared in VDW_RADII:
        return declared
    name = atom_name.strip().upper()
    if not name:
        return "C"
    # PDB atom names are right-justified such that a leading char in col 13
    # belongs to a two-letter element, but after stripping we lose that. Use
    # the common protein cases.
    if name.startswith("SE"):
        return "SE"
    for ch in name:
        if ch.isalpha():
            return ch if ch in VDW_RADII else "C"
    return "C"


def vdw_radius(atom_name: str, declared: str = "") -> float:
    return VDW_RADII.get(element_of(atom_name, declared), DEFAULT_VDW)


# ---------------------------------------------------------------------------
# Hydrophobicity
# Kyte & Doolittle, J. Mol. Biol. 157:105 (1982). Positive = hydrophobic.
# ---------------------------------------------------------------------------

KD_HYDROPATHY = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9,
    "R": -4.5,
}

# Residues whose burial at an interface is generally favourable vs. those that
# pay a desolvation penalty. Used for interface composition filters.
HYDROPHOBIC = set("AVLIMFWCY")
CHARGED = set("DEKR")
POLAR = set("STNQHY")
AROMATIC = set("FWYH")

# Net formal charge at pH 7.4.
FORMAL_CHARGE = {"D": -1, "E": -1, "K": 1, "R": 1, "H": 0.1}

# ---------------------------------------------------------------------------
# Side-chain geometry
# ---------------------------------------------------------------------------

# Approximate side-chain centroid distance from CB along the CA->CB vector,
# and effective side-chain radius. Used for cheap rotamer-free packing checks
# before any full-atom step. Derived from mean heavy-atom geometry in the PDB.
SIDECHAIN_REACH = {
    "G": 0.0, "A": 0.0, "S": 0.7, "C": 1.0, "T": 0.9, "P": 0.9, "V": 0.9,
    "I": 1.6, "L": 1.7, "N": 1.6, "D": 1.5, "M": 2.3, "Q": 2.3, "E": 2.2,
    "K": 2.8, "H": 2.1, "F": 2.4, "R": 3.4, "Y": 2.9, "W": 2.9,
}

SIDECHAIN_VOLUME = {  # A^3, Harpaz/Gerstein/Chothia 1994
    "G": 63.8, "A": 90.1, "S": 94.2, "C": 113.2, "D": 117.1, "P": 123.1,
    "N": 127.5, "T": 120.0, "E": 140.8, "V": 139.1, "Q": 149.4, "H": 159.3,
    "M": 167.7, "I": 164.9, "L": 164.6, "K": 170.0, "R": 192.8, "F": 193.5,
    "Y": 197.1, "W": 231.7,
}

# Maximum solvent-accessible surface area of residue X in a Gly-X-Gly tripeptide
# (Tien et al., PLoS ONE 2013, theoretical values). Used to normalise SASA into
# relative solvent accessibility.
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

# Hydrogen-bond donors and acceptors by atom name, per residue. Used for
# interface H-bond counting.
HBOND_DONORS = {
    "N",  # backbone amide, every residue except proline
    "ND1", "NE2",          # His
    "NE", "NH1", "NH2",    # Arg
    "NZ",                  # Lys
    "ND2",                 # Asn
    "NE2_GLN",             # Gln (resolved below)
    "OG", "OG1", "OH",     # Ser / Thr / Tyr
    "NE1",                 # Trp
    "SG",                  # Cys (weak)
}

HBOND_ACCEPTORS = {
    "O", "OXT",            # backbone carbonyl
    "OD1", "OD2",          # Asp / Asn
    "OE1", "OE2",          # Glu / Gln
    "OG", "OG1", "OH",     # Ser / Thr / Tyr also accept
    "ND1", "NE2",          # His
    "SD",                  # Met (weak)
}


def is_donor(resname_one: str, atom: str) -> bool:
    a = atom.strip().upper()
    if a == "N":
        return resname_one != "P"
    if resname_one == "Q" and a == "NE2":
        return True
    if resname_one == "N" and a == "ND2":
        return True
    if resname_one == "H" and a in ("ND1", "NE2"):
        return True
    if resname_one == "R" and a in ("NE", "NH1", "NH2"):
        return True
    if resname_one == "K" and a == "NZ":
        return True
    if resname_one == "W" and a == "NE1":
        return True
    if resname_one in ("S", "T", "Y") and a in ("OG", "OG1", "OH"):
        return True
    return False


def is_acceptor(resname_one: str, atom: str) -> bool:
    a = atom.strip().upper()
    if a in ("O", "OXT"):
        return True
    if resname_one == "D" and a in ("OD1", "OD2"):
        return True
    if resname_one == "N" and a == "OD1":
        return True
    if resname_one == "E" and a in ("OE1", "OE2"):
        return True
    if resname_one == "Q" and a == "OE1":
        return True
    if resname_one in ("S", "T", "Y") and a in ("OG", "OG1", "OH"):
        return True
    if resname_one == "H" and a in ("ND1", "NE2"):
        return True
    return False
