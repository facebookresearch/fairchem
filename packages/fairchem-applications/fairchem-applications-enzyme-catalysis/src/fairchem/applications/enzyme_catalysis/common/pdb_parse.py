"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import ase.io


def parse_pdb(path: str) -> list[dict]:
    """Parse ATOM/HETATM records from a PDB file in line order.

    Parameters
    ----------
    path : str
        Path to a PDB file.

    Returns
    -------
    list[dict]
        One dict per atom, in file order, with keys:
        serial, atom_name, resname, resnum, icode, chain, position,
        element, is_hetatm.
    """
    atoms = ase.io.read(path)

    # ASE drops serial, chain, icode, is_hetatm — pick those up in a
    # second pass.  ASE reads every ATOM/HETATM line without filtering
    # (no altloc skip, no occupancy filter), so line counts always match.
    with open(path) as f:
        metadata = [
            {
                "serial": int(line[6:11]),
                "chain": line[21],
                "icode": line[26].strip(),
                "is_hetatm": line.startswith("HETATM"),
            }
            for line in f
            if line.startswith(("ATOM  ", "HETATM"))
        ]

    if len(metadata) != len(atoms):
        raise ValueError(
            f"Line count mismatch: {len(metadata)} ATOM/HETATM lines "
            f"but ase.io.read returned {len(atoms)} atoms in '{path}'"
        )

    # Pre-fetch arrays once (avoids per-atom dict lookup)
    atomtypes = atoms.arrays.get("atomtypes")
    residuenames = atoms.arrays.get("residuenames")
    residuenumbers = atoms.arrays.get("residuenumbers")

    result: list[dict] = []
    for i, meta in enumerate(metadata):
        result.append(
            {
                "serial": meta["serial"],
                "atom_name": str(atomtypes[i]) if atomtypes is not None else "",
                "resname": str(residuenames[i]) if residuenames is not None else "",
                "resnum": int(residuenumbers[i]) if residuenumbers is not None else 0,
                "icode": meta["icode"],
                "chain": meta["chain"],
                "position": atoms.positions[i].copy(),
                "element": str(atoms.symbols[i]),
                "is_hetatm": meta["is_hetatm"],
            }
        )
    return result
