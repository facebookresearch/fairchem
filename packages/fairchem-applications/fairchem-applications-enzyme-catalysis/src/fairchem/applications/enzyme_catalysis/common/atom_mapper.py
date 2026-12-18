"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import os

import ase
import ase.io
import numpy as np
from ase.constraints import FixAtoms
from fairchem.applications.enzyme_catalysis.common.pdb_parse import parse_pdb


def read_structure(path: str, apply_constraints: bool = True) -> ase.Atoms:
    """Read a structure file into an ASE Atoms object.

    For PDB files, uses AtomMapper which reads ATOM/HETATM records in
    file order, matching ``ase.io.read`` atom ordering.
    For all other formats, delegates to ase.io.read.

    Parameters
    ----------
    apply_constraints : bool
        If True (default), apply FixAtoms for any ``REMARK FIXED_ATOMS``
        serials found in the PDB. Has no effect for non-PDB files.
    """
    if path.endswith(".pdb"):
        return AtomMapper(path).to_reduced(apply_constraints=apply_constraints)
    return ase.io.read(path)


def write_structure(
    path: str,
    atoms: ase.Atoms,
    reference_pdb: str | None = None,
) -> None:
    """Write an ASE Atoms object to a file.

    For PDB output, if *reference_pdb* is provided, uses AtomMapper to splice
    updated coordinates into the original records, preserving serial numbers,
    atom names, residue names, chain IDs, and all other PDB fields.
    For all other formats (or when reference_pdb is absent), delegates
    to ase.io.write.

    Raises FileNotFoundError if reference_pdb is given but the file does not
    exist. Any parse error from AtomMapper is propagated as-is.
    """
    if reference_pdb is not None:
        if not os.path.isfile(reference_pdb):
            raise FileNotFoundError(
                f"write_structure: reference_pdb not found: {reference_pdb!r}"
            )
        AtomMapper(reference_pdb).to_pdb(atoms, path)
    else:
        ase.io.write(path, atoms)


class AtomMapper:
    """Map between a cluster PDB and an ASE Atoms object.

    Reads PDB records in file order (matching ``ase.io.read``) and keeps
    the original PDB text so that to_pdb() can splice updated coordinates
    back into the exact original records, preserving serial numbers and
    all other fields.

    Parameters
    ----------
    pdb_path : str
        Path to the cluster PDB file.
    """

    def __init__(self, pdb_path: str) -> None:
        self._records: list[dict] = []  # ordered list of {serial, element, position}
        self._reduced_to_serial: list[int] = []  # ASE index → PDB serial
        self._serial_to_reduced: dict[int, int] = {}  # PDB serial → ASE index
        self._header_lines: list[
            str
        ] = []  # non-ATOM/HETATM, non-END lines (written verbatim to output)
        self._atom_lines: dict[int, str] = {}  # serial → original raw PDB line
        self._fixed_serials: list[int] = []  # serials from REMARK FIXED_ATOMS
        self._parse(pdb_path)
        original = ase.io.read(pdb_path)
        self._cell = original.cell.copy()
        self._pbc = original.pbc.copy()

    # ------------------------------------------------------------------
    # Internal parser
    # ------------------------------------------------------------------

    def _parse(self, pdb_path: str) -> None:
        # Store raw lines and header/remarks (for coordinate splicing in to_pdb)
        with open(pdb_path) as f:
            for line in f:
                if line.startswith(("ATOM  ", "HETATM")):
                    serial = int(line[6:11].strip())
                    if serial in self._atom_lines:
                        raise ValueError(
                            f"Duplicate PDB serial {serial}: resolve alternate locations before running"
                        )
                    self._atom_lines[serial] = line
                elif line.startswith("REMARK FIXED_ATOMS"):
                    self._fixed_serials = [int(x) for x in line.split()[2:]]
                    self._header_lines.append(line)
                elif not line.startswith("END"):
                    self._header_lines.append(line)

        # Structured atom data in file order (matches ase.io.read ordering)
        for idx, rec in enumerate(parse_pdb(pdb_path)):
            self._records.append(
                {
                    "serial": rec["serial"],
                    "element": rec["element"],
                    "position": rec["position"],
                }
            )
            self._reduced_to_serial.append(rec["serial"])
            self._serial_to_reduced[rec["serial"]] = idx

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def to_reduced(self, apply_constraints: bool = True) -> ase.Atoms:
        """Return an ASE Atoms for all atoms in the PDB.

        ASE index 0 corresponds to the first ATOM/HETATM record in the file.
        Indices are contiguous by construction.

        Parameters
        ----------
        apply_constraints : bool
            If True (default), apply FixAtoms for any serials listed in
            ``REMARK FIXED_ATOMS``. Pass False to skip constraint application.
        """
        atoms = ase.Atoms(
            symbols=[r["element"] for r in self._records],
            positions=np.array([r["position"] for r in self._records]),
            cell=self._cell,
            pbc=self._pbc,
        )
        if apply_constraints and self._fixed_serials:
            fixed_indices = [
                self._serial_to_reduced[s]
                for s in self._fixed_serials
                if s in self._serial_to_reduced
            ]
            if fixed_indices:
                atoms.set_constraint(FixAtoms(indices=fixed_indices))
        return atoms

    def to_pdb(self, atoms: ase.Atoms, output_path: str) -> None:
        """Write a PDB with updated positions, preserving original serial numbers.

        Updated coordinates are spliced into the original raw PDB lines so
        that atom names, residue names, chain IDs, occupancy, B-factor, and
        element columns are unchanged.

        Parameters
        ----------
        atoms : ase.Atoms
            ASE Atoms with the same number of atoms as produced by
            :meth:`to_reduced`.
        output_path : str
            Destination PDB file path.
        """
        if len(atoms) != len(self._records) or list(atoms.symbols) != [
            r["element"] for r in self._records
        ]:
            raise ValueError("Atoms do not match the reference PDB composition/order")
        positions = atoms.positions
        if atoms.cell.rank == 3:
            _, rotation = atoms.cell.standard_form()
            positions = positions @ rotation.T
        with open(output_path, "w") as f:
            if atoms.pbc.any() and atoms.cell.rank == 3:
                a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
                f.write(
                    f"CRYST1{a:9.3f}{b:9.3f}{c:9.3f}{alpha:7.2f}{beta:7.2f}{gamma:7.2f} P 1           1\n"
                )
            for line in self._header_lines:
                if not line.startswith(("CRYST1", "ORIGX", "SCALE", "TER", "CONECT")):
                    f.write(line)
            for i, rec in enumerate(self._records):
                x, y, z = positions[i]
                raw = self._atom_lines[rec["serial"]]
                f.write(raw[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + raw[54:])
            f.write("END\n")

    # ------------------------------------------------------------------
    # Mapping properties
    # ------------------------------------------------------------------

    @property
    def reduced_to_serial(self) -> list[int]:
        """Ordered list mapping ASE index → original PDB serial number."""
        return list(self._reduced_to_serial)

    @property
    def serial_to_reduced(self) -> dict[int, int]:
        """Mapping from original PDB serial → 0-based ASE index.

        For PLUMED (1-based): ``serial_to_reduced[serial] + 1``
        """
        return dict(self._serial_to_reduced)
