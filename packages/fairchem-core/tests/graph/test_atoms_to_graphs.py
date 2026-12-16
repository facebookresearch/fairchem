"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
from ase import Atoms, db
from ase.build import bulk, fcc111
from ase.io import read
from ase.neighborlist import NeighborList, NewPrimitiveNeighborList, neighbor_list

from fairchem.core.datasets.atomic_data import (
    AtomicData,
    get_neighbors_pymatgen,
    reshape_features,
)
from fairchem.core.modules.evaluator import min_diff


@pytest.fixture(scope="class")
def atoms_to_graphs_internals(request) -> None:
    atoms = read(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "atoms.json"),
        index=0,
        format="json",
    )
    atoms.info["stiffness_tensor"] = np.array(
        [
            [293, 121, 121, 0, 0, 0],
            [121, 293, 121, 0, 0, 0],
            [121, 121, 293, 0, 0, 0],
            [0, 0, 0, 146, 0, 0],
            [0, 0, 0, 0, 146, 0],
            [0, 0, 0, 0, 0, 146],
        ],
        dtype=float,
    )
    request.cls.radius = 6
    request.cls.max_neigh = 200
    # test_object = AtomsToGraphs(
    #     max_neigh=200,
    #     radius=6,
    #     r_energy=True,
    #     r_forces=True,
    #     r_stress=True,
    #     r_distances=True,
    #     r_data_keys=["stiffness_tensor"],
    # )
    # test_object_only_stiffness = AtomsToGraphs(
    #     max_neigh=200,
    #     radius=6,
    #     r_energy=False,
    #     r_forces=False,
    #     r_stress=False,
    #     r_distances=False,
    #     r_data_keys=["stiffness_tensor"],
    # )
    # request.cls.atg = test_object
    # request.cls.atg_only_stiffness = test_object_only_stiffness
    request.cls.atoms = atoms


@pytest.mark.usefixtures("atoms_to_graphs_internals")
class TestAtomsToGraphs:
    def test_gen_neighbors_pymatgen(self) -> None:
        # call the internal function
        (
            c_index,
            n_index,
            n_distances,
            offsets,
        ) = get_neighbors_pymatgen(self.atoms, self.radius, self.max_neigh)
        edge_index, _ = reshape_features(c_index, n_index, n_distances, offsets)

        # use ase to compare distances and indices
        n = NeighborList(
            cutoffs=[self.radius / 2.0] * len(self.atoms),
            self_interaction=False,
            skin=0,
            bothways=True,
            primitive=NewPrimitiveNeighborList,
        )
        n.update(self.atoms)
        ase_neighbors = [n.get_neighbors(index) for index in range(len(self.atoms))]
        ase_s_index = []
        ase_n_index = []
        ase_offsets = []
        for i, n in enumerate(ase_neighbors):
            nidx = n[0]
            ncount = len(nidx)
            ase_s_index += [i] * ncount
            ase_n_index += nidx.tolist()
            ase_offsets.append(n[1])
        ase_s_index = np.array(ase_s_index)
        ase_n_index = np.array(ase_n_index)
        ase_offsets = np.concatenate(ase_offsets)

        act_index = np.sort(ase_n_index)
        test_index = np.sort(edge_index[0, :])
        np.testing.assert_array_equal(act_index, test_index)

    def test_convert(self) -> None:
        # run convert on a single atoms obj
        data = AtomicData.from_ase(
            self.atoms,
            max_neigh=self.max_neigh,
            radius=self.radius,
            r_edges=False,
        )
        # atomic numbers
        act_atomic_numbers = self.atoms.get_atomic_numbers()
        atomic_numbers = data.atomic_numbers.numpy()
        np.testing.assert_equal(act_atomic_numbers, atomic_numbers)
        # positions
        act_positions = self.atoms.get_positions()
        positions = data.pos.numpy()
        mindiff = min_diff(
            act_positions, positions, self.atoms.get_cell(), self.atoms.pbc
        )
        np.testing.assert_allclose(mindiff, 0, atol=1e-6)
        # check energy value
        act_energy = self.atoms.get_potential_energy(apply_constraint=False)
        test_energy = data.energy
        np.testing.assert_allclose(act_energy, test_energy)
        # forces
        act_forces = self.atoms.get_forces(apply_constraint=False)
        forces = data.forces.numpy()
        np.testing.assert_allclose(act_forces, forces)
        # stress
        act_stress = self.atoms.get_stress(apply_constraint=False, voigt=False)
        stress = data.stress.numpy()[0]
        np.testing.assert_allclose(act_stress, stress)

    def test_convert_all_atoms_list(self) -> None:
        # run convert_all on a list with one atoms object
        data_list = [
            AtomicData.from_ase(
                self.atoms,
                max_neigh=self.max_neigh,
                radius=self.radius,
                r_edges=False,
            )
        ]
        # check shape/values of features
        # atomic numbers
        act_atomic_nubmers = self.atoms.get_atomic_numbers()
        atomic_numbers = data_list[0].atomic_numbers.numpy()
        np.testing.assert_equal(act_atomic_nubmers, atomic_numbers)
        # positions
        act_positions = self.atoms.get_positions()
        positions = data_list[0].pos.numpy()
        mindiff = min_diff(
            act_positions, positions, self.atoms.get_cell(), self.atoms.pbc
        )
        np.testing.assert_allclose(mindiff, 0, atol=1e-6)
        # check energy value
        act_energy = self.atoms.get_potential_energy(apply_constraint=False)
        test_energy = data_list[0].energy
        np.testing.assert_allclose(act_energy, test_energy)
        # forces
        act_forces = self.atoms.get_forces(apply_constraint=False)
        forces = data_list[0].forces.numpy()
        np.testing.assert_allclose(act_forces, forces)
        # stress
        act_stress = self.atoms.get_stress(apply_constraint=False, voigt=False)
        stress = data_list[0].stress.numpy()[0]
        np.testing.assert_allclose(act_stress, stress)

    def test_convert_all_ase_db(self, tmp_path_factory) -> None:
        # run convert_all on an ASE db object

        # There is a possible bug in ASE which makes this test annoying to write.
        # AtomsRow.toatoms() has a calculator attached that computes a stress tensor # with the wrong shape: (9,). This makes convert_all fail due to an assertion in
        # atoms.get_stress().

        tmp_path = tmp_path_factory.mktemp("convert_all_test")
        with db.connect(tmp_path / "asedb.db") as database:
            database.write(self.atoms, data=self.atoms.info)
            for row in database.select():
                AtomicData.from_ase(
                    row.toatoms(add_additional_information=True),
                    max_neigh=self.max_neigh,
                    radius=self.radius,
                    r_edges=False,
                )

    def test_convert_molecule(self) -> None:
        # test converting a molecule with no unit cell
        molecule = Atoms("2N", [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)])

        # a non-periodic molecule needs no cell
        converted_mol = AtomicData.from_ase(
            molecule,
            max_neigh=200,
            radius=6,
            r_edges=True,
        )
        assert torch.equal(converted_mol.edge_index, torch.tensor([[1, 0], [0, 1]]))
        # now add a molecular box
        cell_size = 120.0
        converted_mol = AtomicData.from_ase(
            molecule,
            max_neigh=200,
            radius=6,
            r_edges=True,
            molecule_cell_size=cell_size,
        )
        assert torch.allclose(
            converted_mol.cell[0],
            torch.diag(torch.tensor([cell_size * 2, cell_size * 2, cell_size * 2 + 1])),
        )
        assert converted_mol.natoms == 2
        assert torch.allclose(
            converted_mol.pos[0], torch.tensor([cell_size, cell_size, cell_size])
        )
        assert torch.allclose(
            converted_mol.pos[1], torch.tensor([cell_size, cell_size, cell_size + 1])
        )
        assert torch.allclose(converted_mol.edge_index, torch.tensor([[1, 0], [0, 1]]))

    def test_convert_molecule_raises_assertion_with_cell(self) -> None:
        molecule = Atoms("2N", [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)], cell=[1, 1, 1])
        with pytest.raises(AssertionError):
            AtomicData.from_ase(
                molecule,
                # max_neigh=200,
                # radius=6,
                # r_edges=True,
                molecule_cell_size=120.0,
            )


def _edges(c_index, n_index, offsets) -> list[tuple]:
    return list(
        zip(c_index.tolist(), n_index.tolist(), *offsets.astype(int).T.tolist())
    )


def _neighbor_search_atoms(case: str) -> Atoms:
    rng = np.random.default_rng(0)
    if case == "small_triclinic":
        # the cutoff reaches three cells away
        cell = [[2.6, 0.0, 0.0], [1.1, 2.4, 0.0], [0.7, 0.9, 2.3]]
        return Atoms("Cu3", scaled_positions=rng.random((3, 3)), cell=cell, pbc=True)
    if case == "left_handed":
        cell = [[4.5, 4.0, 0.0], [5.0, 0.0, 0.0], [2.0, 3.0, 6.0]]
        return Atoms("Cu24", scaled_positions=rng.random((24, 3)), cell=cell, pbc=True)
    if case == "slab_outside_cell":
        slab = fcc111("Cu", size=(3, 3, 3), vacuum=5.0)
        slab.positions[:, 2] += 25.0
        return slab
    if case == "unwrapped":
        atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * 2
        atoms.rattle(0.1, seed=0)
        atoms.positions[::3] += np.array([3, -2, 5]) @ atoms.cell
        return atoms
    # a non-periodic cluster with no cell
    return Atoms("C40", positions=rng.random((40, 3)) * 8.0 + 50.0)


@pytest.mark.parametrize(
    "case",
    [
        "small_triclinic",
        "left_handed",
        "slab_outside_cell",
        "unwrapped",
        "zero_cell_molecule",
    ],
)
def test_get_neighbors_pymatgen_matches_ase(case) -> None:
    atoms = _neighbor_search_atoms(case)
    c_index, n_index, _, offsets = get_neighbors_pymatgen(atoms, 6.0, None)
    i, j, shifts = neighbor_list("ijS", atoms, 6.0)
    assert len(i) > 0
    assert sorted(_edges(c_index, n_index, offsets)) == sorted(_edges(i, j, shifts))


@pytest.mark.parametrize(
    ("atoms", "cutoff", "max_neigh", "centers", "neighbors", "offsets"),
    [
        # four neighbors of atom 0 at 1 A, the others tie at sqrt(2) A
        (
            Atoms(
                "C5",
                [(0, 0, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)],
                cell=np.eye(3) * 10.0,
            ),
            1.5,
            2,
            [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
            [1, 2, 0, 2, 0, 1, 0, 2, 0, 1],
            [[0, 0, 0]] * 10,
        ),
        # six images at 2 A, then the first four of twelve at 2.83 A
        (
            Atoms("C", cell=np.eye(3) * 2.0, pbc=True),
            3.0,
            10,
            [0] * 10,
            [0] * 10,
            [
                [-1, 0, 0],
                [0, -1, 0],
                [0, 0, -1],
                [0, 0, 1],
                [0, 1, 0],
                [1, 0, 0],
                [-1, -1, 0],
                [-1, 0, -1],
                [-1, 0, 1],
                [-1, 1, 0],
            ],
        ),
    ],
    ids=["neighbor_index", "offset"],
)
def test_get_neighbors_pymatgen_ties(
    atoms, cutoff, max_neigh, centers, neighbors, offsets
) -> None:
    c_index, n_index, _, cell_offsets = get_neighbors_pymatgen(atoms, cutoff, max_neigh)
    assert c_index.tolist() == centers
    assert n_index.tolist() == neighbors
    assert cell_offsets.tolist() == offsets
