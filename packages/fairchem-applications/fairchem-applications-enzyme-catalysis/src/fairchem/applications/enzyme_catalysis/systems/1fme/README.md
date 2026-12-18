<!-- Copyright (c) Meta Platforms, Inc. and affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree. -->

# FSD-EY / 1FME

These recipes minimize an FSD-EY structure and run 2 ns of NVT at 300 K.

- `1fme_em`: eSEN, task omol, Q=0, multiplicity=1; LBFGS fmax 0.05 eV/Å,
  3000-step cap, cubic 48.282258782563034 Å/PBC.
- `1fme_nvt`: **2M × 1 fs = 2 ns**, 300 K Langevin,
  friction 0.01/fs, trajectories/logs every 1000 steps (1 ps). Starts from the
  source's minimized coordinate PDB and initializes velocities at 300 K.
  This is not an equilibrium restart; source velocity initialization is retained.

Use `run-sim --config-path <absolute-path-to-this-folder>/configs
--config-name 1fme_em` or `1fme_nvt`. Required local filenames beneath
`data_root` / `FAIRCHEM_ENZYME_DATA_ROOT`:

```text
1FME/starting_structures/reference_1fme.pdb
```

The input uses deposited [1FME](https://www.rcsb.org/structure/1FME) model 4,
the backbone-RMSD medoid of the 34 NMR conformers. To run NVT on your own EM
output, set `function.input_struct_path` to that output explicitly.
