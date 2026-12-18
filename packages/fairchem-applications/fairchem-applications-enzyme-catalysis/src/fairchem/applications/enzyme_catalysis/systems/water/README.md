<!-- Copyright (c) Meta Platforms, Inc. and affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree. -->

# 512-water minimization and NVT

These recipes use 512 water molecules (1,536 atoms) in a 24.859 Å periodic cube.

- `water512_em`: `reference_512_water.pdb`, 24.859 Å cubic/PBC, eSEN,
  task omol, Q=0, multiplicity=1, LBFGS fmax 0.05 eV/Å, at most 1000 steps.
- `water512_nvt`: starts from locally minimized water coordinates (`traj_input_path`), 24.859 Å cubic/PBC,
  **4M × 0.5 fs = 2 ns**, 300 K Langevin, friction 0.01/fs,
  Maxwell–Boltzmann initialization at 300 K, trajectories every 1000 steps
  (0.5 ps), scalar logging every 2000 steps.

Both recipes use the FAIRChem `multigpu` inference preset.

Required local filenames beneath `data_root` /
`FAIRCHEM_ENZYME_DATA_ROOT`:

```text
water/starting_structures/reference_512_water.pdb
```

Use `run-sim --config-path <absolute-path-to-this-folder>/configs
--config-name water512_em` followed by the NVT template with its selected
prepared input, or override `function.input_struct_path` to the exact EM output.
The input retains contiguous O/H/H ordering, full cell/PBC and topology.
