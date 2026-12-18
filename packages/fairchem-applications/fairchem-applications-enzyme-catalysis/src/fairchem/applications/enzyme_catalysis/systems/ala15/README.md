<!-- Copyright (c) Meta Platforms, Inc. and affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree. -->

# ACE–Ala15–NME EM and NVT

The configs define EM and NVT for ACE–Ala15–NME in a periodic 68 Å box.

- **EM:** base eSEN-OMol, Q=0, singlet; LBFGS fmax 0.05 eV/Å, maximum 1000
  steps, 68 Å cubic box with PBC.
- **NVT:** base eSEN-OMol, Q=0, singlet; 1 ns at 300 K, 1 fs Langevin,
  friction 0.01/fs, Maxwell–Boltzmann initialization at 300 K, 68 Å PBC.
  The source starts from the original capped-box PDB, not from EM output.

Required local downloaded input:

```text
${data_root}/ala15/starting_structures/reference_ala15.pdb
```

Set `FAIRCHEM_ENZYME_DATA_ROOT`, then:

```bash
run-sim --config-path /absolute/path/to/ala15/configs --config-name em
run-sim --config-path /absolute/path/to/ala15/configs --config-name nvt
```

To run NVT on the minimized output, override `function.input_struct_path` to the
verified final PDB or ASE trajectory. This NVT config applies its configured
Maxwell–Boltzmann initialization on a fresh run, including a fresh trajectory
seed; it is not a promise to preserve that seed's previous momenta.
