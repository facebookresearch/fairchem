<!-- Copyright (c) Meta Platforms, Inc. and affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree. -->

# System recipes

These guides describe how to run the supplied configurations and prepare their
local inputs. For the scientific methods, see the [paper](https://arxiv.org/html/2609.09293v2).

## Inputs and execution

Set `FAIRCHEM_ENZYME_DATA_ROOT` to your local prepared-input directory, or supply
`data_root=/your/local/directory` as a Hydra override.

Packaged inputs live under `<system>/starting_structures/` (or under a named
sub-task, such as `ch_mutase/3ZO8/starting_structures/`). That directory holds
the atom-order reference PDB and available production seeds, including the
PETase REUS seed banks. Set `data_root` to the archive extraction root, not to
an individual `starting_structures/` directory. Each system README lists its
packaged and locally supplied inputs. Preserve atom ordering, topology, constraints,
cell/PBC, momenta, and electronic state. A coordinate-only PDB is not a substitute
for a trajectory seed that requires momenta. If the YAML defines
`traj_input_path`, set it to the preceding stage's output. For recipes that
point directly at a fixed input, override `function.input_struct_path` instead.

With the package installed, use an absolute config directory:

```bash
export FAIRCHEM_ENZYME_DATA_ROOT=/your/local/prepared-inputs
run-sim --config-path /your/checkout/packages/fairchem-applications/fairchem-applications-enzyme-catalysis/src/fairchem/applications/enzyme_catalysis/systems/water/configs \
  --config-name water512_nvt traj_input_path=/absolute/path/to/water_em.traj
```

Simulation/component configs default to `reus=false`, `cluster=false`,
`workers=1`, and `output=./results`. The two REUS campaign wrappers instead set
`reus=true` and `cluster=true`, with an explicitly supplied worker-job count.
Local does not mean CPU MD: the model runtime defaults to CUDA. Large enzyme
systems may require multiple GPUs; local defaults are not a performance promise.
Choose resource overrides for your installation, for example `workers=32` and
`+function.gp_config.group_size=32`, `+function.gp_config.mode=all_to_all`,
`+function.gp_config.partition=spatial` where the config does not already contain
`gp_config`. Cluster submission is explicit: `cluster=true` and your own
account/partition/QoS/resource values. REUS uses a shared campaign directory; see the PETase guide.

## Model and compatibility

The eSEN recipes select `esen-sm-conserving-all-omol`, task `omol`, and generally
use total charge 0 and spin multiplicity 1. The capped chorismate mutase cluster
example uses charge +1 and multiplicity 1. Use each recipe's YAML for the model,
precision, charge and spin settings. Record the model checkpoint and software
versions with your run.

## Choose a system

- [Chorismate mutase](ch_mutase/README.md)
- [WT PETase acylation and deacylation](petase/README.md)
- [NDPK](ndpk/README.md)
- [FSD-EY (1FME)](1fme/README.md)
- [512-water box](water/README.md)
- [NaCl in water](water_nacl/README.md)
- [NaCl in n-hexane](hexane_nacl/README.md)
- [Capped Ala15](ala15/README.md)
