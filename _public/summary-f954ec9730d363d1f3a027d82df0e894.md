# Common Tasks

This section provides practical guides for common tasks you will encounter when working with FAIRChem models. Whether you are running inference, training models, or integrating with simulation tools, these guides will help you get started quickly.

::::{grid} 1 2 2 3

:::{card} ASE Calculator
:link: ase_calculator
Use FAIRChem models with ASE for single-point calculations and relaxations.
:::

:::{card} Molecular Dynamics
:link: ./molecular_dynamics.md
Run NVT and NPT simulations directly with ASE or through reproducible Hydra configurations.
:::

:::{card} Batch Inference
:link: batch_inference
Efficiently run predictions on many structures using batched inference.
:::

:::{card} InferenceBatcher
:link: inference_batcher
Run many independent ASE simulations with concurrent batched inference for improved GPU utilization.
:::

:::{card} Dataset Creation
:link: ase_dataset_creation
Create custom datasets from ASE databases, CIF files, trajectories, and other formats.
:::

:::{card} Fine-tuning
:link: fine_tuning
Fine-tune pretrained UMA models on your own datasets for improved accuracy.
:::

:::{card} Fine-tunes on UMA Nitro
:link: ./nitro_fine_tunes.md
Verify your fine-tune of uma-s-1p2p1 with the regression suite, then run it with UMA Nitro.
:::

:::{card} Training
:link: training
Train models from scratch using the FAIRChem training framework.
:::

:::{card} Evaluation
:link: evaluation
Evaluate pretrained models on standard benchmarks and metrics.
:::

:::{card} Numerical Regression Suite
:link: regression_suite
Check that an inference profile or code change reproduces the reference numbers.
:::

:::{card} Benchmarks
:link: benchmark
Run downstream property benchmarks like relaxations, elastic tensors, and phonons.
:::

:::{card} LAMMPS Integration
:link: lammps
Use FAIRChem models with LAMMPS for large-scale molecular dynamics simulations.
:::

:::{card} Workflows
:link: workflows
Integrate FAIRChem with QuAcc for complex molecular simulation workflows.
:::

::::
