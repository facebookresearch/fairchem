# Run your own fine-tune with UMA Nitro

[UMA Nitro](./ase_calculator.md#uma-nitro) runs a model that you
[fine-tune on your own data](./fine_tuning.md) if the model starts from
`uma-s-1p2p1` and keeps its architecture. The released
`uma-s-1p2p1-ft-r2scan` is one such model. It is `uma-s-1p2p1` fine-tuned on
r2SCAN data, with the single task `omat`. Nitro serves the released fine-tunes
as they are. Your own fine-tune takes three steps:

1. **Generate the checkpoint.** Pass `--base-model uma-s-1p2p1` to
   `create_uma_finetune_dataset.py`, because Nitro does not run fine-tunes of
   the default, `uma-s-1p1`. Keep `max_neighbors: 300` in the generated config.
   Training writes `checkpoints/final/inference_ckpt.pt` in a folder named
   after the run, under the config's `job.run_dir` (`/tmp/uma_finetune_runs/`
   by default). The commands below call that file
   `/runs/my_ft/checkpoints/final/inference_ckpt.pt`.
2. **Verify the checkpoint with the regression suite.** From a fairchem clone,
   build a baseline for the checkpoint and grade both Nitro modes against it.
   The suite runs Nitro on the checkpoint before you add its MD5 in step 3.
   Each GPU type runs its own Nitro kernels, so run this step on the GPU type
   that you will use.

   ```bash
   python -m regression_suite finetune /runs/my_ft/checkpoints/final/inference_ckpt.pt
   python -m regression_suite finetune /runs/my_ft/checkpoints/final/inference_ckpt.pt --profile nitro-fp32
   ```

   The first command builds the baseline and grades `md`. The second command,
   run from the same commit, reuses that baseline and grades
   `md_high_precision`. Each command exits 0 when every suite passes. Each
   suite reports the accuracy it reached: `PASS` or `PASS@FP32` for FP32-level
   accuracy, and `PASS@TF32` for TF32-level accuracy, which also passes. To try
   this step without a fine-tune of your own, pass `uma-s-1p2p1-ft-r2scan`
   instead of the path. To read the results, see
   [Check a fine-tune with one command](./regression_suite.md#check-a-fine-tune-with-one-command).

   The baseline is most of the cost: about 6 to 8 GPU-hours on a GB300,
   depending on the head, and more on older GPUs. Each Nitro grade adds about a
   quarter of a GPU-hour. On a SLURM login node the command submits its tasks as
   SLURM jobs that run in parallel, so with enough GPUs it finishes well under
   an hour after they start. Inside a SLURM job, or without `sbatch`, it runs
   them one after another on the local GPU. Pass `--run-on slurm` or
   `--run-on local` to choose, and `--dry-run` to print the plan without
   starting anything.
3. **Add the checkpoint's MD5 to the Nitro list,**
   `~/.fairchem/nitro_compatible_checkpoints.txt`. If `FAIRCHEM_CONFIG_DIR` is
   set, the list is in that directory instead. A retrained checkpoint has a new
   MD5, so verify it and add it again.

   ```bash
   mkdir -p ~/.fairchem
   md5sum /runs/my_ft/checkpoints/final/inference_ckpt.pt >> ~/.fairchem/nitro_compatible_checkpoints.txt
   ```

Then load the checkpoint in `md` or `md_high_precision`, with the task you
fine-tuned:

```python
from fairchem.core import FAIRChemCalculator
from fairchem.core.units.mlip_unit import load_predict_unit

predictor = load_predict_unit(
    "/runs/my_ft/checkpoints/final/inference_ckpt.pt",
    device="cuda",
    inference_settings="md",
)
calc = FAIRChemCalculator(predictor, task_name="omat")
```

When Nitro cannot run the checkpoint, `load_predict_unit` raises an error that
says why. An unlisted checkpoint gets the `md5sum` command of step 3. A
checkpoint whose config differs from the architecture of `uma-s-1p2p1` gets the
list of differences. A fine-tune of another UMA model gets a message to use UMA
1.2.1.
