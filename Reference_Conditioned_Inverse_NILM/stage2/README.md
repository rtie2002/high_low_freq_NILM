# Stage 2 MART-NILM baseline

This folder contains a standalone copy of the original MART-NILM data loader,
training loop, evaluation metrics, waveform plots, model, loss, and selected
configuration. The Stage-2 run now has one configuration file:
`config/config.yaml`. It contains both the dataset/evaluation section
(`experiment:`) and the MART-NILM model/training section. There is no separate
model YAML to keep synchronized.

The CSV data and normalization statistics are read from the original prepared
`mixed_ukdale_refit_5w_all_house_split` dataset used by the MART-NILM paper
checkpoint. The split and appliance order are unchanged. The older Stage-2
configuration pointed to `5w_house_split`, which has eight-week validation and
test blocks and cannot reproduce the paper checkpoint's metrics.
The model receives normalized aggregate power `[B, 1024]` and returns power
and state logits, each `[B, 1024, 5]`.

From this directory, use the NILM Python environment:

```powershell
& 'C:\Users\PC\anaconda3\envs\nilm\python.exe' main.py --mode train_evaluate
```

To score an existing MART-NILM checkpoint without training:

```powershell
& 'C:\Users\PC\anaconda3\envs\nilm\python.exe' main.py --mode evaluate --checkpoint 'D:\path\to\best.pt'
```

To run Stage 1, build the training-only reference bank, train Stage 2, and
evaluate the selected checkpoint in one sequence, run
`..\run_full_pipeline.ps1` from the project directory. Pass `-DataPath` when
the prepared aggregate dataset is outside the default training-machine path.

The original runner selects the best checkpoint from validation, then saves
per-appliance metrics, calibrated state results, and appliance ON-period and
background-range waveforms. Its default evaluation also covers the two held-out
house scenarios. Runs are stored under `stage2/runs/`.

For the controlled experiment, `--conditioning reference --reference-bank
<bank.pt>` uses five frozen Stage-1 event centroids. `--conditioning id` uses
five fixed orthogonal identity vectors through the same affine layer. Both
branches have identical trainable parameter counts and start from the same
zero affine transform. `--conditioning none` is the unchanged baseline.

The completed seed-2026 comparison, per-appliance CSVs, matched waveforms, and
interpretation are in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) and
`experiment_results/controlled_20261214/`. Full checkpoints and predictions
are on the training machine under
`D:\Raymond\high_low_freq_NILM_reference_experiment\Reference_Conditioned_Inverse_NILM\stage2\runs\`.
The fixed bank can be rebuilt with `stage1/build_reference_bank.py` using the
matching Stage-1 checkpoint and event manifest; that script checks their hash
and saves the selected event IDs and houses.
