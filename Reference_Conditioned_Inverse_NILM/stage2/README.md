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

To run the complete Stage 1 -> reference-bank -> Stage 2 pipeline, use the
project-level `main.py`:

```powershell
python ..\main.py
```

Pass `--data-path` when the prepared aggregate dataset is outside the default
local or training-machine paths.

The full pipeline now saves both stages under one experiment folder:

```text
results/pipeline_<timestamp>_reference/
├── stage1/
│   ├── best.pt
│   ├── training_history.csv
│   ├── loss_curve.png
│   └── embedding_validation.png / embedding_test.png
├── reference_bank.pt
└── stage2/
    ├── best.pt
    ├── history.csv / loss_detail.csv
    ├── training_loss.png / loss_components.png
    ├── validation_metrics.csv / validation_metrics.png
    ├── paper_metrics.png / paper_metrics.pdf / paper_metrics.svg
    ├── test/refit_house20/metrics.csv / metrics.png
    ├── test/ukdale_house2/metrics.csv / metrics.png
    └── waveforms/<split>/evaluate/<appliance>/...
```

`validation_metrics.png` is the per-appliance results table;
`live_validation_metrics.png` contains the validation metric curves.
`paper_metrics.png` uses the paper table layout: UK-DALE and REFIT column
groups, five appliances plus Avg., and seven metric blocks. Single-seed
results are shown without standard deviations. Its adjacent CSV records the
underlying values, and PDF/SVG versions remain sharp when scaled.
`paper_baseline_comparison.png` adds the saved MART-NILM baseline from
`reporting.baseline_run_dir` in `config/config.yaml`. Each best value is bold
(lower power errors, higher detection scores), including ties. These reference
metrics are used for reporting only.

Train the baseline once from the project directory with
`python main.py --conditioning none`. It is stored separately under
`results/baseline/mart_nilm_seed2026/`, including `best.pt`, configuration,
history, calibration, predictions, test metrics and figures. Running the same
command again reuses that checkpoint and saved metrics. If an evaluation split
is missing, only that split is evaluated; the baseline is not retrained.
New reference/ID reports prefer this saved baseline. Until it exists, reports
reuse the previously saved baseline at `reporting.baseline_run_dir`.
The cache directory is configured by `reporting.baseline_cache_dir` in the
single Stage-2 config file. A different baseline experiment should use a
different cache directory so the original comparison remains reproducible.
`--skip-training-plots` disables expensive epoch waveform snapshots; final
loss curves, result tables and final evaluation waveforms are still saved.
Historical runs stay at their original paths. To regenerate PNGs from saved
CSV files without training, run from this directory:

```powershell
python main.py --mode report --run-dir 'D:\path\to\existing\stage2_run'
```

The project-level entry also supports
`python main.py --report-only 'D:\path\to\existing\stage2_run'`.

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
