# Reference-conditioned MART-NILM experiment log

## 2026-12-14: unified pipeline outputs and missing figures

- Full runs now use `results/pipeline_<timestamp>_<mode>/stage1` and `stage2`
  under one parent. The bank is stored in that parent; the Stage-1 checkpoint
  is passed by its exact path, rather than selected by modification time.
- The full pipeline's `--skip-training-plots` previously suppressed the
  monitor's final loss curves as well as intermediate waveform snapshots.
  Final loss/validation curves are now exported even with that flag.
- Every final evaluation saves a PNG table next to its metrics CSV, with all
  appliance rows and the original overall row. Rendering does not recompute
  or change metric values. Validation curves use `validation_metric_curves.png`
  so they cannot overwrite the table `validation_metrics.png`.
- `main.py --report-only <stage2-run>` regenerates figures from saved CSVs;
  no training, threshold calibration, or model inference is performed.
- The final test call no longer repeats validation inference: the selected
  checkpoint's validation results and calibration already exist.
- The final report also exports `paper_metrics.png`, PDF, SVG and CSV with
  UK-DALE/REFIT groups and metric/method rows, matching the paper table layout.
  Single-seed runs have no invented standard deviation or baseline numbers.
- Recovered the completed remote `pipeline_20261214_223949_reference` under
  `results/pipeline_20261214_223949_reference/{stage1,stage2}` by copying its
  outputs and the bank-linked Stage-1 run. Original folders were retained.
  Report-only export produced loss curves and all three appliance metric PNGs;
  all three metric CSV hashes match the originals. There are 150 waveform PNGs.
- Added a paper-style comparison with the saved seed-2026 MART-NILM baseline,
  with best cells bold. Latest-run normalization, CSV definitions and evaluation
  settings match the controlled comparison. No baseline was retrained.
- Future baseline training uses a separate seed-specific cache. Completed
  baseline checkpoints/metrics are reused; incomplete evaluation is finished
  without another baseline training run.

## 2026-12-14: baseline audit and controlled design

- The remote repository has unrelated modified and untracked files. A separate
  worktree at `D:\Raymond\high_low_freq_NILM_reference_experiment` preserves
  the original remote checkout and its results.
- Original MART-NILM paper checkpoint:
  `D:\Raymond\high_low_freq_NILM\multi_appliances_NILM\runs\paper_5w\table_v\mart_nilm\seed_2026\best.pt`.
- First migrated evaluation used `mixed_ukdale_refit_5w_house_split` and gave
  validation macro MAE 16.835 W, macro F1 0.756. This is **not comparable** to
  the original run because its saved `config_merged.yaml` specifies
  `mixed_ukdale_refit_5w_all_house_split`; original validation macro MAE was
  18.252 W, macro F1 0.743. The Stage-2 experiment config is corrected to the
  paper dataset. Exact re-evaluation remains to be checked.
- Stage-1 bank construction uses only houses listed as training houses in the
  Stage-1 checkpoint, checks the source manifest SHA256, and records selected
  event IDs and houses. Five normalized 128-dimensional centroids are frozen.
- Reference and ID controls insert the same zero-initialized affine map after
  each appliance head's feature encoder. The ID vectors are fixed orthogonal
  vectors. Both controls have equal trainable parameter counts. The baseline
  path has no conditioner.
- A narrow local check verified exact identity at initialization, equal
  trainable parameter counts for reference and ID, and nonzero gradients for
  the affine weights.
- Corrected-dataset baseline re-evaluation on the training GPU produced
  validation macro MAE 18.253 W and macro F1 0.743, versus the original
  rounded report of 18.252 W and 0.743. The remaining sub-0.01 W differences
  coincide with the current CSV/statistics copy differing from the original
  run. Fifty validation waveform PNGs were saved.
- The fixed bank was built successfully from the matching remote Stage-1
  checkpoint and manifest. Output shape is `[5, 128]`.
- A one-epoch reference narrow check completed training and validation and
  saved `best.pt` with 1,405,850 trainable parameters. It was stopped during
  its expensive end-of-training plot export (more than 300 PNGs), after the
  checkpoint existed. Formal runs disable training-time plots and use final
  evaluation to save waveforms.
- The narrow checkpoint was separately loaded and evaluated on validation:
  macro MAE 40.055 W, macro F1 0.453 after only one epoch. This confirms the
  checkpoint and evaluation path; it is not a meaningful performance result.
- `run_controls.ps1` executes reference and ID runs sequentially with seed
  2026, the same original MART dataset and training config, 150 configured
  epochs, validation checkpoint selection, and final validation evaluation.
  The test houses are excluded until validation comparison is complete.

## Completed controlled run: seed 2026

All three models were evaluated with the corrected five-week all-house data,
the same Stage-2 metric code, and validation-calibrated state thresholds. The
reference and ID controls were trained from scratch for 150 epochs, with the
same seed, 1,405,850 trainable parameters, loss, augmentation, optimizer, and
validation checkpoint rule. Both jobs exited with code 0. Training time was
8m 17s each. The reference best epoch was 134; ID best epoch was 122. The
existing MART-NILM baseline checkpoint has 1,372,826 parameters.

| Split | Model | Macro MAE (W) ↓ | Macro F1 ↑ | Macro AP ↑ |
| --- | --- | ---: | ---: | ---: |
| Validation | MART baseline | 18.253 | 0.743 | 0.777 |
| Validation | Reference | **17.163** | 0.742 | **0.781** |
| Validation | ID control | 18.266 | **0.746** | 0.778 |
| REFIT 20 test | MART baseline | 11.133 | 0.697 | 0.742 |
| REFIT 20 test | Reference | **10.664** | **0.710** | 0.729 |
| REFIT 20 test | ID control | 11.104 | 0.709 | **0.749** |
| UK-DALE 2 test | MART baseline | **7.407** | **0.879** | 0.935 |
| UK-DALE 2 test | Reference | 7.425 | 0.847 | 0.911 |
| UK-DALE 2 test | ID control | 7.473 | 0.877 | **0.939** |

The reference vectors lower validation MAE versus both controls and improve
REFIT 20 MAE/F1. They do **not** improve UK-DALE 2: macro F1 falls by 0.032
versus MART. UK-DALE microwave F1 is 0.691 for reference, 0.799 for MART,
and 0.814 for ID. Its microwave AP is 0.645 for reference versus 0.756 and
0.774. Reference microwave ON MAE is also higher on validation (596 W versus
504 W baseline and 476 W ID) and both test houses (REFIT 562 W versus 411/361;
UK-DALE 422 W versus 202/181). The MAE gain appears to favor lower OFF power
error while harming some true ON periods.

Fridge false-positive rates remain high: validation 0.174 for reference,
REFIT 20 0.400, and UK-DALE 2 0.107. This conditioning does not resolve the
background-versus-fridge ambiguity. The REFIT 20 background-range plot shows
long false-ON fridge predictions even while the reference fridge trace is
OFF. One UK-DALE 2 microwave ON plot shows all three models detecting that
event, so this example alone does not represent the global F1 difference.
These are one-seed results; no significance claim is made. The fixed per-class
centroid may mainly convey identity, which is why the ID control is essential.
This Stage-2 experiment is direct supervised disaggregation, **not inverse
optimization**. A stronger next design would use event-specific references
or query-dependent matching, assessed on validation before another test
evaluation.

Raw per-appliance metrics and the three matched UK-DALE microwave plots are in
the corresponding `baseline/`, `reference/`, and `id/` subfolders under
`experiment_results/controlled_20261214/`. The same subfolders have matched
UK-DALE fridge context plots and REFIT 20 long background-range plots for all
three models. Full checkpoints, histories,
validation and test predictions, calibration files, metric tables and waveform
collections remain on the training machine under:

`D:\Raymond\high_low_freq_NILM_reference_experiment\Reference_Conditioned_Inverse_NILM\stage2\runs\`

The reference bank is copied to
`experiment_results/controlled_20261214/reference/reference_bank.pt`. Its source
Stage-1 checkpoint and manifest were checked at bank creation; event IDs,
houses and manifest hash are in the bank payload. The original remote checkout
and its unrelated changes were preserved.
