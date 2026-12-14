# Reference-conditioned MART-NILM experiment log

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

## Pending results

- Re-evaluate the original baseline checkpoint with the corrected dataset and
  compare every saved metric to the original run.
- Build the fixed bank from the Stage-1 remote checkpoint and its matching
  reference export.
- Train reference and ID controls with the same seed, dataset, hyperparameters,
  and checkpoint rule; compare validation first and report held-out houses only
  after configuration is fixed.
