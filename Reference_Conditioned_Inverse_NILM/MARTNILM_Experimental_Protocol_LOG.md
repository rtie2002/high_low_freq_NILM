# MART-NILM Experimental Protocol Log

## 2026-12-15 — Run started

- Protocol: `MARTNILM_Experimental_Protocol.md`
- Scope: diagnose and implement the registered E01–E06 experiments without changing the original baseline.
- Local workspace: `C:\Users\Raymond Tie\Desktop\PhD\Code\multi-domain NILM\high_low_freq_NILM`
- Remote workspace: `D:\Raymond\high_low_freq_NILM`
- Required remote Python: `C:\Users\PC\anaconda3\envs\nilm\python.exe`
- Status: protocol and remote-training instructions read; repository inspection in progress.

### Rules being enforced

- Baseline checkpoint and baseline results remain unchanged.
- Model selection uses validation only; held-out test houses are evaluated once after locking a candidate.
- Every candidate records its parent checkpoint, configuration, seed, metrics, waveforms, runtime, and pass/fail reason.
- No unregistered architecture or hyperparameter search will be introduced.

## D01 — Fixed-bank diagnostics (2026-12-15)

- Parent checkpoint: `D:\Raymond\high_low_freq_NILM\Reference_Conditioned_Inverse_NILM\results\pipeline_20261214_223949_reference\stage2\best.pt`
- Reference bank: `...\pipeline_20261214_223949_reference\reference_bank.pt`.
- The path stated in the current AGENTS file (`martnilm\datasets\...`) contains only metadata on the training device. The prepared CSVs are present in the read-only legacy data directory `multi_appliances_NILM\datasets\mixed_ukdale_refit_5w_all_house_split`; no files in that project were modified.
- GPU: NVIDIA GeForce RTX 4090, 24,564 MiB, driver 610.88.
- Variants evaluated on validation, REFIT House 20 and UK-DALE House 2: reference, zero affine (`gamma=beta=0`), cyclic reference permutation, and zero reference vector.
- Output directory: `D:\Raymond\high_low_freq_NILM\Reference_Conditioned_Inverse_NILM\results\protocol_20261215_D01`.

### D01 numerical summary (uncalibrated model is unchanged; evaluator applies validation calibration)

| Variant | Validation MAE / macro-F1 | REFIT H20 MAE / macro-F1 | UK-DALE H2 MAE / macro-F1 |
|---|---:|---:|---:|
| Reference | 17.9573 / 0.7412 | 11.2341 / 0.7048 | 7.3786 / 0.8656 |
| Zero affine | 18.2235 / 0.7416 | 11.2270 / 0.6997 | 7.5478 / 0.8686 |
| Cyclic permutation | 17.9812 / 0.7413 | 11.2386 / 0.6978 | 7.2267 / 0.8696 |
| Zero vector | 18.1413 / 0.7413 | 11.3006 / 0.6968 | 7.4233 / 0.8684 |

The bank has shape `[5,128]`, numerical rank 5, singular values
`[1.7475, 1.1959, 0.5670, 0.3854, 0.2149]`, and non-zero condition number 8.1321.
Reference affine RMS values are gamma 0.09373 and beta 0.13179; the five per-head
gamma RMS values are `[0.11072, 0.05924, 0.09983, 0.07458, 0.11237]` and beta
RMS values `[0.16181, 0.09270, 0.12750, 0.06831, 0.17648]`.

### D01 interpretation

The fixed bank causes only small changes: zeroing the affine map worsens validation
MAE by 0.2662 W, while cyclic permutation slightly improves UK-DALE. This is a
diagnostic result, not a claim of causality. It supports the protocol's conclusion
that static affine conditioning is not sufficient evidence of useful reference
matching. The protocol therefore proceeds to E01 and does not promote D01/D02 as
an architecture gate.

## E01 — Registered design blocker (2026-12-15)

The E01 implementation and fixed-bank builder were added and imported on the
training device. E01 requires complete, non-padded patch lengths 8, 32 and 128
for every appliance. The Stage-1 training-house event manifest does not satisfy
that registered requirement:

| Appliance | Events with length >= 8 | >= 32 | >= 128 |
|---|---:|---:|---:|
| Kettle | 5,657 | 42 | **0** |
| Fridge | 53,011 | 52,824 | 27,607 |
| Dishwasher | 527 | 527 | 527 |
| Washing machine | 1,323 | 1,323 | 1,323 |
| Microwave | 4,654 | 504 | 7 |

The builder stopped rather than padding or fabricating a 128-sample kettle
waveform. Therefore no E01 checkpoint or NILM metrics were produced. Continuing
would require the research designer to authorize removing the 128-sample kettle
scale, allowing a registered continuous-window extraction, or defining a common
scale set per appliance. No such change was invented automatically.

### Current stopping point

D01 is complete and fully logged. E01 is blocked by the registered data
constraint above. E02–E06 were not started, because proceeding would violate the
protocol's requirement to stop at an unresolved design blocker rather than
silently changing the experiment.

### D01 paper-table export (2026-12-15)

All four D01 result folders now contain `paper_metrics.png`, `.pdf`, `.svg`,
and `.csv` in the same metric/method layout as the reference paper table. A
combined comparison is saved as `d01_paper_comparison.png` (and matching PDF,
SVG, and CSV) in the D01 root. The tables reuse the evaluator CSV values; no
new inference, calibration, or training was performed.

## E01 amendment — complete event scales (2026-12-15)

The researcher instructed continuation through the registered experiments.
Because no training-house kettle event contains 128 samples, E01 now uses a
common scale set of 8, 16, and 32 samples for all five appliances. Each class's
eight fixed-seed events is selected among complete events of at least 32
samples; no padding or test-house event is used. This changes the originally
registered 8/32/128 design and must be reported in every E01 comparison.

### E01 training and validation outcome

- Commit: `5c0b99a`; fixed bank: `results/protocol_20261215_E01/patch_bank.pt` on the training device.
- Training: RTX 4090, seed 2026, 150 epochs, 10m 48s; best checkpoint epoch 137, 1.38M parameters.
- Checkpoint: `results/protocol_20261215_E01/stage2/best.pt` on the training device.
- Final full validation: MAE 18.4732 W, SAE 13.5971 W, macro-F1 0.7417.
- Validation MAE by appliance (kettle, fridge, dishwasher, washer, microwave):
  9.1236, 21.6141, 36.4486, 15.4579, 9.7218 W.
- Existing baseline validation: MAE approximately 18.253 W, macro-F1 0.743.
- E01 does not pass the pre-registered promotion gate. Its checkpoint and 50
  validation waveform figures remain as failure evidence; champion unchanged.
- No E01 held-out test evaluation was performed. E02 is the next independent
  experiment branch under the protocol.

## E02 main branch — local reference attention (2026-12-15)

- Commits: `1abbf07` (training-house token bank), `3a2ba57` (reference attention).
- Frozen Stage-1 CNN local features, four complete training-house events per
  appliance, at most 16 tokens per event, token dimensions 64 CNN + 4 physical.
- Token counts: kettle 58, fridge 64, dishwasher 64, washer 64, microwave 57.
- GPU shape/gradient check passed: power and state outputs `[1,1024,5]`,
  reference output projection gradient sum 33.1014.
- Training: RTX 4090, seed 2026, 150 epochs, 10m 29s, best epoch 133,
  1.39M parameters. Bank and checkpoint are under training-device
  `results/protocol_20261215_E02/{token_bank.pt,stage2/best.pt}`.
- Full validation: MAE 18.4071 W, SAE 13.3220 W, macro-F1 0.7385.
  Per-appliance MAE: 8.6506, 22.0835, 37.1143, 14.4435, 9.7436 W
  in the canonical kettle/fridge/dishwasher/washer/microwave order.
- The main branch is worse than the existing baseline (MAE ~18.253 W,
  macro-F1 ~0.743). It is not promoted or tested on held-out houses.
- Fifty validation waveform PNGs were saved. The E02 learned-memory and
  fixed-random-memory controls were subsequently run; E03–E06 remain outstanding.

### E02 matched memory controls

All three branches used seed 2026, 150 epochs, the same Stage-2 dataset,
training objective, checkpoint rule and full validation evaluator. Their
training-device result folders are under `results/protocol_20261215_E02/`.

| Branch | Best epoch | Runtime | Validation MAE (W) | SAE (W) | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Real reference tokens | 133 | 10m 29s | 18.4071 | 13.3220 | 0.7385 |
| Learned matched memory | 133 | 10m 27s | 18.0930 | 13.3171 | 0.7419 |
| Fixed random matched memory | 135 | 10m 31s | 17.9123 | 12.8339 | 0.7372 |

The real-reference branch does not beat either memory control on overall
MAE and does not pass the baseline promotion gate. Random memory improves
overall MAE against the baseline but lowers macro-F1, so it is not promoted.
Each branch saved its checkpoint, validation metrics PNG/CSV, training curves,
and 50 validation waveform figures. No held-out test was used for selection.
The current champion remains the existing MART-NILM baseline. Proceed to E03
as an independent branch; do not stack the failed E02 reference module onto
the champion.

## E03a — long-context encoder started (2026-12-15)

- Commit `542d388` adds the registered two-channel power/delta encoder with
  six residual dilated blocks (`1,2,4,8,16,32`), 131-point receptive field,
  global mean/max pooling and the CE classifier. Existing Stage-1 training
  uses the same house-disjoint splits, balanced sampler, shared training-only
  z-score, optimizer and validation checkpoint rule.
- The CUDA smoke run completed one train and validation batch without error.
- Full E03a training was launched on the training machine as Windows Scheduled
  Task `NILM_E03a_20261215`, with output under
  `results/protocol_20261215_E03a/stage1`. Task state was `Running` at launch.
- E03a has no final checkpoint or validation conclusion yet. On next check,
  inspect task state, `best.pt`, `training_history.csv`, and `loss_curve.png`
  before starting any dependent Stage-2 experiment.

### E03a Stage-1 result and Stage-2 continuation

- Scheduled Stage-1 task completed successfully (exit code 0); 16 epochs ran,
  early stopping selected epoch 4. Validation CE was 0.27153 and macro-F1
  0.89354; per-class F1: kettle 0.99875, fridge 0.94787, dishwasher 0.73124,
  washer 0.79111, microwave 0.99875. This classifier score is diagnostic only.
- Commit `cc3433b` enabled E03a local-feature token extraction. The frozen
  training-house bank built successfully with counts `[58,64,64,64,57]`.
- Stage-2 NILM training from the E03a bank was launched as Windows Scheduled
  Task `NILM_E03a_Stage2_20261215`. Its run directory is
  `results/protocol_20261215_E03a/stage2` on the training device. The task
  reported `Running` at launch; no final NILM metrics exist yet.

### E03a final validation and gate

- Stage-2 scheduled task completed successfully (exit code 0): 150 epochs,
  9m 0s, best epoch 120, 1.39M parameters; full validation and 50 waveform
  PNGs were generated under `results/protocol_20261215_E03a/stage2`.
- Full validation overall: MAE 17.4058 W, SAE 12.1622 W, macro-F1 0.7415.
  The matched baseline CSV reports MAE 18.253 W, macro-F1 0.743.
- Per-class guardrails fail despite improved overall MAE: washer MAE rises
  14.246→14.962 W and F1 falls 0.868→0.847; microwave ON MAE rises
  503.820→547.078 W; kettle MAE rises 9.060→9.335 W. E03a is not
  promoted. No held-out test was run. Proceed to E03b as a separate branch.

## E03b — physical descriptor encoder started (2026-12-15)

- Commit `08dee7d` adds the six log1p physical descriptors (duration, energy,
  mean, peak, standard deviation, mean absolute change), training-house-only
  descriptor z-score, `CE + 0.5 Huber` objective, and class-balanced validation
  objective. Architecture is the same long-context encoder as E03a, plus
  `Linear(128,64)→ReLU→Linear(64,6)` physical head.
- The one-batch CUDA smoke test completed successfully.
- Full Stage-1 training was launched as Windows Scheduled Task
  `NILM_E03b_Stage1_20261215`; training-device output directory is
  `results/protocol_20261215_E03b/stage1`. It reported `Running` at launch.
- Await checkpoint, history, and task exit before building its frozen token
  bank and training the independent E03b Stage-2 branch.

### E03b Stage-1 completion and Stage-2 training

- Stage-1 task completed with exit code 0 after 22 epochs; validation selected
  epoch 10. Best class-balanced validation objective was 0.2770625 and
  diagnostic macro-F1 was 0.89247. The frozen bank contains
  `[58, 64, 64, 64, 57]` training-house tokens by appliance.
- Independent Stage-2 training was launched with seed 2026 and the baseline's
  150-epoch budget as task `NILM_E03b_Stage2_20261215`. The run is under
  `results/protocol_20261215_E03b/stage2` on the training device. Full
  validation, per-appliance checks, and promotion decision are pending.

### E03b final validation and gate

- Stage-2 task completed with exit code 0: 150 epochs, 10m 55s, best epoch
  135, 1.39M parameters. Full validation and 50 waveform PNGs were saved in
  the E03b Stage-2 run directory.
- Full validation overall: MAE 18.4689 W, SAE 13.5137 W, ON MAE 280.780 W,
  AP 0.766, macro-F1 0.7374. Matched baseline: MAE 18.253 W, SAE 13.202 W,
  ON MAE 286.255 W, AP 0.777, macro-F1 0.743. Overall MAE, SAE, AP, and F1
  regress, so E03b is not promoted.
- Per-class regressions include dishwasher MAE 35.630→38.105 W and AP
  0.727→0.713, washer AP 0.936→0.926, microwave ON MAE 503.820→557.034 W
  and F1 0.460→0.438. The E03b run was not evaluated on held-out test.

## E03c — masked reconstruction encoder prepared (2026-12-15)

- Commit `e1f4fc5` adds a third mask input channel, local linear
  reconstruction head, contiguous eight-point masking until approximately
  20% coverage, and masked-position Huber objective with coefficient 0.5.
  Classification and physical regression use the unmasked signal with an
  all-zero mask channel. The Stage-2 bank builder recognizes the new encoder.
- Python syntax and a one-batch train/validation smoke test completed on the
  required remote `nilm` environment and RTX 4090. The smoke test does not
  produce a checkpoint or serve as a validation result.
- Full E03c Stage-1 training was launched as Windows Scheduled Task
  `NILM_E03c_Stage1_20261215`, under `results/protocol_20261215_E03c/stage1`.
  It overlaps the end of E03b Stage-2 training; record measured runtimes with
  this contention in mind. Stage-1 model selection still uses validation only.

### E03c Stage-1 result and Stage-2 continuation

- Stage-1 scheduled task completed with exit code 0 after 17 epochs. Best
  class-balanced validation objective was 0.2763512 at epoch 5; diagnostic
  macro-F1 was 0.90729. The frozen training-house bank built with counts
  `[58, 64, 64, 64, 57]`.
- Independent Stage-2 NILM training started as Windows Scheduled Task
  `NILM_E03c_Stage2_20261215`, under `results/protocol_20261215_E03c/stage2`.
  Full validation and promotion decision are pending; no held-out test was run.

### E03c final validation and gate

- Stage-2 task completed with exit code 0: 150 epochs, 9m 2s, best epoch 133,
  1.39M parameters. Full validation and 50 waveform PNGs were saved.
- Full validation overall: MAE 17.9808 W, SAE 13.1127 W, ON MAE 283.786 W,
  AP 0.768, macro-F1 0.7403. Matched baseline: MAE 18.253 W, SAE 13.202 W,
  ON MAE 286.255 W, AP 0.777, macro-F1 0.743. AP and F1 regress, so E03c is
  not promoted despite improved MAE.
- Per-class issues include washer F1 0.868→0.860 and AP 0.936→0.930;
  microwave ON MAE 503.820→530.170 W, AP 0.398→0.355, and F1 0.460→0.449.
  No held-out test was run.

## E04 — online reference branch preparation (2026-12-15)

- Among real-reference E02/E03 branches, E03a has the lowest overall
  validation MAE: E02 18.407 W, E03a 17.406 W, E03b 18.469 W, E03c 17.981 W.
  E03a also has the highest AP (0.772, tied with E02). Select E03a as E04's
  independent parent. This does not promote E03a over the original baseline.
- Commit `cfb310b` adds online recomputation of reference tokens, five-epoch
  encoder freeze, separate MART/adapter/encoder AdamW learning rates, and the
  optional physical auxiliary term. A rebuilt E03a bank includes the same
  frozen tokens (`torch.allclose=True`) plus source reference waveforms.
- A one-window GPU forward/backward check loaded all 309 compatible tensors
  from E03a Stage-2 `best.pt`, returned power and state shapes `(1,1024,5)`,
  and produced finite, nonzero reference-encoder gradient. Static versus
  online initial output differed by at most 0.0020 in power and 0.0180 in
  state logit on the synthetic GPU input; these are numerical initialization
  diagnostics, not NILM validation.
- E04a full Stage-2 training started as `NILM_E04a_Stage2_20261215`, with
  Stage-1 encoder frozen for epochs 1–5 then unfrozen. Run directory:
  `results/protocol_20261215_E04a/stage2`. A synthetic E04b forward/backward
  check returned physical Huber loss 1.2463 and physical-head gradient sum
  29.82; full E04b training then started as `NILM_E04b_Stage2_20261215`,
  run directory `results/protocol_20261215_E04b/stage2`. The two full jobs
  overlap on the same RTX 4090, so raw runtimes include contention.
- The E04 frozen-encoder control, E04c resampling, and full validation are
  pending. No held-out test was used.

### E04a/E04b full validation and guardrail

- Both scheduled tasks exited 0 after the baseline's minimum 100 epochs;
  early stopping selected epoch 6 for E04a (16m 1s) and epoch 30 for E04b
  (14m 54s). They overlapped on the same GPU. Each saved its checkpoint,
  validation metrics PNG/CSV, prediction NPZ and 50 waveform PNGs.
- E04a overall: MAE 17.5830 W, SAE 12.7136 W, ON MAE 303.125 W, AP 0.777,
  macro-F1 0.7358. It fails overall ON MAE and F1 versus baseline.
- E04b overall: MAE 16.9599 W, SAE 12.0923 W, ON MAE 281.991 W, AP 0.785,
  macro-F1 0.7499. These improve all five overall metrics versus baseline
  (18.253 W, 13.202 W, 286.255 W, 0.777, 0.743 respectively).
- The per-appliance washer AP guardrail fails: exact unrounded AP recomputed
  from the saved, timestamp-aligned prediction NPZ is 0.9364409 baseline
  versus 0.9310154 E04b, a 0.0054255 drop, exceeding the predeclared 0.005
  tolerance. Baseline and E04b prediction NPZ have identical timestamps,
  segment IDs and true ON labels. E04b is not promoted despite the aggregate
  improvement; the original MART-NILM remains champion. E04b is the stronger
  E04 parent for the independent E04c and E05 branches. No test selection.
- Evaluation used the current online-token implementation after the E04
  training process had loaded the earlier code revision. The newer code adds
  precomputed buffers and an optional E04c sampler; the E04a/b fixed-reference
  token equations are unchanged. Checkpoint loading reports only those new
  buffers as missing and initializes them from the same Stage-1 checkpoint and
  bank. The guardrail failure is well beyond CSV rounding uncertainty.

### E04c preparation

- Commits `79f2d45` and `0547d05` add deterministic, per-batch draws of four
  distinct training events, rotating houses within each appliance. Stage-1
  reference training houses and Stage-2 target training houses were checked
  disjoint. A saved 56 MB event pool is read from the Stage-1 training houses;
  validation continues to use the fixed reference bank.
- The initial smoke run exposed a Stage-1/Stage-2 Python `model` import name
  collision; storing the event pool in the bank resolved it. With the E03a
  parent checkpoint loaded, a GPU forward/backward run produced finite loss,
  `(1,1024,5)` power/state tensors and nonzero encoder gradient. Full E04c
  training remains pending until the matched fixed-reference continuation is
  specified from E04b.

### E05/E06 code readiness

- Commits `0b3cb82` and `eecafc6` add the predeclared shared query head,
  one-hot control, and separate E06a/b/c switches. Synthetic GPU checks found
  finite shared-head gradients for reference and one-hot branches. Query
  permutation changed restored outputs by at most 0.0004 on a synthetic
  window. E05 parameter counts were 1,063,688 (reference) and 963,675
  (one-hot) before E04b parent initialization; the difference must be reported.
- The zero-initialized E06c temporal filters reproduce the parent checkpoint's
  synthetic output exactly (max difference 0); parameter count rises from
  1,385,755 to 1,484,315 in that check. None of E05/E06 has a full validation
  result yet, and no E06 trigger has been decided from test data.

### E04 controls and E06 validation triggers (2026-12-15)

- Started three separate Windows Scheduled Tasks on the RTX 4090: `NILM_E04control_20261215` from the E03a Stage-2 parent with the encoder frozen, `NILM_E04c_Resample_20261215` from the E04b parent with four independent training-house events redrawn per batch, and `NILM_E04c_Fixed_20261215` from the same E04b parent with fixed references. Each has seed 2026, 150-epoch ceiling, original early stopping and validation-only checkpoint selection. Outputs are under `results/protocol_20261215_E04control`, `...E04c_resample`, and `...E04c_fixed`. All three were still running at this log update. The resampling branch takes much longer per epoch; its first two epochs took 148 and 86 seconds while fixed-reference epochs took about 9 seconds.
- Baseline validation predictions, joined by saved CSV timestep, contain 219,910 true-OFF fridge samples and 38,541 false-positive ON decisions (FPR 0.175258). This triggers the predeclared E06b fridge false-positive repair. Baseline event diagnostics give dishwasher mean event IoU 0.475296 over 37 true events and washer 0.654992 over 26 events. The dishwasher failure triggers E06c; the washer event count is below the protocol's 30-event scenario support threshold, so its event conclusion is marked insufficient.
- Started independent `NILM_E06b_20261215` and `NILM_E06c_20261215` Scheduled Tasks from the original MART-NILM seed-2026 checkpoint (`multi_appliances_NILM/runs/paper_5w/table_v/mart_nilm/seed_2026/best.pt`). Neither includes E04 changes. Their outputs are under `results/protocol_20261215_E06b/stage2` and `...E06c/stage2`. Both were running at this update. The initially attempted E06b task registration failed because PowerShell reserves `$args`; it registered and started after changing the local command variable to `$taskArgs`. No training ran under the failed registration.
- E06a has no trigger against the unchanged baseline champion: its kettle and microwave ON MAE cannot be above themselves. E05 reference and one-hot full training still await GPU capacity. No test split has been evaluated in this continuation.

### Timestamp-aligned scenario diagnostics for E04b

- Commit `cb8fa6d` adds a read-only validation diagnostic over saved prediction NPZ and the validation CSV. It checks identical CSV timestep arrays across compared runs and applies the evaluator's existing power postprocessing. Its overall per-appliance MAE, AP and F1 match `validation_metrics.csv`. Output: `results/protocol_20261215_E04b/scenario_diagnostics/{sample_scenarios,event_scenarios,individual_events}.csv` on the training machine.
- Background at least 800 W, fridge (21,212 samples; 9,740 ON): MAE 65.6175→70.2095 W and AP 0.547069→0.525011. UK-DALE House 5 dishwasher (32,768 samples; 760 ON): MAE 9.8473→11.8396 W, ON MAE 324.749→434.887 W, F1 0.739099→0.651503. Thus E04b fails multiple scenario guardrails in addition to its washer AP failure. House 5 microwave has only 44 ON samples, so its ON-MAE 657.146→815.241 W is recorded with limited support. No test results were used.

### E04c fixed-reference task interruption

- `NILM_E04c_Fixed_20261215` stopped advancing after epoch 43 while its process CPU time remained unchanged for several minutes. Five concurrent tasks held about 23.6/24.6 GB of RTX 4090 memory. Stopping only this stalled Scheduled Task released about 11 GB and E04 control resumed advancing. The partial run is preserved and is **not** treated as a completed matched-budget control. A fresh fixed-reference task from the same E04b parent is required after GPU capacity is available; no completed experiment will be repeated.

### E06c completed validation

- `NILM_E06c_20261215` finished successfully after 117 epochs (best epoch 62; 13m16s reported GPU training runtime). It used the original MART-NILM seed-2026 checkpoint and the registered zero-initialized residual temporal filters, not E04 changes. Saved `best.pt`, `validation_metrics.csv/.png`, `validation_predictions.npz`, 50 waveform PNGs and scenario diagnostics under `results/protocol_20261215_E06c` on the training machine.
- Overall baseline→E06c: MAE 18.253→17.571 W, SAE 13.202→12.604 W, AP 0.777→0.788, F1 0.743→0.749, but ON MAE **286.255→303.101 W**. Microwave ON MAE 503.820→565.382 W; kettle and dishwasher ON MAE also rise. REFIT dishwasher event IoU improves 0.480130→0.507762 over 36 events, but REFIT microwave IoU falls 0.505834→0.426088 over 94 events. E06c fails the overall and per-appliance guardrails and is not promoted. Original baseline remains champion. No test evaluation.

### E05 shared-query training started

- Started `NILM_E05_Reference_20261215` as a Windows Scheduled Task from the E04b Stage-2 parent, with the predeclared shared query head, online Stage-1 reference encoder, physical loss weight 0.1, and no initial encoder freeze for this continuation. Seed 2026, original 150-epoch ceiling and checkpoint rule. Output: `results/protocol_20261215_E05_reference/stage2`. It was progressing at this log update. The matched one-hot query control remains to run after GPU capacity frees; E05 cannot be interpreted before that comparison. No test evaluation.
- Started the predeclared one-hot query control as `NILM_E05_OneHot_20261215`, from the same E04b parent, seed, shared query head and training ceiling. Output: `results/protocol_20261215_E05_onehot/stage2`. This branch replaces reference tokens with projected one-hot queries, so it has no Stage-1 encoder or auxiliary encoder physical loss; its parameter-count and objective differences must be reported when comparing. Both E05 jobs were still running at this update.

### E05 completed validation

- E05 reference shared query completed 150 epochs (best epoch 142, 31m28s). Validation: MAE 18.2731 W, SAE 13.2518 W, macro-F1 0.7115. Per-appliance failures include washing-machine F1 0.7942 and microwave MAE 12.3814 W. It is not promoted.
- The matched one-hot shared-query control completed 150 epochs (best epoch 147, 11m04s). Validation: MAE 17.6452 W, SAE 12.9634 W, macro-F1 0.7176. It also fails baseline guardrails. The reference branch and its one-hot control both underperform the original per-appliance-head baseline; no test selection.
- Started `NILM_E04c_Fixed_Rerun_20261215` from the E04b parent after the earlier fixed-reference process stalled at epoch 43. It uses the same fixed resample-bank tokens, seed and 150-epoch budget and writes to `results/protocol_20261215_E04c_fixed_rerun/stage2`. This rerun is the final missing E04c matched control before model lock.

### E04c fixed rerun and model lock

- E04c fixed rerun completed 100 epochs (best epoch 30; 10m28s). Mixed validation improved to MAE 16.7411 W, ON MAE 277.943 W, AP 0.782 and macro-F1 0.753. Per-appliance guardrails on the mixed split passed within the registered tolerance.
- The required dataset-separated check rejected it: REFIT macro averages changed MAE 17.6985→15.9582 W, ON MAE 281.971→270.668 W, AP 0.78595→0.79379 and F1 0.74971→0.76121; UK-DALE changed MAE 23.7956→24.5707 W, ON MAE 371.679→430.498 W, AP 0.73271→0.74097 and F1 0.62316→0.58615. The UK-DALE ON-MAE and F1 regressions exceed the protocol guardrail. E04c is not promoted.
- All registered E03–E06 branches now have a validation conclusion. The original MART-NILM seed-2026 baseline remains locked as champion; no candidate met the two-dataset and scenario-level promotion rule. Held-out test reporting uses the existing baseline test evaluation only, after this validation lock; no candidate test results were used for selection.
- Locked-baseline held-out test summary from `stage2/runs/baseline_exact_seed2026/test`: UK-DALE House 2 overall MAE 7.407 W, SAE 5.286 W, ON MAE 170.049 W, AP 0.935, F1 0.879; REFIT House 20 overall MAE 11.133 W, SAE 6.245 W, ON MAE 310.332 W, AP 0.742, F1 0.697. Per-appliance test CSVs and waveforms remain under the same run directory. These numbers are report-only and were not used to choose the champion.

### Superseded E04, E05 and E06 test evaluation (2026-12-17)

**Invalid comparison. Use the corrected results below.**

The user explicitly requested a complete test comparison. The validation-selected checkpoint for each experiment was evaluated once on UK-DALE House 2 and REFIT House 20. Test results were not used to tune, select, or modify any model.

| Dataset | Model | MAE (W) | SAE (W) | ON MAE (W) | AP | F1 |
|---|---|---:|---:|---:|---:|---:|
| UK-DALE House 2 | MART-NILM baseline | 7.407 | 5.286 | 170.049 | 0.935 | 0.879 |
| UK-DALE House 2 | E04 fixed reference | 7.848 | 5.703 | 161.833 | 0.930 | 0.805 |
| UK-DALE House 2 | E05 shared reference decoder | 7.940 | 5.529 | 159.958 | 0.930 | 0.784 |
| UK-DALE House 2 | E06 temporal refinement | 8.441 | 6.679 | 160.000 | 0.934 | 0.803 |
| REFIT House 20 | MART-NILM baseline | 11.133 | 6.245 | 310.332 | 0.742 | 0.697 |
| REFIT House 20 | E04 fixed reference | 12.256 | 7.561 | 279.182 | 0.732 | 0.631 |
| REFIT House 20 | E05 shared reference decoder | 12.670 | 7.825 | 273.073 | 0.727 | 0.611 |
| REFIT House 20 | E06 temporal refinement | 12.524 | 7.893 | 274.995 | 0.752 | 0.621 |

All three candidates have higher overall MAE and lower F1 than the baseline on both held-out houses. They reduce ON MAE, but that reduction does not compensate for the losses in overall reconstruction and state detection. The complete paper-style comparison is saved in `results/E04_E05_E06_test_comparison_20261217/full_test_comparison.png`; the machine-readable values are in `full_test_comparison.csv`. Per-experiment raw metrics and waveform figures are in the same result folder.

### Corrected held-out evaluation (2026-12-17)

The earlier test directories lacked state_calibration.json. They used 0.5 and missed validation postprocessing, affecting both states and gated power. E04 also used an interrupted run. The previous conclusion is withdrawn.

Reused the saved MART-NILM baseline. Evaluated protocol_20261215_{E04c_fixed_rerun,E05_reference,E06c}/stage2/best.pt (epochs 30, 142, 62 respectively) with each corresponding validation state_calibration.json. Both houses confirmed calibration for each model. All jobs exited 0. No retraining or test threshold fitting. These are repeated test measurements for reporting only. E04 and E05 omitted the training-only physical loss head at evaluation. Its output does not enter prediction. E06c uses temporal refinement without reference attention.

| House | Method | MAE W | SAE W | ON MAE W | AP | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| UK-DALE | MART-NILM | 7.407 | 5.286 | 170.049 | 0.935 | 0.819 | 0.961 | 0.879 |
| REFIT | MART-NILM | 11.133 | 6.245 | 310.332 | 0.742 | 0.656 | 0.764 | 0.697 |
| REFIT | E04 | 10.433 | 5.652 | 340.006 | 0.732 | 0.704 | 0.731 | 0.714 |
| UK-DALE | E04 | 7.160 | 4.809 | 204.915 | 0.930 | 0.819 | 0.927 | 0.865 |
| REFIT | E05 | 10.841 | 6.051 | 290.513 | 0.727 | 0.686 | 0.755 | 0.705 |
| UK-DALE | E05 | 7.058 | 4.759 | 179.252 | 0.930 | 0.807 | 0.944 | 0.864 |
| REFIT | E06 | 10.469 | 5.654 | 341.037 | 0.752 | 0.719 | 0.737 | 0.726 |
| UK-DALE | E06 | 7.519 | 5.557 | 197.380 | 0.934 | 0.825 | 0.938 | 0.873 |

E04 and E05 improve MAE in both houses. All candidates lose UK-DALE F1 and improve REFIT F1. Only E05 improves REFIT ON MAE. The first plotted REFIT microwave activation shows later detection in E04 and E06 than E05. No model selection from test.

Local table and raw CSVs in results/corrected_test_20261217/. Remote logs and waveforms under the same relative directory in each model folder.
