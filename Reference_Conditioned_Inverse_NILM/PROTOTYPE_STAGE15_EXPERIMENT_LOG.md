# Stage 1.5 multi-prototype experiment

## Design

- Stage 1 parent is the original reference encoder checkpoint from `pipeline_20261214_223949_reference/stage1/best.pt`.
- Select at most 2,000 training-house ON events per appliance, balancing houses with seed 2026.
- Normalize each 128-dimensional embedding and fit four K-means clusters independently per appliance. Normalize each cluster mean. Save centers, event IDs, source houses, and cluster sizes.
- Stage 2 reads the fixed bank `[5,4,128]`. Each appliance branch uses its own four centers. A pooled aggregate feature gives four similarity weights per window. Their weighted embedding produces FiLM scale and shift at the same point as D01, after each local decoder and before cross-appliance relation attention.
- Candidate checkpoint selection uses validation only. The existing seed-2026 MART-NILM results provide the comparison. The user explicitly requested test results, so the fixed checkpoint was evaluated once on held-out test even though the candidate failed the validation ON MAE promotion check. No test-driven tuning followed.

## Status

Completed on the NVIDIA RTX 4090 training machine, 2026-12-17. The training job exited successfully. Stage 2 used seed 2026, up to 150 epochs, early stopping, and selected epoch 91 from validation. Training took 10 minutes 1 second. The Stage 2 model has 1,422,362 trainable parameters. The prototype bank has shape `[5, 4, 128]` and was built only from training-house activations. Actual bank event counts were kettle 2,000, fridge 2,000, dishwasher 527, washing machine 1,323, and microwave 2,000. Some clusters are very small, including 4 kettle and 6 fridge events.

## Validation comparison

All values below are the evaluator's overall scores for each held-out validation house. MAE, SAE, and ON MAE are in watts. The comparison uses the same seed-2026 MART-NILM baseline checkpoint; baseline validation was reevaluated, not retrained.

| Validation house | Model | MAE | SAE | ON MAE | AP | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UK-DALE House 5 | MART-NILM | 23.796 | 17.143 | 371.679 | 0.733 | 0.571 | 0.751 | 0.623 |
| UK-DALE House 5 | Four prototypes | 23.233 | 17.389 | 413.722 | 0.757 | 0.563 | 0.766 | 0.626 |
| REFIT House 2 | MART-NILM | 17.698 | 12.457 | 281.971 | 0.786 | 0.723 | 0.792 | 0.750 |
| REFIT House 2 | Four prototypes | 15.957 | 10.478 | 297.755 | 0.809 | 0.735 | 0.798 | 0.762 |

The candidate improves validation MAE and F1, but ON MAE worsens in both houses and UK-DALE SAE worsens. Thus it does not meet the full promotion guardrail. The mixed validation result was MAE 16.619 W, SAE 11.458 W, ON MAE 302.767 W, AP 0.801, F1 0.755.

## Held-out test, one evaluation after checkpoint selection

The user requested test results. The fixed epoch-91 checkpoint was evaluated once on UK-DALE House 2 and REFIT House 20. The historical seed-2026 MART-NILM test scores came from the cached baseline run. No architecture, weight, or threshold was changed after seeing test results.

| Test house | Model | MAE | SAE | ON MAE | AP | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UK-DALE House 2 | MART-NILM | 7.407 | 5.286 | 170.049 | 0.935 | 0.819 | 0.961 | 0.879 |
| UK-DALE House 2 | Four prototypes | 7.530 | 5.166 | 202.025 | 0.937 | 0.822 | 0.962 | 0.883 |
| REFIT House 20 | MART-NILM | 11.133 | 6.245 | 310.332 | 0.742 | 0.656 | 0.764 | 0.697 |
| REFIT House 20 | Four prototypes | 10.626 | 5.769 | 329.159 | 0.748 | 0.660 | 0.784 | 0.710 |

The test improves REFIT MAE/SAE/F1 and UK-DALE SAE/F1, but UK-DALE MAE and both ON MAE scores worsen. This is a mixed result, not a clear overall improvement. The Stage 2 architecture remains a direct aggregate-to-appliance predictor with prototype conditioning; this experiment does not demonstrate inverse optimization.

## Artifacts

- Remote fixed bank: `results/prototype_stage15_20261217/prototype_bank.pt`
- Remote best checkpoint: `results/prototype_stage15_20261217/stage2/best.pt`
- Remote loss curve: `results/prototype_stage15_20261217/stage2/training_loss.png`
- Remote test table: `results/prototype_stage15_20261217/stage2/paper_baseline_comparison.png` (also PDF and SVG)
- Remote validation table: `results/prototype_stage15_20261217/validation_paper_table.png`
- Remote per-house test metrics and waveforms: `results/prototype_stage15_20261217/stage2/test/` and `stage2/waveforms/test/`
- Copies of the paper table, validation table, score CSVs, loss curve, and four representative test waveforms are in local `results/prototype_stage15_20261217/`.
