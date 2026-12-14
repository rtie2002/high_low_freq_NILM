# Controlled Stage-2 results — seed 2026

This folder follows the original MART-NILM run layout at the experiment level:
each model has its own metrics, test-house outputs, and waveform outputs.

```text
controlled_20261214/
├── baseline/
│   ├── metrics/validation_metrics.csv
│   ├── test/refit_house20/metrics.csv
│   ├── test/ukdale_house2/metrics.csv
│   └── waveforms/<house>/...
├── reference/
│   ├── reference_bank.pt
│   ├── metrics/validation_metrics.csv
│   ├── test/<house>/metrics.csv
│   └── waveforms/<house>/...
├── id/
│   ├── metrics/validation_metrics.csv
│   ├── test/<house>/metrics.csv
│   └── waveforms/<house>/...
└── summary/comparison.csv
```

The CSV files contain the complete per-appliance metric rows produced by the
shared MART-NILM evaluator. `summary/comparison.csv` contains the compact
overall comparison used in the report. The PNG files are representative
waveforms: microwave ON periods, fridge context, and the long REFIT 20 fridge
background-range diagnostic. The full waveform collections and checkpoints
remain on the training machine under
`D:\Raymond\high_low_freq_NILM_reference_experiment\Reference_Conditioned_Inverse_NILM\stage2\runs\`.

## Reading the results

The baseline is the existing MART-NILM checkpoint. `reference` uses the frozen
five-class Stage-1 reference bank. `id` uses fixed appliance identity vectors
through the same affine conditioning layer and is the control for identity
information alone.

| Split | Baseline MAE / F1 | Reference MAE / F1 | ID MAE / F1 |
| --- | ---: | ---: | ---: |
| Validation | 18.253 / 0.743 | **17.163 / 0.742** | 18.266 / **0.746** |
| REFIT 20 | 11.133 / 0.697 | **10.664 / 0.710** | 11.104 / 0.709 |
| UK-DALE 2 | **7.407 / 0.879** | 7.425 / 0.847 | 7.473 / 0.877 |

Reference conditioning therefore improves power MAE on validation and REFIT 20,
but does not produce a stable ON/OFF improvement across houses. The detailed
interpretation is in the parent [experiment log](../../EXPERIMENT_LOG.md).
