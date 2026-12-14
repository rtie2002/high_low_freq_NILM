# Stage 2 MART-NILM baseline

This folder contains a standalone copy of the original MART-NILM data loader,
training loop, evaluation metrics, waveform plots, model, loss, and selected
configuration. The 14 copied Python and YAML files are byte-for-byte identical
to the source in `martnilm`. Only `main.py` and
`config/experiment.yaml` set paths for this project.

The CSV data and normalization statistics are read from the original prepared
five-week UK-DALE/REFIT dataset. The split and appliance order are unchanged.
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

The original runner selects the best checkpoint from validation, then saves
per-appliance metrics, calibrated state results, and appliance ON-period and
background-range waveforms. Its default evaluation also covers the two held-out
house scenarios. Runs are stored under `stage2/runs/`.

`mart_architecture.png` and `mart_architecture.svg` show the implemented
baseline. `proposed_embedding_architecture.png` and
`proposed_embedding_architecture.svg` show where the existing Stage 1
encoder could feed a reference-conditioned extension. That extension has
not been added to the Stage 2 model.
