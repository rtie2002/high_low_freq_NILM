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
