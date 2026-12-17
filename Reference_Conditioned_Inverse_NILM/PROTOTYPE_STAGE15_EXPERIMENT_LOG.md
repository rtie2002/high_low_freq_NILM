# Stage 1.5 multi-prototype experiment

## Design

- Stage 1 parent is the original reference encoder checkpoint from `pipeline_20261214_223949_reference/stage1/best.pt`.
- Select at most 2,000 training-house ON events per appliance, balancing houses with seed 2026.
- Normalize each 128-dimensional embedding and fit four K-means clusters independently per appliance. Normalize each cluster mean. Save centers, event IDs, source houses, and cluster sizes.
- Stage 2 reads the fixed bank `[5,4,128]`. Each appliance branch uses its own four centers. A pooled aggregate feature gives four similarity weights per window. Their weighted embedding produces FiLM scale and shift at the same point as D01, after each local decoder and before cross-appliance relation attention.
- Candidate checkpoint selection uses validation only. The existing seed-2026 MART-NILM results provide the comparison. Held-out test is evaluated only if the candidate passes validation promotion checks.

## Status

Code added locally. Training-machine checks and numerical results pending.
