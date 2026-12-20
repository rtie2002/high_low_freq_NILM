# Historical reference bank and background sampling audit

2026-12-17 · 只读检查。统计对象为训练机已保存的 reference bank、运行配置和五周训练 CSV。这里的固定库指 E02–E05 主参考分支，不包括随机 memory、one-hot、动态重采样批次或另做的 K-means prototype 实验。

## 训练已覆盖哪些背景

核对 seed 2026 原 baseline、E02、E03a/b/c、E04c fixed rerun、E05 reference、E06c 的 config_merged.yaml。均启用 full random mix，概率 0.5。合成窗口均启用 focal_event_sampling，概率 1.0。均未配置 background_consistency，默认关闭。E06c 也使用相同混合规则，但没有参考库。

每个合成窗口均匀选一类电器，抽取至少有一个 ON 点的窗口，其余四路独立抽取。冰箱被指定为焦点的期望比例为全部窗口的 0.5 × 0.2 = 10%，实际出现比例还包括真实窗口和其他随机通道。这里没有使用 focal loss。

背景为逐点 max(0, aggregate − 五路分表和)，按整窗中位数落入非空区间，再等概率抽区间和区间内窗口。按训练 CSV 的 dataset、house、sequence_id 分组，以 1024 点和 512 步长独立复算完整窗口。下表是源窗口分布，实际各 epoch 抽中次数未记录。

| Median background (W) | Windows | Expected share of synthetic draws |
|---|---:|---:|
| [0,100) | 360 | 20% |
| [100,200) | 968 | 20% |
| [200,400) | 627 | 20% |
| [400,800) | 596 | 20% |
| [800,∞) | 382 | 20% |

共 2,933 个完整窗口。窗口约 136.5 分钟。中位数不能反映短时高功率干扰，也不保证干扰与冰箱 ON 重叠。水壶属于目标通道，已从这里的背景中扣除。之前的 500 W 分组用的是逐点总表，两者不能直接比较。

## 参考库实测

读取 results/protocol_20261215_E04/e03a_resample_bank.pt 的 pool_houses、pool_power_watts、event_houses、event_ids 和 tokens。与 E02 和 E03a/b/c 的 token_bank.pt、E04 的 e03a_online_bank.pt 和 e03a_online_bank_v2.pt 比较，固定事件 ID 完全相同。不同编码器或微调产生的向量仍可不同。每类固定事件 ID 均有 4 个不同值。R 表示 REFIT，U 表示 UK-DALE。

| Appliance | Pool events | Source houses | Fixed houses in order | Tokens | Fixed duration (s) | Mean power (W) | Peak power (W) |
|---|---:|---:|---|---:|---|---|---|
| Kettle | 5,668 | 3 | U3, R19, R8, U3 | 58 | 168,128,160,80 | 2069,1491,1632,446 | 3016,3026,2758,2954 |
| Fridge | 53,011 | 6 | R21, R12, R1, R8 | 64 | 3640,2704,1968,656 | 89,96,71,49 | 111,120,89,56 |
| Dishwasher | 527 | 3 | R1, R18, R21, R1 | 64 | 1328,5752,5056,2296 | 53,1029,855,1391 | 85,2919,2181,2181 |
| Washer | 1,323 | 6 | R1, R8, R17, R21 | 64 | 5312,4136,2168,5424 | 362,818,64,299 | 2248,2422,257,2181 |
| Microwave | 4,655 | 4 | R8, R17, R18, R19 | 57 | 184,176,72,152 | 1040,898,102,673 | 1687,1423,767,1325 |

原始池 65,184 个事件，仅 49 个来自 UK-DALE，且全部是 U3 水壶。冰箱占 81.3%，其中 R18 提供 29,145 个。Stage 1 的 training.py 按类别、户、事件分配采样权重，能缓解抽样频率偏差。固定库先覆盖不同住户再复用，每类数量均衡，18/20 来自 REFIT。每个事件最多 16 个局部 token，每个含 64 个学习特征与 4 个物理描述量。不应把 token 数量当成独立事件数。洗碗机 85 W 和洗衣机 257 W 的低峰值事件应核查完整周期和标签，不能仅凭峰值删除。

## 冰箱案例与下一步

REFIT 验证户 2 的 CSV 654078–654522 共 445 点，444 点实测。事件均值 87.36 W、峰值 109 W、持续 3,560 秒；R21 参考约 89 W、111 W、3,640 秒。三个统计量接近仍不能确保局部形状一致。固定库的 4 段中有 2 段超过原池时长第 90 百分位 2,464 秒。先测参考干预敏感性，切勿按该验证事件挑选新参考。

REFIT 2 验证集中，冰箱与总表都实际观测且冰箱 ON 的低、高总表组各有 87,912 和 12,861 点。按 <500 W 和 ≥500 W 分组的漏判率分别为 baseline 6.8% / 29.0%，E02 5.0% / 38.2%，E04 5.4% / 28.1%，E05 6.4% / 31.3%，E06 5.9% / 36.4%。这些是相关性，不能单独证明背景或参考分布导致退化。

代码依据见 [采样](../../stage2/data/dataloader.py)、[背景一致性](../../stage2/model/MARTNILM.py)、[训练采样器](../../stage1/training.py)、[事件选择](../../stage1/evaluate_embeddings.py) 和 [构库](../../stage2/diagnostics/build_e02_token_bank.py)。
