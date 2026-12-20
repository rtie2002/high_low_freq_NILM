"""Beginner path: read MARTNILM.forward, then MARTNILMBackbone.forward.

Every Conv1d tensor is (B, C, T) = batch, channels, time.
Relational multi-appliance example: B=64, C_in=13, C=128, T=1024,
A=5 appliances.

  mains (B, T)
    -> FrontEnd          (B, C_in, T)
    -> stem + TCN        (B, 128, T)
    -> 5 heads           5 x (B, 128, T)
    -> relation mix      5 x (B, 128, T)
    -> power, state      (B, T, 5)

Stop at "YAML / training" unless you are changing configs.
Checkpoint names stay frontend.* / backbone.*. Loss is MARTNILM_loss.py.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from config import appliance_off_norm_normalized
from data.common import BaseNILMAdapter, StepOutput


# ---------------------------------------------------------------------------
# Shared pieces used by the layers below.
# ---------------------------------------------------------------------------

def make_norm_1d(channels, norm_type="batch"):
    kind = str(norm_type or "batch").lower()
    n = int(channels)
    if kind in {"batch", "batchnorm", "bn"}:
        return nn.BatchNorm1d(n)
    if kind in {"instance", "instancenorm", "in"}:
        return nn.InstanceNorm1d(n, affine=True)
    if kind in {"ibn", "ibn1d"}:
        return nn.BatchNorm1d(n) if n < 2 else IBN1d(n)
    if kind in {"group", "groupnorm", "gn"}:
        groups = min(8, n)
        while groups > 1 and n % groups != 0:
            groups -= 1
        return nn.GroupNorm(groups, n)
    raise ValueError(f"norm_type must be batch|instance|ibn|group, got {norm_type!r}")


class IBN1d(nn.Module):
    """IN on first half of C, BN on second half. Shape stays (B, C, T)."""

    def __init__(self, channels):
        super().__init__()
        self.instance_channels = int(channels) // 2
        self.batch_channels = int(channels) - self.instance_channels
        self.instance_norm = nn.InstanceNorm1d(self.instance_channels, affine=True)
        self.batch_norm = nn.BatchNorm1d(self.batch_channels)

    def forward(self, x):
        x_in, x_bn = torch.split(x, [self.instance_channels, self.batch_channels], dim=1)
        return torch.cat([self.instance_norm(x_in), self.batch_norm(x_bn)], dim=1)


def state_gate(state_prob, *, mode="soft", threshold=0.5, training=False):
    """ON probability -> gate in [0, 1]. yaml gate_mode=soft uses the sigmoid itself."""
    gate_mode = str(mode or "soft").lower()
    hard = (state_prob >= float(threshold)).to(dtype=state_prob.dtype)
    if gate_mode in {"none", "ungated"}:
        return torch.ones_like(state_prob)
    if gate_mode in {"soft", "sigmoid", "prob", "probability"}:
        return state_prob
    if gate_mode in {"soft_train_hard_eval", "train_soft_eval_hard", "soft_hard"}:
        return state_prob if training else hard
    if gate_mode in {"hard", "binary", "threshold"}:
        if training and state_prob.requires_grad:
            return hard - state_prob.detach() + state_prob
        return hard
    raise ValueError(
        "gate_mode must be none|soft|hard|soft_train_hard_eval, "
        f"got {mode!r}"
    )


# ===========================================================================
# Network layers. Each class is one box on the diagram.
# ===========================================================================

class FractionalFrontEnd(nn.Module):
    """One mains channel -> several derived channels, same T.

    Concat order:
      raw, optional signed delta, |delta|, optional local contrast,
      rolling mean, rolling std, GL fractional channels.
    """

    def __init__(self, alphas=None, *, include_raw=True, memory=None, h=1.0, max_memory=256,
                 channel_normalize="mean_std", channel_norm_eps=1e-5,
                 include_delta=False, include_abs_delta=False,
                 rolling_windows=None, include_rolling_mean=False,
                 include_rolling_std=False, include_local_contrast=False,
                 local_contrast_span=45, local_contrast_alpha=1.0,
                 local_contrast_eps=0.05, local_contrast_clip=5.0):
        super().__init__()
        if alphas is None:
            alphas = [round((i + 1) / 8, 6) for i in range(8)]
        self.alphas = [float(a) for a in alphas]
        if not self.alphas and not include_raw:
            raise ValueError("need at least one alpha or include_raw=True")
        self.include_raw = bool(include_raw)
        self.h = float(h)
        self.memory = int(memory) if memory is not None else int(max_memory)
        if self.memory < 1:
            raise ValueError(f"memory must be >= 1, got {self.memory}")
        self.channel_normalize = str(channel_normalize)
        if self.channel_normalize not in {"mean_std", "none"}:
            raise ValueError(f"channel_normalize must be mean_std|none, got {self.channel_normalize!r}")
        self.channel_norm_eps = float(channel_norm_eps)
        self.include_delta = bool(include_delta)
        self.include_abs_delta = bool(include_abs_delta)
        self.include_local_contrast = bool(include_local_contrast)
        self.local_contrast_span = int(local_contrast_span)
        self.local_contrast_alpha = float(local_contrast_alpha)
        self.local_contrast_eps = float(local_contrast_eps)
        self.local_contrast_clip = float(local_contrast_clip)
        if self.include_local_contrast:
            if self.local_contrast_span < 2:
                raise ValueError("local_contrast_span must be >= 2")
            if self.local_contrast_alpha <= 0:
                raise ValueError("local_contrast_alpha must be > 0")
            if self.local_contrast_eps <= 0:
                raise ValueError("local_contrast_eps must be > 0")
            if self.local_contrast_clip <= 0:
                raise ValueError("local_contrast_clip must be > 0")

            smoothing = 2.0 / (self.local_contrast_span + 1.0)
            lags = torch.arange(
                self.local_contrast_span - 1, -1, -1, dtype=torch.float32
            )
            ema_weight = smoothing * (1.0 - smoothing) ** lags
            ema_weight = (ema_weight / ema_weight.sum()).view(1, 1, -1)
        else:
            ema_weight = torch.zeros(0, dtype=torch.float32)
        # Fixed feature derived from config; it has no trainable parameters.
        self.register_buffer("local_contrast_ema_weight", ema_weight, persistent=False)

        self.rolling_windows = [int(w) for w in (rolling_windows or [])]
        if any(w < 1 for w in self.rolling_windows):
            raise ValueError(f"rolling_windows must be positive, got {self.rolling_windows}")
        self.include_rolling_mean = bool(include_rolling_mean)
        self.include_rolling_std = bool(include_rolling_std)
        extra = (
            int(self.include_delta)
            + int(self.include_abs_delta)
            + int(self.include_local_contrast)
        )
        if self.include_rolling_mean:
            extra += len(self.rolling_windows)
        if self.include_rolling_std:
            extra += len(self.rolling_windows)
        self.out_channels = (1 if self.include_raw else 0) + len(self.alphas) + extra
        prefix_channels = self.out_channels - len(self.alphas)
        alpha_one_offset = next(
            (i for i, alpha in enumerate(self.alphas) if abs(alpha - 1.0) < 1e-8),
            None,
        )
        self.alpha_one_index = (
            None if alpha_one_offset is None else prefix_channels + alpha_one_offset
        )

        if not self.alphas:
            self.gl_conv = None
            self.register_buffer("gl_weight", torch.zeros(0), persistent=True)
            return
        # Grunwald–Letnikov: w[0]=1, w[j]=w[j-1]*(j-1-α)/j, then reverse for conv.
        kernels = []
        for alpha in self.alphas:
            w = np.empty(self.memory + 1, dtype=np.float64)
            w[0] = 1.0
            for j in range(1, self.memory + 1):
                w[j] = w[j - 1] * (j - 1 - float(alpha)) / j
            w = w / (self.h ** alpha)
            kernels.append(torch.tensor(w[::-1].copy(), dtype=torch.float32))
        weight = torch.stack(kernels, dim=0).unsqueeze(1)
        self.gl_conv = nn.Conv1d(len(self.alphas), len(self.alphas), int(weight.shape[-1]),
                                 groups=len(self.alphas), bias=False, padding=0)
        with torch.no_grad():
            self.gl_conv.weight.copy_(weight)
        self.gl_conv.weight.requires_grad_(False)
        self.register_buffer("gl_weight", self.gl_conv.weight, persistent=False)

    def forward(self, x, *, return_alpha_one=False):
        # x: (B, 1, T) -> (B, C_in, T)
        if x.dim() != 3:
            raise ValueError(f"FractionalFrontEnd expected (B,C,T), got {tuple(x.shape)}")
        if x.shape[1] != 1:
            x = x[:, :1, :]

        parts = []
        if self.include_raw:
            parts.append(x)

        if self.include_delta or self.include_abs_delta:
            delta = torch.cat([torch.zeros_like(x[..., :1]), x[..., 1:] - x[..., :-1]], dim=-1)
            if self.include_delta:
                parts.append(delta)
            if self.include_abs_delta:
                parts.append(delta.abs())

        if self.include_local_contrast:
            weight = self.local_contrast_ema_weight.to(dtype=x.dtype)
            pad = self.local_contrast_span - 1
            local_mean = F.conv1d(F.pad(x, (pad, 0), mode="replicate"), weight)
            residual = x - local_mean
            local_scale = F.conv1d(
                F.pad(residual.abs(), (pad, 0), mode="replicate"), weight
            )
            contrast = residual / (
                local_scale + self.local_contrast_eps
            ).pow(self.local_contrast_alpha)
            parts.append(contrast.clamp(-self.local_contrast_clip, self.local_contrast_clip))

        for window in self.rolling_windows:
            if window <= 1:
                mean, std = x, torch.zeros_like(x)
            else:
                x_pad = F.pad(x, (window - 1, 0), mode="replicate")
                mean = F.avg_pool1d(x_pad, window, stride=1)
                var = (F.avg_pool1d(F.pad(x * x, (window - 1, 0), mode="replicate"), window, stride=1) - mean * mean)
                std = torch.sqrt(var.clamp_min(0.0) + self.channel_norm_eps)
            if self.include_rolling_mean:
                parts.append(mean)
            if self.include_rolling_std:
                parts.append(std)

        alpha_one = None
        if self.alphas:
            pad = int(self.gl_conv.weight.shape[-1]) - 1
            fractional = self.gl_conv(F.pad(x, (pad, 0)).expand(-1, len(self.alphas), -1))
            parts.append(fractional)
            if self.alpha_one_index is not None:
                alpha_offset = self.alpha_one_index - (self.out_channels - len(self.alphas))
                alpha_one = fractional[:, alpha_offset:alpha_offset + 1]

        out = torch.cat(parts, dim=1)
        if self.channel_normalize == "mean_std":
            mu = out.mean(dim=-1, keepdim=True)
            sigma = out.std(dim=-1, keepdim=True).clamp_min(self.channel_norm_eps)
            out = (out - mu) / sigma
        if return_alpha_one:
            if alpha_one is None:
                raise ValueError("dual expert requires an alpha=1 GL channel")
            return out, alpha_one
        return out


class ResidualTemporalBlock(nn.Module):
    """Dilated conv + residual. (B, C, T) -> (B, C, T). Kernel must be odd."""

    def __init__(self, channels, kernel_size, dilation, dropout, norm_type="batch"):
        super().__init__()
        k = int(kernel_size)
        if k < 1 or k % 2 == 0:
            raise ValueError(f"kernel_size must be odd positive, got {k}")
        self.conv = nn.Conv1d(channels, channels, k, padding=((k - 1) * dilation) // 2, dilation=dilation)
        self.norm = make_norm_1d(channels, norm_type)
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(self.activation(self.norm(self.conv(x))))


class LocalTransientExpert(nn.Module):
    """Short-range expert over raw aggregate and the alpha=1 GL channel.

    The configured 5-tap input convolution followed by residual dilations
    1, 2 and 4 has a 33-sample receptive field (about 4.4 minutes at 8 s).
    It is deliberately small: the existing stem + TCN remains the main context
    expert and this branch only preserves appliance edges and short plateaus.
    """

    def __init__(
        self,
        local_channels,
        output_channels,
        *,
        kernel_size=5,
        dilations=(1, 2, 4),
        dropout=0.0,
        norm_type="group",
    ):
        super().__init__()
        k = int(kernel_size)
        if k < 1 or k % 2 == 0:
            raise ValueError(f"dual_expert.local_kernel_size must be odd positive, got {k}")
        dilation_values = [int(d) for d in dilations]
        if not dilation_values or any(d < 1 for d in dilation_values):
            raise ValueError("dual_expert.local_dilations must contain positive integers")

        local_channels = int(local_channels)
        output_channels = int(output_channels)
        self.input_projection = nn.Sequential(
            nn.Conv1d(3, local_channels, k, padding=k // 2),
            make_norm_1d(local_channels, norm_type),
            nn.ReLU(inplace=True),
        )
        self.temporal_blocks = nn.Sequential(*[
            ResidualTemporalBlock(
                local_channels,
                k,
                dilation,
                float(dropout),
                norm_type,
            )
            for dilation in dilation_values
        ])
        self.output_projection = nn.Sequential(
            nn.Conv1d(local_channels, output_channels, 1),
            make_norm_1d(output_channels, norm_type),
            nn.ReLU(inplace=True),
        )

    def forward(self, raw_aggregate, alpha_one):
        # Both inputs have shape (B, 1, T). Reuse the fixed alpha=1 GL feature
        # instead of creating a duplicate signed-delta channel in this branch.
        local_input = torch.cat([raw_aggregate, alpha_one, alpha_one.abs()], dim=1)
        h = self.input_projection(local_input)
        return self.output_projection(self.temporal_blocks(h))


class ApplianceExpertGate(nn.Module):
    """Per-appliance, per-timestep soft routing between local and context experts."""

    def __init__(self, channels, hidden_channels, *, initial_local_weight=0.1):
        super().__init__()
        initial_local_weight = float(initial_local_weight)
        if not 0.0 < initial_local_weight < 1.0:
            raise ValueError("dual_expert.gate_initial_local_weight must be between 0 and 1")
        self.network = nn.Sequential(
            nn.Conv1d(2 * int(channels), int(hidden_channels), 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(int(hidden_channels), 2, 1),
        )
        # Start close to the proven context baseline instead of abruptly mixing
        # two randomly initialized experts 50:50.
        with torch.no_grad():
            nn.init.normal_(self.network[2].weight, mean=0.0, std=1e-3)
            self.network[2].bias.copy_(torch.log(torch.tensor([
                initial_local_weight,
                1.0 - initial_local_weight,
            ])))

    def forward(self, local_features, context_features):
        weights = torch.softmax(
            self.network(torch.cat([local_features, context_features], dim=1)),
            dim=1,
        )
        fused = (
            weights[:, 0:1] * local_features
            + weights[:, 1:2] * context_features
        )
        return fused, weights


def _match_time_length(features, output_length):
    """Center crop or pad a (B, C, T) feature sequence to ``output_length``."""
    time_len = features.shape[-1]
    if time_len == output_length:
        return features
    if time_len > output_length:
        offset = (time_len - output_length) // 2
        return features[:, :, offset:offset + output_length]
    pad = output_length - time_len
    left = pad // 2
    return F.pad(features, (left, pad - left))


class MultiScaleWaveformStem(nn.Module):
    """Parallel odd kernels, concat on C, 1x1 fuse + skip. (B, C_in, T) -> (B, C_out, T)."""

    def __init__(self, input_channels, out_channels, kernels=(3, 5, 9), branch_channels=12, norm_type="batch"):
        super().__init__()
        if not kernels:
            raise ValueError("detail_kernels must be non-empty")
        in_ch, out_ch, branch_ch = int(input_channels), int(out_channels), int(branch_channels)
        branches = []
        for kernel_size in kernels:
            k = int(kernel_size)
            if k < 1 or k % 2 == 0:
                raise ValueError(f"detail kernels must be odd positive ints, got {k}")
            branches.append(nn.Sequential(
                nn.Conv1d(in_ch, branch_ch, k, padding=k // 2),
                make_norm_1d(branch_ch, norm_type),
                nn.ReLU(inplace=True),
            ))
        self.branches = nn.ModuleList(branches)
        self.fuse = nn.Sequential(
            nn.Conv1d(branch_ch * len(branches), out_ch, 1),
            make_norm_1d(out_ch, norm_type),
            nn.ReLU(inplace=True),
        )
        if in_ch == out_ch:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1), make_norm_1d(out_ch, norm_type))

    def forward(self, x):
        y = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.fuse(y) + self.skip(x)


class StagedFeatureExtractor(nn.Module):
    """Widen channels, e.g. 16 -> 32 -> 64. T stays the same."""

    def __init__(self, input_channels, channel_schedule, stem_kernel_size=7, stage_kernel_size=5, norm_type="batch"):
        super().__init__()
        if not channel_schedule:
            raise ValueError("channel_schedule must contain at least one width.")
        layers, in_ch = [], int(input_channels)
        for i, out_ch in enumerate(channel_schedule):
            k = int(stem_kernel_size if i == 0 else stage_kernel_size)
            layers += [
                nn.Conv1d(in_ch, int(out_ch), k, padding=k // 2),
                make_norm_1d(int(out_ch), norm_type),
                nn.ReLU(inplace=True),
            ]
            in_ch = int(out_ch)
        self.stages = nn.Sequential(*layers)

    def forward(self, x):
        return self.stages(x)


class ApplianceHead(nn.Module):
    """One appliance: shared z -> local features -> gated power + state logit."""

    def __init__(self, hidden_channels, dropout, *, gate_mode="soft_train_hard_eval", gate_threshold=0.5,
                 off_norm=0.0, head_local_layers=2, head_kernel_size=3, head_use_residual=True,
                 norm_type="batch", use_task_attention=False, task_attention_reduction=4,
                 decoder_enabled=True):
        super().__init__()
        self.decoder_enabled = bool(decoder_enabled)
        self.gate_mode = str(gate_mode or "soft").lower()
        self.gate_threshold = float(gate_threshold)
        self.register_buffer("off_norm", torch.tensor(float(off_norm), dtype=torch.float32))
        if self.decoder_enabled and use_task_attention:
            att_ch = max(4, int(hidden_channels) // max(int(task_attention_reduction), 1))
            self.task_attention = nn.Sequential(
                nn.Conv1d(hidden_channels, att_ch, 1), nn.ReLU(inplace=True),
                nn.Conv1d(att_ch, hidden_channels, 1), nn.Sigmoid(),
            )
            nn.init.zeros_(self.task_attention[2].weight)
            nn.init.constant_(self.task_attention[2].bias, 2.0)
        else:
            self.task_attention = None
        n_local = int(head_local_layers)
        self.head_use_residual = bool(head_use_residual) and n_local > 0
        if not self.decoder_enabled:
            self.local_decoder = nn.Identity()
            self.head_use_residual = False
        elif n_local <= 0:
            k, n_local = 1, 1
        else:
            k = int(head_kernel_size)
            if k < 1 or k % 2 == 0:
                raise ValueError(f"head_kernel_size must be odd positive, got {k}")
        if self.decoder_enabled:
            blocks = []
            for _ in range(n_local):
                blocks += [
                    nn.Conv1d(hidden_channels, hidden_channels, k, padding=k // 2),
                    make_norm_1d(hidden_channels, norm_type),
                    nn.ReLU(inplace=True),
                ]
            self.local_decoder = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        self.power_head = nn.Conv1d(hidden_channels, 1, 1)
        self.state_head = nn.Conv1d(hidden_channels, 1, 1)
        self.feature_refine = self.local_decoder  # old checkpoint alias

    def encode_features(self, z):
        # z, f: (B, C, T)
        if not self.decoder_enabled:
            return z
        if self.task_attention is not None:
            z = z * self.task_attention(z)
        f = self.local_decoder(z)
        if self.head_use_residual:
            f = f + z
        return self.dropout(f)

    def decode_from_features(self, features, off_norm=None):
        power = self.power_head(features)                      # (B, 1, T)
        logit = self.state_head(features)                      # (B, 1, T)
        gate = state_gate(torch.sigmoid(logit), mode=self.gate_mode,
                          threshold=self.gate_threshold, training=self.training)
        # off_norm is 0 W after z-score, not the number 0.
        return gate * power + (1.0 - gate) * (self.off_norm if off_norm is None else off_norm), logit

    def forward(self, shared_features):
        return self.decode_from_features(self.encode_features(shared_features))


class CrossApplianceDistill(nn.Module):
    """yaml mode=bottleneck: mix all appliances with 1x1 convs, then residual."""

    def __init__(self, num_appliances, channels, *, residual_scale=0.5, dropout=0.0, mid_channels=None):
        super().__init__()
        self.num_appliances = int(num_appliances)
        self.channels = int(channels)
        self.residual_scale = float(residual_scale)
        stacked = self.num_appliances * self.channels
        mid = int(mid_channels) if mid_channels is not None else max(2 * self.channels, 64)
        mid = max(1, min(mid, stacked))
        self.mix = nn.Sequential(
            nn.Conv1d(stacked, mid, 1), nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)), nn.Conv1d(mid, stacked, 1),
        )

    def forward(self, features):
        stacked = torch.stack(features, dim=1)                 # (B, A, C, T)
        bsz, _, channels, time_len = stacked.shape
        mixed = self.mix(stacked.reshape(bsz, self.num_appliances * channels, time_len))
        mixed = mixed.reshape(bsz, self.num_appliances, channels, time_len)
        return [features[i] + self.residual_scale * mixed[:, i] for i in range(self.num_appliances)]


class CrossApplianceRelationAttention(nn.Module):
    """yaml mode=relation_attention: attention over A appliances at each time (not over T)."""

    def __init__(self, num_appliances, channels, *, residual_scale=0.5, dropout=0.0, attention_channels=16):
        super().__init__()
        self.num_appliances = int(num_appliances)
        self.channels = int(channels)
        self.residual_scale = float(residual_scale)
        d = max(4, min(int(attention_channels), self.channels))
        self.relation_channels = d
        self.query = nn.Conv1d(self.channels, d, 1)
        self.key = nn.Conv1d(self.channels, d, 1)
        self.value = nn.Conv1d(self.channels, d, 1)
        self.out = nn.Conv1d(d, self.channels, 1)
        self.message_gate = nn.Sequential(nn.Conv1d(2 * self.channels, self.channels, 1), nn.Sigmoid())
        self.dropout = nn.Dropout(float(dropout))
        self.scale = math.sqrt(float(d))

    def forward(self, features):
        stacked = torch.stack(features, dim=1)                 # (B, A, C, T)
        batch, n_app, channels, time_len = stacked.shape
        d = self.relation_channels
        flat = stacked.reshape(batch * n_app, channels, time_len)
        # Q,K,V: (B, T, A, D)
        q = self.query(flat).reshape(batch, n_app, d, time_len).permute(0, 3, 1, 2)
        k = self.key(flat).reshape(batch, n_app, d, time_len).permute(0, 3, 1, 2)
        v = self.value(flat).reshape(batch, n_app, d, time_len).permute(0, 3, 1, 2)
        weights = torch.softmax(q @ k.transpose(-1, -2) / self.scale, dim=-1)  # (B, T, A, A)
        ctx = weights @ v                                      # (B, T, A, D)
        message = self.out(ctx.permute(0, 2, 3, 1).reshape(batch * n_app, d, time_len))
        message = message.reshape(batch, n_app, self.channels, time_len)
        out = []
        for i, feat in enumerate(features):
            msg = message[:, i]
            gate = self.message_gate(torch.cat([feat, msg], dim=1))
            out.append(feat + self.residual_scale * gate * self.dropout(msg))
        return out


class ApplianceConditioning(nn.Module):
    """Apply the same learned affine map to five fixed reference or ID vectors.

    Both controls have exactly the same trainable parameters. The reference
    control uses Stage-1 event centroids; the ID control uses orthogonal IDs.
    Zero initialization makes the conditioned model begin as MART-NILM.
    """

    def __init__(self, vectors, channels):
        super().__init__()
        vectors = torch.as_tensor(vectors, dtype=torch.float32)
        if vectors.shape != (5, 128):
            raise ValueError(f"Expected five 128-D condition vectors, got {tuple(vectors.shape)}")
        self.register_buffer("vectors", vectors)
        self.affine = nn.Linear(128, 2 * channels)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, features):
        transformed = self.affine(self.vectors)  # [5, 2C]
        gamma, beta = transformed.chunk(2, dim=1)
        return [
            feature * (1 + gamma[i][None, :, None]) + beta[i][None, :, None]
            for i, feature in enumerate(features)
        ]


class PrototypeConditioning(nn.Module):
    """Four fixed Stage-1 prototypes per appliance, injected at the D01 FiLM site."""

    def __init__(self, prototypes, channels):
        super().__init__()
        bank = torch.as_tensor(prototypes, dtype=torch.float32)
        if bank.shape != (5, 4, 128):
            raise ValueError(f"Expected [5, 4, 128] prototypes, got {tuple(bank.shape)}")
        self.register_buffer("prototypes", bank)
        self.query = nn.Linear(channels, 128)
        self.affine = nn.Linear(128, 2 * channels)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, features):
        conditioned = []
        for index, feature in enumerate(features):
            # One set of four weights per aggregate window and appliance.
            query = torch.nn.functional.normalize(self.query(feature.mean(-1)), dim=-1)
            weights = torch.softmax(query @ self.prototypes[index].T * 8.0, dim=-1)
            embedding = weights @ self.prototypes[index]
            gamma, beta = self.affine(embedding).chunk(2, dim=-1)
            conditioned.append(feature * (1 + gamma[..., None]) + beta[..., None])
        return conditioned


class LocalReferenceAttention(nn.Module):
    """E02: attend from each appliance's temporal features to its own tokens."""

    def __init__(self, token_groups, channels, trainable_tokens=False):
        super().__init__()
        self.query = nn.Linear(channels, 32)
        self.key = nn.Linear(68, 32)
        self.value = nn.Linear(68, 32)
        self.presence = nn.Linear(channels + 32, 1)
        self.output = nn.Linear(32, channels)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.token_names = []
        for index, tokens in enumerate(token_groups):
            name = f"tokens_{index}"
            value = torch.as_tensor(tokens, dtype=torch.float32)
            if trainable_tokens:
                self.register_parameter(name, nn.Parameter(value))
            else:
                self.register_buffer(name, value)
            self.token_names.append(name)

    def forward(self, features, token_groups=None, permutation=None):
        updated = []
        if token_groups is None:
            token_groups = [getattr(self, name) for name in self.token_names]
        if permutation is not None:
            token_groups = [token_groups[index] for index in permutation]
        for feature, tokens in zip(features, token_groups):
            query = self.query(feature.transpose(1, 2))        # [B,T,32]
            key = self.key(tokens)                             # [N,32]
            value = self.value(tokens)                         # [N,32]
            score = torch.matmul(query, key.T) / (32 ** 0.5)
            # A null slot permits no reference to match the current point.
            score = torch.cat((score, score.new_zeros(*score.shape[:-1], 1)), dim=-1)
            attention = torch.softmax(score.float(), dim=-1).to(value.dtype)
            memory = torch.matmul(attention[..., :-1], value)
            gate = torch.sigmoid(self.presence(torch.cat((feature.transpose(1, 2), memory), -1)))
            updated.append(feature + (gate * self.output(memory)).transpose(1, 2))
        return updated


class OnlineReferenceAttention(LocalReferenceAttention):
    """E04: recompute reference tokens through the trainable Stage-1 encoder."""

    def __init__(self, token_groups, channels, stage1_checkpoint, token_bank,
                 physical_weight=0.0, resample_root=None, seed=2026):
        super().__init__(token_groups, channels)
        import sys
        from pathlib import Path

        stage1_dir = Path(__file__).resolve().parents[2] / "stage1"
        if str(stage1_dir) not in sys.path:
            sys.path.insert(0, str(stage1_dir))
        from e03_model import E03ReferenceEncoder

        checkpoint = torch.load(stage1_checkpoint, map_location="cpu", weights_only=True)
        architecture = checkpoint["architecture"]
        self.encoder = E03ReferenceEncoder(
            physical=architecture in ("e03b", "e03c"), masked=architecture == "e03c"
        )
        self.encoder.load_state_dict(checkpoint["model_state_dict"])
        self.physical_weight = float(physical_weight)
        if self.physical_weight and not hasattr(self.encoder, "physical_head"):
            self.encoder.physical_head = nn.Sequential(
                nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 6)
            )
        bank = torch.load(token_bank, map_location="cpu", weights_only=True)
        if "event_power_watts" not in bank:
            raise ValueError("Rebuild the token bank with event waveforms for E04")
        self.event_names = []
        self.register_buffer("power_offset", torch.as_tensor(checkpoint["normalization"]["offset"]))
        self.register_buffer("power_scale", torch.as_tensor(checkpoint["normalization"]["scale"]))
        self.register_buffer("physical_center", bank["physical_mean"])
        self.register_buffer("physical_scale", bank["physical_std"])
        if resample_root is not None:
            if Path(resample_root).resolve() != Path(bank["reference_root"]).resolve():
                raise ValueError("E04c reference root differs from its saved event pool")
            self.register_buffer("descriptor_center", bank["descriptor_mean"])
            self.register_buffer("descriptor_scale", bank["descriptor_std"])
            if "pool_power_watts" not in bank:
                raise ValueError("Rebuild E04c token bank with --include-resample-pool")
            if {tuple(h) for group in bank["pool_houses"] for h in group} - {
                tuple(h) for h in checkpoint["train_houses"]
            }:
                raise ValueError("E04c pool contains a house outside Stage-1 training")
            self.resample_pool = bank["pool_power_watts"]
            for app, groups in enumerate(self.resample_pool):
                if sum(len(group) for group in groups) < 4:
                    raise ValueError(f"E04c needs four independent training events for appliance {app}")
            self.resample_generator = torch.Generator().manual_seed(int(seed))
        else:
            self.resample_pool = None
        for app, events in enumerate(bank["event_power_watts"]):
            names = []
            for event_index, raw in enumerate(events):
                raw = torch.as_tensor(raw, dtype=torch.float32)
                bins = min(raw.numel(), 16)
                physical = self._physical_bins(raw, bins)
                name = f"event_{app}_{event_index}"
                self.register_buffer(name, (raw - self.power_offset) / self.power_scale)
                self.register_buffer(name + "_physical", physical)
                if self.physical_weight:
                    self.register_buffer(name + "_target", bank["descriptor_targets"][app][event_index])
                names.append(name)
            self.event_names.append(names)

    def _physical_bins(self, raw, bins):
        mean = F.adaptive_avg_pool1d(raw[None, None], bins).flatten()
        peak = F.adaptive_max_pool1d(raw[None, None], bins).flatten()
        std = torch.stack([chunk.std(unbiased=False) for chunk in torch.tensor_split(raw, bins)])
        duration = torch.full((bins,), raw.numel() * 8.0, device=raw.device)
        return (torch.stack((mean, std, peak, duration), dim=1)
                - self.physical_center) / self.physical_scale

    def _descriptor(self, raw):
        delta = torch.diff(raw)
        values = torch.stack((
            raw.new_tensor(raw.numel() * 8.0), raw.sum() * 8.0 / 3600.0,
            raw.mean(), raw.amax(), raw.std(unbiased=False),
            delta.abs().mean() if len(delta) else raw.new_zeros(()),
        ))
        return (torch.log1p(values) - self.descriptor_center) / self.descriptor_scale

    def _sample_reference_groups(self, device):
        groups = []
        for house_groups in self.resample_pool:
            house_order = torch.randperm(len(house_groups), generator=self.resample_generator).tolist()
            used = set()
            selected = []
            for slot in range(4):
                house_index = house_order[slot % len(house_order)]
                events = house_groups[house_index]
                available = [index for index in range(len(events)) if (house_index, index) not in used]
                if not available:
                    raise ValueError("E04c cannot draw four distinct events from the selected houses")
                index = available[int(torch.randint(len(available), (1,), generator=self.resample_generator))]
                used.add((house_index, index))
                raw = events[index].to(device)
                bins = min(raw.numel(), 16)
                waveform = (raw - self.power_offset) / self.power_scale
                physical = self._physical_bins(raw, bins)
                target = self._descriptor(raw) if self.physical_weight else None
                selected.append((waveform, physical, target))
            groups.append(selected)
        return groups

    def forward(self, features, permutation=None):
        token_groups = []
        physical_losses = []
        if self.training and self.resample_pool is not None:
            reference_groups = self._sample_reference_groups(features[0].device)
        else:
            reference_groups = [[(getattr(self, name), getattr(self, name + "_physical"),
                                  getattr(self, name + "_target") if self.physical_weight else None)
                                 for name in names] for names in self.event_names]
        for group in reference_groups:
            tokens = []
            for waveform, physical, target in group:
                local = self.encoder.local_features(waveform)
                bins = min(waveform.numel(), 16)
                descriptor = F.adaptive_avg_pool1d(local, bins).T
                tokens.append(torch.cat((descriptor, physical), dim=1))
                if self.physical_weight:
                    embedding = torch.cat((local.mean(-1), local.amax(-1)))
                    physical_losses.append(F.huber_loss(
                        self.encoder.physical_head(embedding), target
                    ))
            token_groups.append(torch.cat(tokens, dim=0))
        if self.physical_weight:
            self.last_physical_loss = torch.stack(physical_losses).mean()
        return super().forward(features, token_groups, permutation=permutation)


class OneHotQueryAttention(LocalReferenceAttention):
    """E05 control: replace appliance waveforms with projected one-hot queries."""

    def __init__(self, token_counts, channels):
        super().__init__([torch.zeros(count, 68) for count in token_counts], channels)
        self.query_projection = nn.Linear(5, 68)
        self.token_counts = list(token_counts)

    def forward(self, features, permutation=None):
        codes = torch.eye(5, device=features[0].device)
        embeddings = self.query_projection(codes)
        tokens = [embedding[None].expand(count, -1)
                  for embedding, count in zip(embeddings, self.token_counts)]
        return super().forward(features, tokens, permutation=permutation)


class LocalSignatureAdapter(nn.Module):
    """E01: match aggregate patches to frozen training-house event patches.

    The matcher deliberately exposes twelve channels per appliance: top-3
    difference-cosine mean/max plus local standard-deviation and peak
    differences at lengths 8, 16 and 32.  A zero-initialised residual
    projection keeps the module exactly inert at initialisation.
    """

    def __init__(self, references, channels):
        super().__init__()
        if len(references) != 5 or any(len(scales) != 3 for scales in references):
            raise ValueError("E01 references must be [5 appliances][3 scales]")
        self.scales = (8, 16, 32)
        self.reference_names = []
        for app, scales in enumerate(references):
            for scale, patches in zip(self.scales, scales):
                value = torch.as_tensor(patches, dtype=torch.float32)
                if value.ndim != 2 or value.shape[1] != scale:
                    raise ValueError(f"Invalid E01 patch shape for appliance {app}, scale {scale}: {tuple(value.shape)}")
                name = f"reference_{app}_{scale}"
                self.register_buffer(name, value)
                self.reference_names.append(name)
        self.adapter = nn.Sequential(
            nn.Conv1d(channels + 12, 32, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, channels, 1),
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    @staticmethod
    def _local_patches(signal, length):
        left = length // 2
        right = length - 1 - left
        padded = F.pad(signal, (left, right), mode="replicate")
        return padded.unfold(1, length, 1)

    def forward(self, features, aggregate):
        signal = aggregate[:, 0] if aggregate.dim() == 3 else aggregate
        signature_list = []
        name_index = 0
        for app in range(5):
            app_features = []
            for length in self.scales:
                patches = self._local_patches(signal, length)
                reference = getattr(self, self.reference_names[name_index]).to(patches)
                name_index += 1
                patch_delta = patches[..., 1:] - patches[..., :-1]
                reference_delta = reference[:, 1:] - reference[:, :-1]
                patch_delta = F.normalize(patch_delta, dim=-1, eps=1e-6)
                reference_delta = F.normalize(reference_delta, dim=-1, eps=1e-6)
                cosine = torch.einsum("btl,kl->btk", patch_delta, reference_delta)
                top = cosine.topk(min(3, cosine.shape[-1]), dim=-1).values
                patch_std = patches.std(dim=-1)
                patch_peak = patches.abs().amax(dim=-1)
                ref_std = reference.std(dim=-1).mean()
                ref_peak = reference.abs().amax(dim=-1).mean()
                app_features.extend((top.mean(-1), top.amax(-1),
                                     patch_std - ref_std, patch_peak - ref_peak))
            signature = torch.stack(app_features, dim=1)  # [B, 12, T]
            signature_list.append(signature)
        updated = []
        for feature, signature in zip(features, signature_list):
            updated.append(feature + self.adapter(torch.cat([feature, signature], dim=1)))
        return updated


# ===========================================================================
# The model. Read these two forwards. That is the whole graph.
# ===========================================================================

class MARTNILMBackbone(nn.Module):
    def __init__(
        self,
        input_channels=1, num_appliances=5, output_length=64, hidden_channels=64,
        channel_schedule=None, stem_kernel_size=7, stage_kernel_size=5, num_blocks=5,
        kernel_size=5, temporal_dropout=0.1, head_dropout=0.1,
        max_dilation=128, gate_mode="soft_train_hard_eval",
        gate_threshold=0.5, appliance_off_norm=None,
        head_local_layers=2, head_kernel_size=3, head_use_residual=True,
        use_multiscale_stem=False, detail_kernels=None, detail_branch_channels=12,
        feature_encoder_enabled=True, temporal_encoder_enabled=True,
        appliance_decoder_enabled=True,
        stem_norm_type="batch", temporal_norm_type="batch", head_norm_type="batch",
        task_attention_enabled=False, task_attention_reduction=4,
        cross_appliance_enabled=False, cross_appliance_mode="bottleneck",
        cross_appliance_residual_scale=0.5, cross_appliance_dropout=0.0,
        cross_appliance_mid_channels=None,
        cross_appliance_attention_channels=16,
        dual_expert_enabled=False, dual_expert_local_channels=32,
        dual_expert_local_kernel_size=5, dual_expert_local_dilations=None,
        dual_expert_local_norm_type="group", dual_expert_dropout=0.1,
        dual_expert_gate_hidden_channels=32,
        dual_expert_gate_initial_local_weight=0.1,
        dual_expert_share_local=True,
    ):
        super().__init__()
        self.input_channels = int(input_channels)
        self.num_appliances = int(num_appliances)
        self.output_length = int(output_length)
        self.hidden_channels = int(hidden_channels)
        self.gate_mode = str(gate_mode or "soft").lower()
        self.gate_threshold = float(gate_threshold)
        self.feature_encoder_enabled = bool(feature_encoder_enabled)
        self.temporal_encoder_enabled = bool(temporal_encoder_enabled)
        self.appliance_decoder_enabled = bool(appliance_decoder_enabled)
        self.dual_expert_enabled = bool(dual_expert_enabled)
        self.dual_expert_share_local = bool(dual_expert_share_local)
        self.last_expert_gates = None
        off_norms = list(appliance_off_norm or [0.0] * self.num_appliances)
        if len(off_norms) != self.num_appliances:
            raise ValueError(f"appliance_off_norm length {len(off_norms)} != {self.num_appliances}")

        # stem: (B, C_in, T) -> (B, C, T). Name kept for checkpoints.
        schedule = [int(w) for w in channel_schedule] if channel_schedule else None
        detail_kernels = [int(k) for k in (detail_kernels or [3, 5, 9])]
        ms = dict(kernels=detail_kernels, branch_channels=int(detail_branch_channels), norm_type=stem_norm_type)
        if schedule:
            if schedule[-1] != self.hidden_channels:
                raise ValueError(
                    f"hidden_channels must match last channel_schedule entry; "
                    f"got {self.hidden_channels} vs {schedule}."
                )
            if use_multiscale_stem:
                parts = [MultiScaleWaveformStem(self.input_channels, schedule[0], **ms)]
                if schedule[1:]:
                    if self.feature_encoder_enabled:
                        parts.append(StagedFeatureExtractor(
                            schedule[0], schedule[1:], int(stage_kernel_size), int(stage_kernel_size), stem_norm_type
                        ))
                    else:
                        # Keep only the pointwise channel adapter required by
                        # the 128-channel downstream interface. It adds no
                        # temporal context, so the feature encoder itself is
                        # absent in the module-level ablation.
                        parts.append(nn.Sequential(
                            nn.Conv1d(schedule[0], self.hidden_channels, 1),
                            make_norm_1d(self.hidden_channels, stem_norm_type),
                            nn.ReLU(inplace=True),
                        ))
                self.aggregate_feature_extractor = nn.Sequential(*parts)
            else:
                self.aggregate_feature_extractor = StagedFeatureExtractor(
                    self.input_channels, schedule, int(stem_kernel_size), int(stage_kernel_size), stem_norm_type
                )
        elif use_multiscale_stem:
            self.aggregate_feature_extractor = MultiScaleWaveformStem(self.input_channels, self.hidden_channels, **ms)
        else:
            k = int(stem_kernel_size)
            self.aggregate_feature_extractor = nn.Sequential(
                nn.Conv1d(self.input_channels, self.hidden_channels, k, padding=k // 2),
                make_norm_1d(self.hidden_channels, stem_norm_type),
                nn.ReLU(inplace=True),
            )

        cycle = max(1, int(max_dilation)).bit_length()
        self.temporal_encoder = nn.Sequential(*(
            [
                ResidualTemporalBlock(
                    self.hidden_channels, kernel_size, 2 ** (i % cycle),
                    float(temporal_dropout), temporal_norm_type,
                )
                for i in range(num_blocks)
            ]
            if self.temporal_encoder_enabled else []
        ))
        self.local_expert = None
        self.local_experts = None
        self.expert_gates = None
        if self.dual_expert_enabled:
            local_expert_kwargs = dict(
                local_channels=int(dual_expert_local_channels),
                output_channels=self.hidden_channels,
                kernel_size=int(dual_expert_local_kernel_size),
                dilations=dual_expert_local_dilations or [1, 2, 4],
                dropout=float(dual_expert_dropout),
                norm_type=str(dual_expert_local_norm_type),
            )
            if self.dual_expert_share_local:
                self.local_expert = LocalTransientExpert(**local_expert_kwargs)
            else:
                # The context encoder remains shared. Only this small raw/k=1
                # path is private, so weak appliance evidence is not forced
                # through one representation optimized by all five losses.
                self.local_experts = nn.ModuleList([
                    LocalTransientExpert(**local_expert_kwargs)
                    for _ in range(self.num_appliances)
                ])
            self.expert_gates = nn.ModuleList([
                ApplianceExpertGate(
                    self.hidden_channels,
                    int(dual_expert_gate_hidden_channels),
                    initial_local_weight=float(dual_expert_gate_initial_local_weight),
                )
                for _ in range(self.num_appliances)
            ])
        self.appliance_heads = nn.ModuleList([
            ApplianceHead(
                self.hidden_channels, float(head_dropout),
                gate_mode=self.gate_mode, gate_threshold=self.gate_threshold,
                off_norm=off_norms[i], head_local_layers=int(head_local_layers),
                head_kernel_size=int(head_kernel_size), head_use_residual=bool(head_use_residual),
                norm_type=head_norm_type, use_task_attention=bool(task_attention_enabled),
                task_attention_reduction=int(task_attention_reduction),
                decoder_enabled=self.appliance_decoder_enabled,
            )
            for i in range(self.num_appliances)
        ])
        self.cross_appliance_distill = None
        if cross_appliance_enabled:
            mode = str(cross_appliance_mode or "bottleneck").lower()
            kw = dict(num_appliances=self.num_appliances, channels=self.hidden_channels,
                      residual_scale=float(cross_appliance_residual_scale),
                      dropout=float(cross_appliance_dropout))
            if mode in {"relation_attention", "attention", "relational"}:
                self.cross_appliance_distill = CrossApplianceRelationAttention(
                    attention_channels=int(cross_appliance_attention_channels), **kw
                )
            elif mode in {"bottleneck", "distill", "pad_lite"}:
                self.cross_appliance_distill = CrossApplianceDistill(mid_channels=cross_appliance_mid_channels, **kw)
            else:
                raise ValueError(f"cross_appliance.mode must be bottleneck|relation_attention, got {cross_appliance_mode!r}")

    def enable_shared_query_head(self):
        """E05: one power/state decoder and one feature decoder for all queries."""
        self.register_buffer("shared_off_norms", torch.stack([
            head.off_norm.detach().clone() for head in self.appliance_heads
        ]))
        self.shared_head = self.appliance_heads[0]
        del self.appliance_heads
        self.shared_query_head = True
        self.query_permutation_override = None
        if isinstance(self.cross_appliance_distill, CrossApplianceRelationAttention):
            old = self.cross_appliance_distill
            self.cross_appliance_distill = CrossApplianceRelationAttention(
                self.num_appliances, self.hidden_channels,
                residual_scale=old.residual_scale, dropout=old.dropout.p,
                attention_channels=32,
            )

    def set_query_permutation(self, order):
        self.query_permutation_override = list(order) if order is not None else None

    def enable_event_refinement(self, appliance_indices=(2, 3)):
        """E06c: zero-initialized temporal residual for dishwasher and washer."""
        self.event_refinement = nn.ModuleDict()
        for index in appliance_indices:
            layer = nn.Conv1d(self.hidden_channels, self.hidden_channels, 3,
                              padding=16, dilation=16)
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.event_refinement[str(index)] = layer

    def forward(self, x, raw_input=None, alpha_one=None):
        # x: (B, T) or (B, C, T) or (B, T, C)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        elif x.dim() == 3 and x.shape[-1] == self.input_channels:
            x = x.permute(0, 2, 1)
        x = x.float()                                          # (B, C_in, T)

        h = self.aggregate_feature_extractor(x)                # (B, C, T)
        for block in self.temporal_encoder:
            h = block(h)                                       # (B, C, T)

        context_features = _match_time_length(h, self.output_length)  # (B, C, T_out)
        routed_features = [context_features] * self.num_appliances
        self.last_expert_gates = None
        if self.dual_expert_enabled:
            if raw_input is None:
                if x.shape[1] != 1:
                    raise ValueError(
                        "dual_expert requires raw_input=(B,1,T) when encoded input has multiple channels"
                    )
                raw_input = x
            elif raw_input.dim() == 2:
                raw_input = raw_input.unsqueeze(1)
            elif raw_input.dim() == 3 and raw_input.shape[-1] == 1:
                raw_input = raw_input.permute(0, 2, 1)
            if raw_input.dim() != 3 or raw_input.shape[1] != 1:
                raise ValueError(
                    f"dual_expert raw_input must have shape (B,1,T), got {tuple(raw_input.shape)}"
                )
            if alpha_one is None:
                raise ValueError("dual_expert requires the alpha=1 GL channel")
            if alpha_one.dim() == 2:
                alpha_one = alpha_one.unsqueeze(1)
            elif alpha_one.dim() == 3 and alpha_one.shape[-1] == 1:
                alpha_one = alpha_one.permute(0, 2, 1)
            if alpha_one.dim() != 3 or alpha_one.shape[1] != 1:
                raise ValueError(
                    f"dual_expert alpha_one must have shape (B,1,T), got {tuple(alpha_one.shape)}"
                )
            if self.dual_expert_share_local:
                shared_local = _match_time_length(
                    self.local_expert(raw_input.float(), alpha_one.float()),
                    self.output_length,
                )
                local_features = [shared_local] * self.num_appliances
            else:
                local_features = [
                    _match_time_length(
                        expert(raw_input.float(), alpha_one.float()),
                        self.output_length,
                    )
                    for expert in self.local_experts
                ]
            routed_features, gate_weights = [], []
            for gate, appliance_local in zip(self.expert_gates, local_features):
                fused, weights = gate(appliance_local, context_features)
                routed_features.append(fused)
                gate_weights.append(weights)
            # (B, A, 2, T_out), stored detached for training diagnostics only.
            self.last_expert_gates = torch.stack(gate_weights, dim=1).detach()

        if getattr(self, "shared_query_head", False):
            feats = [self.shared_head.encode_features(z_i) for z_i in routed_features]
            order = (self.query_permutation_override
                     if self.query_permutation_override is not None
                     else torch.randperm(self.num_appliances).tolist() if self.training
                     else list(range(self.num_appliances)))
            feats = [feats[index] for index in order]
        else:
            feats = [head.encode_features(z_i)
                     for head, z_i in zip(self.appliance_heads, routed_features)]
            order = None
        if hasattr(self, "conditioner"):
            feats = self.conditioner(feats)
        if hasattr(self, "signature_adapter"):
            feats = self.signature_adapter(feats, x)
        if hasattr(self, "reference_attention"):
            feats = (self.reference_attention(feats, permutation=order)
                     if order is not None else self.reference_attention(feats))
        if self.cross_appliance_distill is not None:
            feats = self.cross_appliance_distill(feats)
        if hasattr(self, "event_refinement"):
            feats = [feature + self.event_refinement[str(index)](feature)
                     if str(index) in self.event_refinement else feature
                     for index, feature in enumerate(feats)]
        powers, states = [], []
        for index, f in enumerate(feats):
            if order is None:
                p, s = self.appliance_heads[index].decode_from_features(f)
            else:
                p, s = self.shared_head.decode_from_features(
                    f, off_norm=self.shared_off_norms[order[index]]
                )
            powers.append(p)
            states.append(s)
        if order is not None:
            inverse = [order.index(index) for index in range(self.num_appliances)]
            powers = [powers[index] for index in inverse]
            states = [states[index] for index in inverse]
        power = torch.cat(powers, dim=1).permute(0, 2, 1)      # (B, T_out, A)
        logits = torch.cat(states, dim=1).permute(0, 2, 1)

        return power, logits


class MARTNILM(nn.Module):
    """Start here. frontend then backbone. Checkpoint prefixes: frontend.* / backbone.*."""

    def __init__(self, *, backbone: MARTNILMBackbone, frontend: FractionalFrontEnd):
        super().__init__()
        if int(backbone.input_channels) != int(frontend.out_channels):
            raise ValueError(
                f"backbone input_channels must be {frontend.out_channels}, got {backbone.input_channels}."
            )
        self.frontend = frontend
        self.backbone = backbone
        if self.backbone.dual_expert_enabled and self.frontend.alpha_one_index is None:
            raise ValueError("dual expert requires fractional alphas to include 1.0")
        self.input_channels = 1
        self.feature_channels = int(frontend.out_channels)
        self.num_appliances = backbone.num_appliances
        self.output_length = backbone.output_length

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)                                 # (B, T) -> (B, 1, T)
        elif x.dim() == 3 and x.shape[-1] == 1:
            x = x.permute(0, 2, 1)                             # (B, T, 1) -> (B, 1, T)
        raw_input = x.float()                                 # (B, 1, T)
        if self.backbone.dual_expert_enabled:
            features, alpha_one = self.frontend(raw_input, return_alpha_one=True)
        else:
            features = self.frontend(raw_input)
            alpha_one = None
        return self.backbone(features, raw_input=raw_input, alpha_one=alpha_one)

    @property
    def last_expert_gates(self):
        return self.backbone.last_expert_gates

# ===========================================================================
# YAML / training. Skip this while reading the network.
# ===========================================================================

@dataclass
class MARTNILMConfig:
    input_channels: int = 1
    num_appliances: int = 5
    output_length: int = 64
    hidden_channels: int = 64
    channel_schedule: list[int] | None = None
    stem_kernel_size: int = 7
    stage_kernel_size: int = 5
    num_blocks: int = 5
    kernel_size: int = 5
    temporal_dropout: float = 0.1
    head_dropout: float = 0.1
    max_dilation: int = 128
    gate_mode: str = "soft_train_hard_eval"
    gate_threshold: float = 0.5
    head_local_layers: int = 2
    head_kernel_size: int = 3
    head_use_residual: bool = True
    use_multiscale_stem: bool = False
    detail_kernels: list[int] = field(default_factory=lambda: [3, 5, 9])
    detail_branch_channels: int = 12
    feature_encoder_enabled: bool = True
    temporal_encoder_enabled: bool = True
    appliance_decoder_enabled: bool = True
    stem_norm_type: str = "batch"
    temporal_norm_type: str = "batch"
    head_norm_type: str = "batch"
    task_attention_enabled: bool = False
    task_attention_reduction: int = 4
    cross_appliance_enabled: bool = False
    cross_appliance_mode: str = "bottleneck"
    cross_appliance_residual_scale: float = 0.5
    cross_appliance_dropout: float = 0.0
    cross_appliance_mid_channels: int | None = None
    cross_appliance_attention_channels: int = 16
    dual_expert_enabled: bool = False
    dual_expert_local_channels: int = 32
    dual_expert_local_kernel_size: int = 5
    dual_expert_local_dilations: list[int] = field(default_factory=lambda: [1, 2, 4])
    dual_expert_local_norm_type: str = "group"
    dual_expert_dropout: float = 0.1
    dual_expert_gate_hidden_channels: int = 32
    dual_expert_gate_initial_local_weight: float = 0.1
    dual_expert_share_local: bool = True


def mart_nilm_config(architecture):
    a = architecture
    legacy_dropout = float(a.get("dropout", 0.1))
    task = a.get("task_attention") if isinstance(a.get("task_attention"), dict) else {}
    cross = a.get("cross_appliance") if isinstance(a.get("cross_appliance"), dict) else {}
    dual = a.get("dual_expert") if isinstance(a.get("dual_expert"), dict) else {}
    mid = cross.get("mid_channels", None)
    return MARTNILMConfig(
        input_channels=int(a.get("input_channels", a.get("input_size", 1))),
        num_appliances=int(a.get("num_appliances", 5)),
        output_length=int(a.get("output_length", 64)),
        hidden_channels=int(a.get("hidden_channels", a.get("hidden", 64))),
        channel_schedule=a.get("channel_schedule"),
        stem_kernel_size=int(a.get("stem_kernel_size", 7)),
        stage_kernel_size=int(a.get("stage_kernel_size", 5)),
        num_blocks=int(a.get("num_blocks", 5)),
        kernel_size=int(a.get("kernel_size", 5)),
        temporal_dropout=float(a.get("temporal_dropout", legacy_dropout)),
        head_dropout=float(a.get("head_dropout", legacy_dropout)),
        max_dilation=int(a.get("max_dilation", 128)),
        gate_mode=str(a.get("gate_mode", "soft_train_hard_eval")),
        gate_threshold=float(a.get("gate_threshold", 0.5)),
        head_local_layers=int(a.get("head_local_layers", 2)),
        head_kernel_size=int(a.get("head_kernel_size", 3)),
        head_use_residual=bool(a.get("head_use_residual", True)),
        use_multiscale_stem=bool(a.get("use_multiscale_stem", False)),
        detail_kernels=[int(k) for k in a.get("detail_kernels", [3, 5, 9])],
        detail_branch_channels=int(a.get("detail_branch_channels", 12)),
        feature_encoder_enabled=bool(a.get("feature_encoder_enabled", True)),
        temporal_encoder_enabled=bool(a.get("temporal_encoder_enabled", True)),
        appliance_decoder_enabled=bool(a.get("appliance_decoder_enabled", True)),
        stem_norm_type=str(a.get("stem_norm_type", "batch")),
        temporal_norm_type=str(a.get("temporal_norm_type", "batch")),
        head_norm_type=str(a.get("head_norm_type", "batch")),
        task_attention_enabled=bool(task.get("enabled", False)),
        task_attention_reduction=int(task.get("reduction", 4)),
        cross_appliance_enabled=bool(cross.get("enabled", False)),
        cross_appliance_mode=str(cross.get("mode", "bottleneck")),
        cross_appliance_residual_scale=float(cross.get("residual_scale", 0.5)),
        cross_appliance_dropout=float(cross.get("dropout", legacy_dropout)),
        cross_appliance_mid_channels=None if mid is None else int(mid),
        cross_appliance_attention_channels=int(cross.get("attention_channels", 16)),
        dual_expert_enabled=bool(dual.get("enabled", False)),
        dual_expert_local_channels=int(dual.get("local_channels", 32)),
        dual_expert_local_kernel_size=int(dual.get("local_kernel_size", 5)),
        dual_expert_local_dilations=[int(d) for d in dual.get("local_dilations", [1, 2, 4])],
        dual_expert_local_norm_type=str(dual.get("local_norm_type", "group")),
        dual_expert_dropout=float(dual.get("dropout", legacy_dropout)),
        dual_expert_gate_hidden_channels=int(dual.get("gate_hidden_channels", 32)),
        dual_expert_gate_initial_local_weight=float(dual.get("gate_initial_local_weight", 0.1)),
        dual_expert_share_local=bool(dual.get("share_local_expert", True)),
    )


def build_mart_nilm_backbone(
    cfg, *, num_appliances, output_length, appliance_off_norm=None,
    input_channels=None,
):
    kwargs = asdict(cfg)
    kwargs.update(num_appliances=int(num_appliances), output_length=int(output_length),
                  appliance_off_norm=appliance_off_norm)
    if input_channels is not None:
        kwargs["input_channels"] = int(input_channels)
    return MARTNILMBackbone(**kwargs)


def build_mart_nilm(
    architecture, *, num_appliances, output_length, appliance_off_norm=None,
):
    block = architecture.get("fractional") if isinstance(architecture.get("fractional"), dict) else {}
    if block.get("alphas") is None:
        k = int(block.get("k", 8))
        if k < 1:
            raise ValueError(f"k must be >= 1 so the fractional frontend includes alpha=1, got {k}")
        alphas = [1.0] if k == 1 else [round((i + 1) / k, 6) for i in range(k)]
    else:
        alphas = [float(a) for a in block["alphas"]]
    memory = block.get("memory", None)
    frontend = FractionalFrontEnd(
        alphas=alphas,
        include_raw=bool(block.get("include_raw", True)),
        memory=None if memory is None else int(memory),
        h=float(block.get("h", 1.0)),
        channel_normalize=str(block.get("channel_normalize", "mean_std")),
        include_delta=bool(block.get("include_delta", False)),
        include_abs_delta=bool(block.get("include_abs_delta", False)),
        include_local_contrast=bool(block.get("include_local_contrast", False)),
        local_contrast_span=int(block.get("local_contrast_span", 45)),
        local_contrast_alpha=float(block.get("local_contrast_alpha", 1.0)),
        local_contrast_eps=float(block.get("local_contrast_eps", 0.05)),
        local_contrast_clip=float(block.get("local_contrast_clip", 5.0)),
        rolling_windows=[int(w) for w in (block.get("rolling_windows") or [])],
        include_rolling_mean=bool(block.get("include_rolling_mean", False)),
        include_rolling_std=bool(block.get("include_rolling_std", False)),
    )
    arch = dict(architecture)
    arch["input_channels"] = int(frontend.out_channels)
    backbone = build_mart_nilm_backbone(
        mart_nilm_config(arch), num_appliances=num_appliances, output_length=output_length,
        appliance_off_norm=appliance_off_norm, input_channels=int(frontend.out_channels),
    )
    conditioning = architecture.get("conditioning") or {}
    mode = conditioning.get("mode", "none")
    if mode in ("reference", "id"):
        if num_appliances != 5:
            raise ValueError("This experiment expects five appliance heads.")
        vectors = (
            conditioning["vectors"] if mode == "reference"
            else torch.eye(5, 128, dtype=torch.float32)
        )
        backbone.conditioner = ApplianceConditioning(vectors, backbone.hidden_channels)
    elif mode == "prototype":
        backbone.conditioner = PrototypeConditioning(
            conditioning["prototypes"], backbone.hidden_channels
        )
    elif mode != "none":
        raise ValueError(f"Unknown conditioning mode: {mode}")
    signature = architecture.get("signature_matching") or {}
    if signature.get("enabled", False):
        backbone.signature_adapter = LocalSignatureAdapter(
            signature["references"], backbone.hidden_channels
        )
    dynamic = architecture.get("reference_attention") or {}
    if dynamic.get("enabled", False):
        if dynamic.get("onehot_query", False):
            backbone.reference_attention = OneHotQueryAttention(
                [len(group) for group in dynamic["tokens"]], backbone.hidden_channels,
            )
        elif dynamic.get("online_stage1_checkpoint"):
            backbone.reference_attention = OnlineReferenceAttention(
                dynamic["tokens"], backbone.hidden_channels,
                dynamic["online_stage1_checkpoint"], dynamic["token_bank_path"],
                physical_weight=dynamic.get("physical_weight", 0.0),
                resample_root=dynamic.get("resample_root"), seed=dynamic.get("resample_seed", 2026),
            )
        else:
            backbone.reference_attention = LocalReferenceAttention(
                dynamic["tokens"], backbone.hidden_channels,
                trainable_tokens=dynamic.get("trainable_tokens", False),
            )
    if (architecture.get("shared_query_head") or {}).get("enabled", False):
        backbone.enable_shared_query_head()
    if (architecture.get("event_refinement") or {}).get("enabled", False):
        backbone.enable_event_refinement()
    return MARTNILM(backbone=backbone, frontend=frontend)


def _to_numpy(t):
    return t.detach().float().cpu().numpy()


def _resolve_pos_weight(adapter, loss_cfg):
    configured = loss_cfg.get("pos_weight")
    if configured is not None and str(configured).lower() not in {"auto", "null", "none"}:
        return configured
    weights = adapter._data_loader().estimate_state_pos_weights("train")
    cap = loss_cfg.get("pos_weight_cap", None)
    if cap not in (None, "", "none", "null"):
        weights = np.minimum(weights, float(cap))
    return weights.tolist()


def _pred_on_from_config(adapter, power_norm, state_prob):
    source = str(adapter.model_cfg.get("evaluation", {}).get("pred_on_source", "state_head")).lower()
    if source == "state_head":
        return (state_prob >= 0.5).astype(np.int32)
    loader = adapter._data_loader()
    if loader.state_threshold_watts is None:
        raise ValueError("pred_on_source=power_threshold requires threshold training labels")
    power_on = (loader.denorm_to_watts(power_norm) > np.asarray(loader.state_threshold_watts, np.float32)).astype(np.int32)
    if source == "power_threshold":
        return power_on
    if source == "combined":
        return np.maximum((state_prob >= 0.5).astype(np.int32), power_on).astype(np.int32)
    raise ValueError("evaluation.pred_on_source must be state_head, power_threshold, or combined")


class MARTNILMBaseAdapter(BaseNILMAdapter):
    """Shared implementation behind the public MART-NILM adapter."""

    name = "mart_nilm_base"

    def build_model(self, device):
        apps = self.cfg["appliances"]
        return build_mart_nilm_backbone(
            mart_nilm_config(self.model_cfg["architecture"]),
            num_appliances=len(apps),
            output_length=int(self.model_cfg["windowing"].get("output_window_length", 1)),
            appliance_off_norm=appliance_off_norm_normalized(self.experiment, apps),
        ).to(device)

    def build_loss(self):
        from model.MARTNILM_loss import MARTNILMLoss
        cfg = self.model_cfg.get("loss", {})
        loader = self._data_loader()
        return MARTNILMLoss(
            lambda_state=float(cfg.get("lambda_state", 0.1)),
            task_balance=str(cfg.get("task_balance", "none")),
            task_balance_ratio_limit=float(cfg.get("task_balance_ratio_limit", 3.0)),
            pos_weight=_resolve_pos_weight(self, cfg),
            power_scale=loader.loss_scale,
            target_mean=loader.norm.target_mean,
            power_on_weight=float(cfg.get("power_on_weight", 0.0)),
            power_off_weight=float(cfg.get("power_off_weight", 0.0)),
            power_delta_weight=float(cfg.get("power_delta_weight", 0.0)),
            power_delta_on_only=bool(cfg.get("power_delta_on_only", True)),
            state_fp_weight=float(cfg.get("state_fp_weight", 0.0)),
            power_energy_relative_weight=float(cfg.get("power_energy_relative_weight", 0.0)),
            energy_floor_watts=float(cfg.get("energy_floor_watts", 10.0)),
        )

    def step(self, model, loss_fn, batch, target_batch=None):
        import torch
        import torch.nn.functional as F

        x, y, z = batch[:3]
        cross_pair = isinstance(y, (tuple, list))
        if cross_pair:
            y_swapped, z_swapped = y[1], z[1]
            y, z = y[0], z[0]
            unchanged = batch[3][:, None, :]
        background_mask = batch[3][:, None, :] if not cross_pair and isinstance(x, (tuple, list)) and len(batch) == 4 else None
        valid_fridge = batch[3] if len(batch) == 4 and not isinstance(x, (tuple, list)) else None
        z = z.float()

        paired_background = isinstance(x, (tuple, list))
        if paired_background:
            if len(x) != 2:
                raise ValueError(
                    "background consistency expects exactly two input views: "
                    "(real aggregate, background-swapped aggregate)"
                )
            x_real, x_swapped = x
        else:
            x_real, x_swapped = x, None

        power_pred, state_logits = model(x_real)
        out = loss_fn(power_pred, state_logits, y, z)
        state_prob = torch.sigmoid(state_logits)

        loss = out.loss
        loss_power = out.loss_power
        loss_state = out.loss_state
        loss_state_term = out.loss_state_term
        loss_energy_relative = out.loss_energy_relative
        mae = out.mae
        loss_power_per_appliance = out.loss_power_per_appliance
        loss_state_per_appliance = out.loss_state_per_appliance
        consistency_logs = {}

        continuity_cfg = self.model_cfg.get("training", {}).get("fridge_continuity")
        if continuity_cfg is not None and valid_fridge is not None:
            # Consecutive observed fridge-ON samples inside one source segment.
            # Window construction already prevents crossing sequence/time gaps.
            fridge_i = self.cfg["appliances"].index("fridge")
            mask = z[:, 1:, fridge_i] * z[:, :-1, fridge_i] * valid_fridge[:, 1:] * valid_fridge[:, :-1]
            q_fridge = state_prob[:, :, fridge_i]
            loss_cont = ((q_fridge[:, 1:] - q_fridge[:, :-1]).abs() * mask).sum() / mask.sum().clamp_min(1)
            loss = loss + float(continuity_cfg["weight"]) * loss_cont
            consistency_logs["loss_fridge_continuity"] = float(loss_cont.detach())
            consistency_logs["fridge_continuity_pairs"] = float(mask.sum().detach())

        if x_swapped is not None:
            swapped_power, swapped_logits = model(x_swapped)
            swapped_out = loss_fn(
                swapped_power, swapped_logits,
                y_swapped if cross_pair else y,
                z_swapped.float() if cross_pair else z,
            )

            # Both views receive their own labels. Apply invariance only to
            # channels unchanged by the intervention and fully observed pairs.
            if cross_pair or background_mask is not None:
                invariant = unchanged if cross_pair else background_mask
                denominator = (invariant.sum() * y.shape[1]).clamp_min(1)
                loss_consistency_state = (
                    (torch.sigmoid(swapped_logits) - state_prob).square() * invariant
                ).sum() / denominator
                loss_consistency_power = (
                    F.smooth_l1_loss(swapped_power, power_pred, reduction="none") * invariant
                ).sum() / denominator
            else:
                loss_consistency_state = F.mse_loss(torch.sigmoid(swapped_logits), state_prob)
                loss_consistency_power = F.smooth_l1_loss(swapped_power, power_pred)
            loss_consistency = loss_consistency_state + loss_consistency_power
            consistency_cfg = (
                self.model_cfg.get("training", {}).get(
                    "cross_consistency" if cross_pair else "background_consistency"
                ) or {}
            )
            consistency_weight = float(consistency_cfg.get("weight", 0.1))
            if consistency_weight < 0.0:
                raise ValueError("training.background_consistency.weight must be >= 0")

            loss = 0.5 * (out.loss + swapped_out.loss) + consistency_weight * loss_consistency
            loss_power = 0.5 * (out.loss_power + swapped_out.loss_power)
            loss_state = 0.5 * (out.loss_state + swapped_out.loss_state)
            loss_state_term = 0.5 * (out.loss_state_term + swapped_out.loss_state_term)
            loss_energy_relative = 0.5 * (
                out.loss_energy_relative + swapped_out.loss_energy_relative
            )
            mae = 0.5 * (out.mae + swapped_out.mae)
            loss_power_per_appliance = 0.5 * (
                out.loss_power_per_appliance + swapped_out.loss_power_per_appliance
            )
            loss_state_per_appliance = 0.5 * (
                out.loss_state_per_appliance + swapped_out.loss_state_per_appliance
            )
            consistency_logs = {
                "loss_supervised": float(
                    (0.5 * (out.loss + swapped_out.loss)).detach()
                ),
                "loss_background_consistency": float(loss_consistency.detach()),
                "loss_background_consistency_state": float(
                    loss_consistency_state.detach()
                ),
                "loss_background_consistency_power": float(
                    loss_consistency_power.detach()
                ),
            }
            if cross_pair or background_mask is not None:
                consistency_logs["eligible_pairs"] = float((invariant.sum(dim=2) > 0).sum().detach())

        online = getattr(model.backbone, "reference_attention", None)
        if isinstance(online, OnlineReferenceAttention) and online.physical_weight:
            loss = loss + online.physical_weight * online.last_physical_loss
            consistency_logs["loss_reference_physical"] = float(online.last_physical_loss.detach())

        fridge_fp_weight = float(self.model_cfg.get("loss", {}).get("e06b_fridge_fp_weight", 0.0))
        if fridge_fp_weight:
            fridge_off = 1.0 - z[:, :, 1]
            fridge_fp = (fridge_off * state_prob[:, :, 1].square()).mean()
            loss = loss + fridge_fp_weight * fridge_fp
            consistency_logs["loss_e06b_fridge_fp"] = float(fridge_fp.detach())

        pred_state = torch.from_numpy(
            _pred_on_from_config(self, _to_numpy(power_pred), _to_numpy(state_prob))
        ).long()
        app_logs = {
            f"loss_power_{app}": float(loss_power_per_appliance[i].detach())
            for i, app in enumerate(self.cfg["appliances"])
        }
        app_logs.update({
            f"loss_state_{app}": float(loss_state_per_appliance[i].detach())
            for i, app in enumerate(self.cfg["appliances"])
        })
        logs = {
            "loss": float(loss.detach()),
            "loss_power": float(loss_power.detach()),
            "loss_state": float(loss_state.detach()),
            "loss_state_term": float(loss_state_term.detach()),
            "loss_energy_relative": float(loss_energy_relative.detach()),
            "mae": float(mae.detach()),
            **consistency_logs,
            **app_logs,
        }
        expert_gates = getattr(model, "last_expert_gates", None)
        if expert_gates is not None:
            # Stored gate shape is (B, A, 2, T); logs use local-expert weight.
            local_gate = expert_gates[:, :, 0, :].permute(0, 2, 1)
            if local_gate.shape[:2] != z.shape[:2]:
                raise ValueError(
                    f"expert gate timeline {tuple(local_gate.shape)} does not match labels {tuple(z.shape)}"
                )
            for app_i, app in enumerate(self.cfg["appliances"]):
                weights = local_gate[:, :, app_i]
                on_mask = z[:, :, app_i] >= 0.5
                logs[f"gate_local_{app}"] = float(weights.mean())
                if bool(on_mask.any()):
                    logs[f"gate_local_on_{app}"] = float(weights[on_mask].mean())
                if bool((~on_mask).any()):
                    logs[f"gate_local_off_{app}"] = float(weights[~on_mask].mean())
        return StepOutput(
            loss=loss,
            logs=logs,
            aux={
                "pred_state": pred_state.detach().cpu(),
                "state_prob": state_prob.detach().float().cpu(),
                "true_state": z.long().detach().cpu(),
                "pred_power": power_pred.detach().float().cpu(),
                "true_power": y.detach().cpu(),
            },
        )

    @torch.no_grad()
    def predict_dataloader(self, model, loader, device, *, max_batches=None, split="test"):
        import torch
        model.eval()
        pred_power, pred_state, true_power, true_state, sample_indices = [], [], [], [], []
        offset = 0
        for i, (x, y, z) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            power_pred, state_logits = model(x.to(device))
            pred_power.append(_to_numpy(power_pred))
            pred_state.append(_to_numpy(torch.sigmoid(state_logits)))
            true_power.append(y.numpy())
            true_state.append(z.numpy())
            sample_indices.append(self._sample_index(offset, len(x)))
            offset += len(x)
        return self.finalize_prediction_bundle(
            split=split, sample_indices=sample_indices,
            pred_power_batches=pred_power, pred_state_batches=pred_state,
            true_power_batches=true_power, true_state_batches=true_state,
        )


class MARTNILMAdapter(MARTNILMBaseAdapter):
    name = "mart_nilm"

    def initialize_from_parent(self, model, checkpoint):
        attention = getattr(model.backbone, "reference_attention", None)
        if isinstance(attention, OneHotQueryAttention):
            for name in attention.token_names:
                getattr(attention, name).zero_()
        if not getattr(model.backbone, "shared_query_head", False):
            return
        source = torch.load(checkpoint, map_location="cpu", weights_only=False)
        source_state = source.get("model_state_dict", source)
        prefix = "backbone.appliance_heads.0."
        head_state = {
            name: source_state[prefix + name]
            for name in model.backbone.shared_head.state_dict()
            if prefix + name in source_state
        }
        model.backbone.shared_head.load_state_dict(head_state, strict=False)
        print(f"Initialized E05 shared head from appliance head 0: {len(head_state)} tensors", flush=True)

    def on_epoch_start(self, model, epoch):
        online = getattr(model.backbone, "reference_attention", None)
        if isinstance(online, OnlineReferenceAttention):
            settings = self.model_cfg["architecture"]["reference_attention"]
            control = settings.get("freeze_encoder_always", False)
            after_freeze = epoch >= int(settings.get("freeze_encoder_epochs", 5))
            for name, parameter in online.encoder.named_parameters():
                physical_head_only = control and name.startswith("physical_head.")
                parameter.requires_grad_(after_freeze and (not control or physical_head_only))

    def configure_optimizer(self, model):
        online = getattr(model.backbone, "reference_attention", None)
        if not isinstance(online, (OnlineReferenceAttention, OneHotQueryAttention)):
            return super().configure_optimizer(model)
        encoder = (list(online.encoder.parameters()) if isinstance(online, OnlineReferenceAttention)
                   else list(online.query_projection.parameters()))
        encoder_ids = {id(parameter) for parameter in encoder}
        adapter = [parameter for parameter in online.parameters()
                   if id(parameter) not in encoder_ids]
        adapter_ids = {id(parameter) for parameter in adapter}
        mart = [parameter for parameter in model.parameters()
                if id(parameter) not in encoder_ids and id(parameter) not in adapter_ids]
        optimizer = torch.optim.AdamW([
            {"params": mart, "lr": 1e-4},
            {"params": adapter, "lr": 3e-4},
            {"params": encoder, "lr": 1e-5},
        ], weight_decay=float(self.model_cfg["training"].get("weight_decay", 1e-4)))
        schedule = self.model_cfg["training"]["lr_scheduler"]
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=float(schedule["factor"]),
            patience=int(schedule["patience"]),
            min_lr=[float(schedule["min_lr"]), float(schedule["min_lr"]), 1e-6],
        )
        return optimizer, scheduler

    def build_model(self, device):
        arch = dict(self.model_cfg["architecture"])
        frac = self.model_cfg.get("fractional")
        if isinstance(frac, dict):
            arch["fractional"] = frac
        apps = self.cfg["appliances"]
        return build_mart_nilm(
            arch,
            num_appliances=len(apps),
            output_length=int(self.model_cfg["windowing"].get("output_window_length", 1)),
            appliance_off_norm=appliance_off_norm_normalized(self.experiment, apps),
        ).to(device)
