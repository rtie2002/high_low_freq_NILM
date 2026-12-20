"""E11-A. Change only the training references at validation, never the output labels."""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from e07_gate import MARTNILMAdapter, PredictionBundle, apply_state_calibration, load_yaml
from model.MARTNILM import LocalReferenceAttention

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage1 import training
from stage1.evaluate_embeddings import select_references


def digest(tensor):
    return hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()


def replacement_tokens(attn, selected, bank, checkpoint):
    """Regenerate waveform AND physical inputs using the original training statistics."""
    if hasattr(attn, "encoder"):
        # Capture the actual online key inputs, including the tuned encoder.
        for names, group in zip(attn.event_names, selected):
            for name, event in zip(names, group):
                raw = torch.tensor(event.power_watts, device=attn.power_offset.device)
                setattr(attn, name, (raw - attn.power_offset) / attn.power_scale)
                setattr(attn, name + "_physical", attn._physical_bins(raw, min(len(raw), 16)))
                if attn.physical_weight:
                    targets = training.physical_targets([raw.cpu()], {"offset": 0., "scale": 1.})
                    target = (targets[0] - bank["descriptor_mean"]) / bank["descriptor_std"]
                    setattr(attn, name + "_target", target.to(raw.device))
        return capture(attn)

    # E02 stores frozen tokens only. Follow build_e02_token_bank without refitting stats.
    encoder = training.ApplianceReferenceEncoder(
        use_batch_norm=checkpoint["use_batch_norm"], temporal_pooling=checkpoint["temporal_pooling"])
    encoder.load_state_dict(checkpoint["model_state_dict"])
    encoder.eval()
    stats = checkpoint["normalization"]
    result = []
    for group in selected:
        parts = []
        for event in group:
            raw = torch.tensor(event.power_watts)
            x = (raw - stats["offset"]) / stats["scale"]
            local = encoder.features(x[None, None])[0]
            n = min(len(raw), 16)
            physical = torch.stack((
                F.adaptive_avg_pool1d(raw[None], n)[0],
                torch.stack([chunk.std(unbiased=False) for chunk in torch.tensor_split(raw, n)]),
                F.adaptive_max_pool1d(raw[None], n)[0],
                torch.full((n,), len(raw) * 8.0)), dim=1)
            physical = (physical - bank["physical_mean"]) / bank["physical_std"]
            parts.append(torch.cat((F.adaptive_avg_pool1d(local, n).T, physical), dim=1))
        result.append(torch.cat(parts).to(attn.key.weight.device))
    return result


def capture(attn):
    # References are independent of mains. Read the five matrices before K projection.
    groups = []
    hook = attn.key.register_forward_pre_hook(lambda m, x: groups.append(x[0]))
    attn([attn.query.weight.new_zeros(1, attn.query.in_features, 1)] * 5)
    hook.remove()
    return groups


def controls(original, other):
    # No padding. Retain evenly spaced tokens across each four-event sequence.
    n = min(map(len, original + other))
    def match(groups):
        return [x[torch.linspace(0, len(x)-1, n, device=x.device).round().long()] for x in groups]

    fixed = match(original)
    yield "native", original
    yield "correct", fixed
    for shift in range(1, 5):
        yield f"shift{shift}", fixed[shift:] + fixed[:shift]
    yield "same", match(other)
    pool = torch.cat(original)
    rng = torch.Generator(device=pool.device).manual_seed(2026)
    yield "random", [pool.mean(0) + pool.std(0, unbiased=False) *
                     torch.randn(x.shape, generator=rng, device=x.device) for x in fixed]
    yield "bypass", []


@torch.no_grad()
def run(parent, data, out):
    started = time.time()
    run_dir = ROOT / "results" / ("protocol_20261215_" + parent) / "stage2"
    out.mkdir(parents=True, exist_ok=False)
    cfg = load_yaml(run_dir / "config_merged.yaml")
    adapter = MARTNILMAdapter(cfg, data_root=str(data.resolve()))
    calibration = load_yaml(run_dir / "state_calibration.json")
    saved = PredictionBundle.load(run_dir / "validation_predictions.npz")
    model = adapter.build_model(torch.device("cuda"))
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    attn = model.backbone.reference_attention
    original = capture(attn)
    params = cfg["model"]["architecture"]["reference_attention"]
    bank_path = Path(params.get("token_bank_path") or run_dir.parent / "token_bank.pt")
    bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    stage1_path = Path(params.get("online_stage1_checkpoint") or bank["stage1_checkpoint"])
    ck = torch.load(stage1_path, map_location="cpu", weights_only=True)
    assert training.reference_manifest_hash(training.REFERENCE_ROOT) == bank["manifest_sha256"] == ck["reference_manifest_sha256"]
    houses = set(map(tuple, ck["train_houses"]))
    assert houses == training.STAGE1_TRAIN_HOUSES
    events = {e.event_id: e for e in training.load_reference_events(training.REFERENCE_ROOT) if e.house in houses}
    ids = bank["event_ids"]
    source = [[events.pop(j) for j in group] for group in ids]
    for x, y in zip(original, replacement_tokens(attn, source, bank, ck)):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-5)
    other = select_references(list(events.values()), 4, 2027)
    assert all(len(group) == 4 for group in other)
    inputs = list(adapter.build_dataloader("validation"))
    manifest = dict(parent=str(run_dir), epoch=ckpt.get("epoch"), device=torch.cuda.get_device_name(),
                    start=started, parameters=sum(p.numel() for p in model.parameters()),
                    validation_windows=sum(len(x) for x, _, _ in inputs),
                    event_ids=ids, other_ids=[[e.event_id for e in g] for g in other],
                    other_houses=[[e.house for e in g] for g in other], houses=bank["event_houses"],
                    manifest_hash=bank["manifest_sha256"], mask="all tokens valid, no padding, plus original null slot",
                    sha256={}, interventions={})
    for file in [run_dir / name for name in ("config_merged.yaml", "best.pt", "state_calibration.json",
                                               "validation_predictions.npz")] + [
            bank_path, stage1_path, data / cfg["experiment"]["csv"]["validation_file"]]:
        manifest["sha256"][str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
    for name in ["config_merged.yaml", "state_calibration.json"]:
        shutil.copyfile(run_dir / name, out / name)

    if getattr(model.backbone, "shared_query_head", False):
        # Permuting the whole computation and undoing it should preserve E05 output.
        x = inputs[0][0].cuda()
        base = model(x)
        model.backbone.query_permutation_override = [1, 2, 3, 4, 0]
        perm = model(x)
        model.backbone.query_permutation_override = None
        manifest["equivariance_max_abs_z_logits"] = [(u-v).abs().max().item() for u,v in zip(base, perm)]
    alternative = replacement_tokens(attn, other, bank, ck)
    for name, tokens in controls(original, alternative):
        # After encoding once, use exactly the original attention with the intervention.
        def inject(features, permutation=None):
            return LocalReferenceAttention.forward(attn, features, tokens, permutation) if tokens else features

        attn.forward = inject
        seen = []
        hook = attn.key.register_forward_pre_hook(lambda m, x: seen.append(x[0]))
        power, scores, truth, states, indices = [], [], [], [], []
        offset = 0
        for x, y, s in inputs:
            u, logits = model(x.cuda())
            if offset == 0:
                hook.remove()
                assert list(map(digest, seen)) == list(map(digest, tokens))
            power.append(u.cpu().numpy())
            scores.append(logits.sigmoid().cpu().numpy())
            truth.append(y.numpy())
            states.append(s.numpy())
            indices.append(np.arange(offset, offset + len(x)))
            offset += len(x)
        bundle = adapter.finalize_prediction_bundle(
            split="validation", sample_indices=indices, pred_power_batches=power,
            pred_state_batches=scores, true_power_batches=truth, true_state_batches=states)
        final = apply_state_calibration(bundle, calibration)
        if name == "native":
            for field in ["csv_timesteps", "segment_ids", "appliances", "y_true_on", "y_true_watts",
                          "y_pred_on", "y_pred_state_prob", "y_pred_watts"]:
                np.testing.assert_array_equal(getattr(final, field), getattr(saved, field))
        final.save(out / (name + ".npz"))
        manifest["interventions"][name] = [dict(shape=list(t.shape), sha256=digest(t)) for t in seen]
        manifest.update(elapsed_s=time.time()-started, peak_bytes=torch.cuda.max_memory_allocated())
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(parent, name, [len(t) for t in seen], round(time.time()-started, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.parent, args.data_path, args.out)
