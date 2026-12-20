"""E07 validation only. Capture raw power before the original gate in one pass."""
import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load_yaml
from data.common import PredictionBundle
from evaluation.metrics import apply_power_postprocess_pair, evaluate_bundle, resolve_power_postprocess
from evaluation.plots import save_paper_metrics_figure, plt
from evaluation.state_postprocess import apply_state_calibration
from model.MARTNILM import MARTNILMAdapter
from runner import _configure_cuda


@torch.no_grad()
def predict(adapter, checkpoint, out):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = adapter.build_model(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    net = model.backbone
    heads = [net.shared_head] if getattr(net, "shared_query_head", False) else net.appliance_heads
    # E05 calls one shared head five times in canonical order in eval mode.
    current = []
    for head in heads:
        assert head.gate_mode == "soft"
        head.power_head.register_forward_hook(lambda m, x, y: current.append(y))
    raw, soft, scores, targets, states, ids = [], [], [], [], [], []
    offset = 0
    for x, y, s in adapter.build_dataloader("validation"):
        current.clear()
        power, logits = model(x.to(device))
        raw.append(torch.cat(current, dim=1).transpose(1, 2).cpu().numpy())
        soft.append(power.cpu().numpy())
        scores.append(logits.sigmoid().cpu().numpy())
        targets.append(y.numpy())
        states.append(s.numpy())
        ids.append(np.arange(offset, offset + len(x)))
        offset += len(x)
    np.savez_compressed(out / "windows.npz", raw_z=np.concatenate(raw),
                        soft_z=np.concatenate(soft), score=np.concatenate(scores))

    def reconstruct(values):
        return adapter.finalize_prediction_bundle(
            split="validation", sample_indices=ids, pred_power_batches=values,
            pred_state_batches=scores, true_power_batches=targets, true_state_batches=states)

    return reconstruct(raw), reconstruct(soft), ckpt.get("epoch")


def ratio(x, y):
    return float(x / y) if y else np.nan


def diagnostics(bundle, rows, post, label):
    true, pred = apply_power_postprocess_pair(bundle.y_true_watts, bundle.y_pred_watts, post)
    for i, app in enumerate(bundle.appliances):
        valid = (rows["aggregate_observed"].to_numpy() == 1) & (rows[app + "_observed"].to_numpy() == 1)
        for group, select in [("all", valid), ("low", valid & (rows["aggregate"].to_numpy() < 500)),
                              ("high", valid & (rows["aggregate"].to_numpy() >= 500))]:
            on = select & (bundle.y_true_on[:, i] == 1)
            off = select & ~on
            tp = on & (bundle.y_pred_on[:, i] == 1)
            fn = on & ~tp
            err = np.abs(true[:, i] - pred[:, i])
            yield dict(readout=label, appliance=app, group=group, on=on.sum(), off=off.sum(),
                       missed=fn.sum(), fnr=ratio(fn.sum(), on.sum()),
                       negative=ratio((bundle.y_pred_watts[select, i] < 0).sum(), select.sum()),
                       tp_mae=ratio(err[tp].sum(), tp.sum()),
                       tp_amp=ratio(pred[tp, i].sum(), true[tp, i].sum()),
                       missed_energy=ratio(true[fn, i].sum(), true[on, i].sum()),
                       on_mae=ratio(err[on].sum(), on.sum()), off_mae=ratio(err[off].sum(), off.sum()))


def waveform(rows, bundle, powers, cal, out):
    # Identical time slices across models. Use the registered REFIT fridge event.
    for i, app in enumerate(bundle.appliances):
        active = bundle.y_true_on[:, i] == 1
        for kind, mask in [("on", active), ("off", ~active),
                           ("high", active & (rows["aggregate"].to_numpy() >= 500)),
                           ("overlap", active & (bundle.y_true_on.sum(axis=1) > 1))]:
            if not mask.any():
                continue
            idx = np.flatnonzero(mask)[0]
            if kind == "on" and app == "fridge" and 654078 in rows.index:
                idx = rows.index.get_loc(654078)
            span = np.flatnonzero(bundle.segment_ids == bundle.segment_ids[idx])
            a, b = max(span[0], idx - 80), min(span[-1] + 1, idx + 540)
            sl = slice(a, b)
            t = rows.index[sl]
            fig, axes = plt.subplots(3, 1, figsize=(10, 5.5), sharex=True, layout="constrained")
            axes[0].plot(t, rows["aggregate"].iloc[sl], color="0.35")
            axes[0].set_title(f"{out.name} | {app} | {kind} | validation")
            axes[0].set_ylabel("Mains (W)")
            axes[1].plot(t, bundle.y_true_watts[sl, i], color="black", lw=2, label="True")
            for k, v in powers.items():
                axes[1].plot(t, v[sl, i], label=k, lw=1.2)
            axes[1].set_ylabel("Power (W)")
            axes[2].plot(t, bundle.y_pred_state_prob[sl, i], label="Score")
            axes[2].axhline(cal["thresholds"][app], ls=":", color="gray", label="Threshold")
            axes[2].step(t, bundle.y_true_on[sl, i], label="True state")
            axes[2].step(t, bundle.y_pred_on[sl, i], label="Predicted state", ls="--")
            axes[2].set_xlabel("Validation CSV row (8 s per step)")
            for ax in axes[1:]:
                ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
            for ext in ["png", "pdf"]:
                fig.savefig(out / f"{app}_{kind}.{ext}", dpi=300)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--training-cuda", action="store_true")
    args = parser.parse_args()
    run, out = args.run, args.output
    out.mkdir(parents=True, exist_ok=False)
    cfg = load_yaml(run / "config_merged.yaml")
    if args.training_cuda:
        _configure_cuda(cfg["model"]["training"])
    adapter = MARTNILMAdapter(cfg, data_root=str(args.data_path.resolve()))
    cal = load_yaml(run / "state_calibration.json")
    saved = PredictionBundle.load(run / "validation_predictions.npz")
    raw, soft, epoch = predict(adapter, run / "best.pt", out)
    for key in ["csv_timesteps", "segment_ids", "y_true_on", "y_true_watts", "appliances"]:
        np.testing.assert_array_equal(getattr(soft, key), getattr(saved, key))
    np.testing.assert_array_equal(apply_state_calibration(saved, cal).y_pred_on, saved.y_pred_on)
    final = apply_state_calibration(soft, cal)
    mask = final.y_pred_on
    paths = [run / f for f in ["best.pt", "config_merged.yaml", "state_calibration.json", "validation_predictions.npz"]]
    csv = args.data_path / cfg["experiment"]["csv"]["validation_file"]
    rows = pd.read_csv(csv).iloc[soft.csv_timesteps]
    assert not rows.duplicated(["dataset", "house", "sequence_id", "unix_time"]).any()
    check = dict(training_cuda=args.training_cuda, epoch=epoch, run=str(run), calibration=cal, device=torch.cuda.get_device_name(),
                 state_changes=int(np.sum(mask != saved.y_pred_on)),
                 replay_diff_w=float(np.abs(final.y_pred_watts - saved.y_pred_watts).mean()),
                 sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths + [csv]})
    print(run, check["state_changes"], check["replay_diff_w"], flush=True)
    (out / "manifest.json").write_text(json.dumps(check, indent=2))
    powers = {"D original": final.y_pred_watts, "A raw": raw.y_pred_watts,
              "B soft": soft.y_pred_watts, "C hard": raw.y_pred_watts * mask}
    np.savez_compressed(out / "timeline.npz", **powers, mask=mask, score=soft.y_pred_state_prob,
                        times=soft.csv_timesteps, true=soft.y_true_watts, state=soft.y_true_on)
    post = resolve_power_postprocess(cfg["experiment"], saved.appliances, cfg["model"])
    tables, details, paper = [], [], []
    houses = rows.dataset.astype(str) + "_" + rows.house.astype(str)
    groups = {"mixed": np.ones(len(rows), dtype=bool)}
    groups.update({k: (houses == k).to_numpy() for k in sorted(houses.unique(), reverse=True)})
    for house, select in groups.items():
        fields = ("y_true_watts", "y_true_on", "y_pred_on", "y_pred_state_prob", "csv_timesteps", "segment_ids")
        sub = replace(final, **{k: getattr(final, k)[select] for k in fields})
        if args.plots and house != "mixed":
            folder = out / house
            folder.mkdir()
            waveform(rows[select], sub, {k: v[select] for k, v in powers.items()}, cal, folder)
        for name, values in powers.items():
            sub = replace(sub, y_pred_watts=values[select])
            metrics = evaluate_bundle(sub, power_postprocess=post, state_label_source="csv",
                                      sample_seconds=8, event_tolerance_seconds=16)
            tables.append(metrics.assign(house=house, readout=name))
            details.extend(dict(house=house, **row) for row in diagnostics(sub, rows[select], post, name))
            if house == "mixed":
                print(name, metrics.iloc[-1][["mae", "on_mae", "off_mae"]].to_dict(), flush=True)
    all_metrics = pd.concat(tables, ignore_index=True)
    all_metrics.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(details).to_csv(out / "diagnostics.csv", index=False)
    for name in powers:
        paper.append((name, *[all_metrics[(all_metrics.house == h) & (all_metrics.readout == name)]
                              for h in list(groups)[1:]]))
    save_paper_metrics_figure(paper, out / "validation.png")


if __name__ == "__main__":
    main()
