"""Training loop with AMP, EMA, periodic full-resolution validation, and automatic resume.

Resume contract: everything needed to continue is saved to <run_dir>/last.pt after every epoch.
Re-running the same command continues from there. If the time budget is about to run out,
training saves and exits with code EXIT_RESUME so the Slurm script can resubmit itself.
"""

import copy
import csv
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from .data import FullImages, TrainCrops, read_train_csv
from .infer import predict_prob
from .losses import build_loss
from .metric import scores_at_thresholds
from .models import build_model, count_params

EXIT_RESUME = 3
THRESHOLDS = [round(t, 2) for t in np.arange(0.20, 0.651, 0.05)]


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _amp_dtype(device):
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


@torch.no_grad()
def _ema_update(ema, model, decay):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p.detach(), 1 - decay)
    for e, b in zip(ema.buffers(), model.buffers()):
        e.copy_(b)


def compact_state(state):
    """State dict for best.pth: fp16 where it is safe, fp32 where values exceed the fp16 range
    (|x| > 65,504 becomes inf). ConvNeXt-L's decoder BatchNorm running_var overflowed in E011,
    which zeroed 210 channels at inference and dropped the score from 0.979 to 0.54."""
    out = {}
    for k, v in state.items():
        if v.is_floating_point() and torch.isfinite(v).all() and v.abs().max() < 6e4:
            out[k] = v.half()
        else:
            out[k] = v.float() if v.is_floating_point() else v
    return out


def _first(batch):
    return batch[0]


@torch.no_grad()
def validate(model, val_df, image_dir, device, cfg, amp_dtype):
    """Full-resolution sliding-window validation. Returns summary dict and per-image score table."""
    model.eval()
    vcfg = cfg["val"]
    dl = DataLoader(FullImages(val_df, image_dir, aux_dir=aux_dir(cfg)), batch_size=1, shuffle=False,
                    num_workers=cfg["data"]["num_workers"], collate_fn=_first)
    ious, recalls, ids = [], [], []
    for x, m, image_id in dl:
        prob = predict_prob(model, x[None].to(device, non_blocking=True), tile=vcfg["tile"],
                            overlap=vcfg["overlap"], batch_size=vcfg["batch_size"],
                            hflip_tta=vcfg.get("hflip_tta", False), amp_dtype=amp_dtype)
        i, r = scores_at_thresholds(prob, m.to(device), THRESHOLDS)
        ious.append(i); recalls.append(r); ids.append(image_id)
    ious, recalls = np.array(ious), np.array(recalls)
    scores = 0.7 * ious.mean(0) + 0.3 * recalls.mean(0)
    best = int(scores.argmax())
    i05 = THRESHOLDS.index(0.5)
    per_image = pd.DataFrame({"ID": ids, "iou": ious[:, best], "recall": recalls[:, best]})
    summary = {
        "score@0.5": float(scores[i05]), "miou@0.5": float(ious[:, i05].mean()),
        "best_thr": THRESHOLDS[best], "score@best": float(scores[best]),
        "miou@best": float(ious[:, best].mean()), "mrecall@best": float(recalls[:, best].mean()),
    }
    return summary, per_image


def aux_dir(cfg):
    """Folder of cached JPEG-trace maps when the config uses them (E015), else None."""
    return cfg["data"].get("aux_dir", "outputs/aux_jpeg") if cfg["data"].get("aux") else None


def train(cfg, fold, run_dir, time_budget_min=None):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    amp_dtype = _amp_dtype(device)

    seed = cfg["train"]["seed"] + fold
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    data_dir = Path(cfg["data"]["data_dir"])
    image_dir = data_dir / "train" / "images"
    df = read_train_csv(data_dir)
    folds = pd.read_csv(cfg["data"]["folds_csv"], dtype={"ID": str})
    df = df.merge(folds[["ID", "fold"]], on="ID", how="inner")
    tr_df, va_df = df[df.fold != fold], df[df.fold == fold]
    if cfg["train"].get("train_limit"):
        tr_df = tr_df.iloc[: cfg["train"]["train_limit"]]
    if cfg["val"].get("limit"):
        va_df = va_df.iloc[: cfg["val"]["limit"]]

    tcfg, dcfg = cfg["train"], cfg["data"]
    n_pseudo = 0
    if dcfg.get("pseudo_csv"):
        # Pseudo-labelled public test images (E008): added to training only, never to validation.
        ps = pd.read_csv(dcfg["pseudo_csv"], dtype={"ID": str, "annotation": str})
        ps = ps[["ID", "annotation", "height", "width"]].assign(image_dir=str(data_dir / "test" / "images"))
        ps = pd.concat([ps] * int(dcfg.get("pseudo_repeat", 1)), ignore_index=True)
        n_pseudo = len(ps)
        tr_df = pd.concat([tr_df.assign(image_dir=str(image_dir)), ps], ignore_index=True)
    if aux_dir(cfg):
        # E015: JPEG-trace maps for every training, pseudo-label and validation image, computed once
        from .jpegtrace import ensure_aux
        has_dir = "image_dir" in tr_df.columns
        rows = [(r.ID, Path(r.image_dir) if has_dir and isinstance(r.image_dir, str) else image_dir)
                for r in tr_df.itertuples()] + [(r.ID, image_dir) for r in va_df.itertuples()]
        ensure_aux(rows, aux_dir(cfg), workers=dcfg["num_workers"])
    train_ds = TrainCrops(tr_df, image_dir, dcfg["crop_size"], dcfg["pos_crop_prob"],
                          scale_range=dcfg.get("scale_range"), color_jitter=dcfg.get("color_jitter", 0.0),
                          aux_dir=aux_dir(cfg), aux_dropout=dcfg.get("aux_dropout", 0.0))
    nw = dcfg["num_workers"]
    train_dl = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True, drop_last=True,
                          num_workers=nw, pin_memory=device.type == "cuda",
                          persistent_workers=nw > 0)

    model = build_model(cfg["model"]).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    total_p, trainable_p = count_params(model)

    # The new high-pass weights (E013) start at zero: give them the full decoder learning rate,
    # not the 5x smaller pretrained-encoder rate, so they can grow.
    is_enc = lambda n: (n.startswith("encoder.") and "highpass_weight" not in n  # noqa: E731
                        and "extra_weight" not in n)
    enc = [p for n, p in model.named_parameters() if is_enc(n)]
    rest = [p for n, p in model.named_parameters() if not is_enc(n)]
    lr = tcfg["lr"]
    opt = torch.optim.AdamW([
        {"params": enc, "lr": lr * tcfg.get("encoder_lr_mult", 1.0)},
        {"params": rest, "lr": lr},
    ], weight_decay=tcfg["weight_decay"])

    accum = tcfg.get("grad_accum", 1)
    steps_per_epoch = len(train_dl) // accum
    total_steps = max(1, tcfg["epochs"] * steps_per_epoch)
    warmup = max(1, int(total_steps * tcfg["warmup_frac"]))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total_steps - warmup))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    loss_fn = build_loss(cfg["loss"])

    start_epoch, best_score, global_step = 0, -1.0, 0
    ckpt_path = run_dir / "last.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # RNG state must stay on CPU
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_score, global_step = ck["epoch"] + 1, ck["best_score"], ck["global_step"]
        torch.set_rng_state(ck["rng_cpu"]); np.random.set_state(ck["rng_np"])
        print(f"Resumed from epoch {ck['epoch']} (best {best_score:.5f})", flush=True)
    else:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        meta = {"fold": fold, "git_commit": _git_commit(), "params_total": total_p,
                "params_trainable": trainable_p, "n_train": len(tr_df), "n_pseudo": n_pseudo,
                "n_val": len(va_df)}
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"device={device} amp={amp_dtype} train={len(tr_df)} (pseudo={n_pseudo}) val={len(va_df)} "
          f"steps/epoch={steps_per_epoch} params={total_p/1e6:.1f}M", flush=True)

    metrics_path = run_dir / "metrics.csv"
    last_train_time, last_val_time = None, None
    val_every = cfg["val"]["every"]

    # fold < 0 (E-final): every labelled photo trains, nothing is held out. No validation: the weights of
    # the last epoch are kept (E014-E018: last epoch within 0.0004 of the best) with val.final_threshold.
    all_data = va_df.empty
    for epoch in range(start_epoch, tcfg["epochs"]):
        is_val_epoch = not all_data and ((epoch + 1) % val_every == 0 or epoch == tcfg["epochs"] - 1)
        if time_budget_min and last_train_time is not None:
            # Before the first validation of this job, assume it takes as long as a training epoch
            # (B5: 480 s val vs 520 s train); assuming 0 lets a slow validation overrun the Slurm limit.
            val_estimate = last_val_time if last_val_time is not None else last_train_time
            need = last_train_time + (val_estimate if is_val_epoch else 0) + 60
            if (time.time() - t_start) + need > time_budget_min * 60:
                print(f"Time budget reached before epoch {epoch}; exiting for resume.", flush=True)
                return EXIT_RESUME

        model.train()
        t0 = time.time()
        running, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for it, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x)
            loss = loss_fn(logits, y) / accum
            scaler.scale(loss).backward()
            if (it + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                global_step += 1
                decay = min(tcfg["ema_decay"], (1 + global_step) / (10 + global_step))
                _ema_update(ema, model, decay)
            running += loss.item() * accum; n += 1
            if tcfg.get("max_steps_per_epoch") and it + 1 >= tcfg["max_steps_per_epoch"]:
                break
        last_train_time = time.time() - t0
        row = {"epoch": epoch, "train_loss": running / max(1, n), "lr": sched.get_last_lr()[-1],
               "train_sec": round(last_train_time, 1)}

        if is_val_epoch:
            t1 = time.time()
            summary, per_image = validate(ema, va_df, image_dir, device, cfg, amp_dtype)
            last_val_time = time.time() - t1
            row.update(summary); row["val_sec"] = round(last_val_time, 1)
            if summary["score@best"] > best_score:
                best_score = summary["score@best"]
                torch.save(compact_state(ema.state_dict()), run_dir / "best.pth")
                per_image.to_csv(run_dir / "best_val_per_image.csv", index=False)
                (run_dir / "best.json").write_text(json.dumps({"epoch": epoch, **summary}, indent=2))
        if all_data and epoch == tcfg["epochs"] - 1:
            torch.save(compact_state(ema.state_dict()), run_dir / "best.pth")
            (run_dir / "best.json").write_text(json.dumps(
                {"epoch": epoch, "best_thr": cfg["val"]["final_threshold"], "score@best": None,
                 "note": "trained on all labelled photos: last epoch, fixed threshold, no validation"},
                indent=2))

        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "best_score": best_score, "global_step": global_step,
                    "rng_cpu": torch.get_rng_state(), "rng_np": np.random.get_state()},
                   run_dir / "last.tmp")
        (run_dir / "last.tmp").replace(ckpt_path)

        write_header = not metrics_path.exists()
        with open(metrics_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
            w.writerow(row)
        print(json.dumps(row), flush=True)

    (run_dir / "DONE").write_text(f"best_score={best_score:.5f}\n")
    _append_experiment_log(run_dir, cfg, fold, best_score)
    return 0


def _append_experiment_log(run_dir, cfg, fold, best_score):
    log = run_dir.parent / "experiment_log.csv"
    best = json.loads((run_dir / "best.json").read_text()) if (run_dir / "best.json").exists() else {}
    row = {"run": run_dir.name, "fold": fold, "arch": cfg["model"]["arch"],
           "encoder": cfg["model"].get("encoder"), "crop": cfg["data"]["crop_size"],
           "epochs": cfg["train"]["epochs"], "best_score": round(best_score, 5),
           "best_thr": best.get("best_thr"), "miou": best.get("miou@best"),
           "mrecall": best.get("mrecall@best"), "git": _git_commit()}
    header = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if header:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    sys.exit("Use scripts/train.py")
