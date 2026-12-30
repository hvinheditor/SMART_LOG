"""Train CRNN + CTC Loss on ocr_dataset with CER, Exact Accuracy, and per-source breakdown."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.training.crnn_model import CRNN, count_parameters
from src.training.losses import CRNNCTCLoss
from src.training.ocr_dataset import CharsetCodec, OCRLineDataset, ctc_collate_fn
from src.training.plot_training import plot_crnn_curves, plot_ocr_pred_vs_gt


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def train_one_epoch(
    model: CRNN,
    loader: DataLoader,
    criterion: CRNNCTCLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    grad_clip_norm: float = 5.0,
) -> float:
    model.train()
    total_loss = 0.0
    steps = 0
    use_amp = scaler is not None and device.type == "cuda"

    for batch in loader:
        images = batch["images"].to(device)
        targets = batch["targets"].to(device)
        target_lengths = batch["target_lengths"].to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)  # (T, B, C)
            input_lengths = torch.full((logits.size(1),), logits.size(0), dtype=torch.long, device=device)
            loss = criterion(logits, targets, input_lengths, target_lengths)

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        total_loss += float(loss.item())
        steps += 1
    return total_loss / max(1, steps)


@torch.no_grad()
def validate_one_epoch(
    model: CRNN,
    loader: DataLoader,
    criterion: CRNNCTCLoss,
    codec: CharsetCodec,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    steps = 0
    total_chars = 0
    total_edits = 0
    exact_matches = 0
    total_samples = 0

    by_source: dict[str, dict[str, int]] = defaultdict(lambda: {"chars": 0, "edits": 0, "exact": 0, "n": 0})
    pred_samples: list[dict[str, str]] = []

    for batch in loader:
        images = batch["images"].to(device)
        targets = batch["targets"].to(device)
        target_lengths = batch["target_lengths"].to(device)

        logits = model(images)
        input_lengths = torch.full((logits.size(1),), logits.size(0), dtype=torch.long, device=device)
        loss = criterion(logits, targets, input_lengths, target_lengths)
        total_loss += float(loss.item())
        steps += 1

        preds_idx = logits.argmax(dim=-1).permute(1, 0)  # (B, T)
        for idx_row, gt_text, src, pth in zip(preds_idx, batch["texts"], batch["sources"], batch["paths"]):
            pred_text = codec.decode_greedy(idx_row)
            ed = _levenshtein(gt_text, pred_text)
            is_exact = int(gt_text == pred_text)

            total_chars += max(1, len(gt_text))
            total_edits += ed
            exact_matches += is_exact
            total_samples += 1

            by_source[src]["chars"] += max(1, len(gt_text))
            by_source[src]["edits"] += ed
            by_source[src]["exact"] += is_exact
            by_source[src]["n"] += 1

            if len(pred_samples) < 12:
                pred_samples.append({"path": pth, "gt": gt_text, "pred": pred_text, "source": src})

    cer = (total_edits / max(1, total_chars)) * 100.0
    acc = (exact_matches / max(1, total_samples)) * 100.0
    source_breakdown = {
        src: {
            "count": st["n"],
            "cer_pct": round((st["edits"] / max(1, st["chars"])) * 100.0, 2),
            "exact_acc_pct": round((st["exact"] / max(1, st["n"])) * 100.0, 2),
        }
        for src, st in by_source.items()
    }
    return {
        "loss": total_loss / max(1, steps),
        "cer": cer,
        "acc": acc,
        "source_breakdown": source_breakdown,
        "pred_samples": pred_samples,
    }


def train_crnn(
    config_path: str | Path,
    smoke: bool | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    use_smoke = (not has_cuda) if smoke is None else smoke

    ep = epochs if epochs is not None else int(cfg["smoke_epochs"] if use_smoke else cfg["epochs"])
    bs = batch_size if batch_size is not None else int(cfg["batch_size"] if has_cuda else cfg.get("cpu_batch_size", 16))

    codec = CharsetCodec.from_file(cfg["charset_path"])
    img_h = int(cfg.get("img_height", 32))
    max_w = int(cfg.get("max_width", 256))
    ds_dir = cfg["dataset_dir"]

    train_ds = OCRLineDataset(cfg["train_tsv"], ds_dir, codec, img_h, max_w, augment=True, seed=seed)
    val_ds = OCRLineDataset(cfg["val_tsv"], ds_dir, codec, img_h, max_w, augment=False, seed=seed)
    test_ds = OCRLineDataset(cfg["test_tsv"], ds_dir, codec, img_h, max_w, augment=False, seed=seed)

    num_workers = int(cfg.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=num_workers, collate_fn=ctc_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=num_workers, collate_fn=ctc_collate_fn)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=num_workers, collate_fn=ctc_collate_fn)

    model = CRNN(num_classes=codec.num_classes).to(device)
    param_count = count_parameters(model)
    criterion = CRNNCTCLoss(blank_idx=0)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 0.001)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, ep))
    scaler = torch.amp.GradScaler("cuda") if has_cuda else None

    log_dir = Path(cfg["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    export_pt = Path(cfg["export_pt"])
    export_pt.parent.mkdir(parents=True, exist_ok=True)

    best_cer = float("inf")
    best_val_loss = float("inf")
    patience = int(cfg.get("patience", 10))
    no_improve = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, ep + 1):
        tr_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, float(cfg.get("grad_clip_norm", 5.0))
        )
        val_res = validate_one_epoch(model, val_loader, criterion, codec, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(val_res["loss"], 5),
            "val_cer": round(val_res["cer"], 3),
            "val_acc": round(val_res["acc"], 3),
        }
        history.append(row)
        print(
            f"[CRNN] Epoch {epoch}/{ep} | train_loss={row['train_loss']:.4f} | "
            f"val_loss={row['val_loss']:.4f} | val_cer={row['val_cer']:.2f}% | val_acc={row['val_acc']:.2f}%"
        )

        if (val_res["cer"] < best_cer) or (val_res["cer"] == best_cer and val_res["loss"] < best_val_loss):
            best_cer = val_res["cer"]
            best_val_loss = val_res["loss"]
            no_improve = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "num_classes": codec.num_classes,
                    "charset": codec.idx_to_char,
                    "img_height": img_h,
                    "max_width": max_w,
                    "best_val_cer": best_cer,
                    "best_val_loss": best_val_loss,
                },
                export_pt,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[CRNN] Early stopping at epoch {epoch}")
                break

    csv_path = log_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_cer", "val_acc"])
        writer.writeheader()
        writer.writerows(history)

    # Load best checkpoint and evaluate once on Test
    ckpt = torch.load(export_pt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_res = validate_one_epoch(model, test_loader, criterion, codec, device)

    payload = {
        "model": "CRNN",
        "num_classes": codec.num_classes,
        "parameters": param_count,
        "img_height": img_h,
        "max_width": max_w,
        "time_steps_T": (max_w // 4) - 1,
        "device": device.type,
        "epochs_run": len(history),
        "data_source": "public (hf_sroie_text_rec) + synthetic (synthetic_sku) — domain note: receipt text + SKU codes",
        "filtered_too_long": {
            "train": train_ds.filtered_too_long,
            "val": val_ds.filtered_too_long,
            "test": test_ds.filtered_too_long,
        },
        "best_val": {
            "cer_pct": round(best_cer, 3),
            "ctc_loss": round(best_val_loss, 5),
        },
        "test": {
            "ctc_loss": round(test_res["loss"], 5),
            "cer_pct": round(test_res["cer"], 3),
            "exact_acc_pct": round(test_res["acc"], 3),
            "by_source": test_res["source_breakdown"],
        },
        "weights_path": str(export_pt),
    }
    (log_dir / "test_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_crnn_curves(csv_path, log_dir / "loss_curves.png")
    plot_ocr_pred_vs_gt(test_res["pred_samples"], log_dir / "pred_vs_gt.jpg")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Train CRNN OCR model")
    parser.add_argument("--config", default="configs/train_crnn.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    smoke_flag = True if args.smoke else (False if args.full else None)
    res = train_crnn(args.config, smoke=smoke_flag, epochs=args.epochs, batch_size=args.batch_size)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
