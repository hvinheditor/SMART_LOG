"""Unit and integration tests TR-01 .. TR-06 for src/training."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from src.training.crnn_model import CRNN
from src.training.losses import (
    CRNNCTCLoss,
    YOLODetectionLossComposite,
    ciou_loss,
    cls_bce_loss,
    distribution_focal_loss,
)
from src.training.ocr_dataset import CharsetCodec, OCRLineDataset, ctc_collate_fn, ctc_required_length


def test_tr01_detection_losses() -> None:
    """TR-01: CIoU == 0 on identical boxes, > 0 on shifted, finite grads on composite loss."""
    box = torch.tensor([[10.0, 10.0, 50.0, 50.0]], requires_grad=True)
    target = torch.tensor([[10.0, 10.0, 50.0, 50.0]])
    assert torch.allclose(ciou_loss(box, target), torch.tensor([0.0]), atol=1e-6)

    shifted = torch.tensor([[15.0, 12.0, 55.0, 52.0]], requires_grad=True)
    loss_ciou = ciou_loss(shifted, target)
    assert loss_ciou.item() > 0.0

    logits = torch.tensor([[0.5, -0.5]], requires_grad=True)
    scores = torch.tensor([[1.0, 0.0]])
    l_bce = cls_bce_loss(logits, scores)
    assert torch.isfinite(l_bce)

    pred_dist = torch.randn(1, 4, 16, requires_grad=True)
    tgt_dist = torch.tensor([[2.3, 4.7, 1.0, 14.2]])
    l_dfl = distribution_focal_loss(pred_dist, tgt_dist, reg_max=16)
    assert torch.isfinite(l_dfl)

    comp = YOLODetectionLossComposite()
    total, parts = comp(shifted, target, logits, scores, pred_dist, tgt_dist)
    total.backward()
    assert torch.isfinite(shifted.grad).all()
    assert torch.isfinite(logits.grad).all()
    assert torch.isfinite(pred_dist.grad).all()
    assert all(k in parts for k in ("box_loss", "cls_loss", "dfl_loss"))


def test_tr02_ctc_loss_and_codec() -> None:
    """TR-02: CharsetCodec greedy decode + CRNNCTCLoss finite >= 0 with non-zero grad."""
    codec = CharsetCodec.from_file("data/datasets/ocr_dataset/charset.txt")
    assert codec.idx_to_char[0] == "<BLANK>"
    encoded = codec.encode("SKU_101")
    # Simulate greedy sequence with blanks and repeats
    s_idx = encoded[0]
    k_idx = encoded[1]
    u_idx = encoded[2]
    raw_seq = [0, s_idx, s_idx, 0, k_idx, u_idx, 0]
    assert codec.decode_greedy(raw_seq) == "SKU"

    logits = torch.randn(20, 2, codec.num_classes, requires_grad=True)
    targets = torch.tensor(encoded + encoded, dtype=torch.long)
    in_lens = torch.tensor([20, 20], dtype=torch.long)
    tgt_lens = torch.tensor([len(encoded), len(encoded)], dtype=torch.long)
    criterion = CRNNCTCLoss(blank_idx=0)
    loss = criterion(logits, targets, in_lens, tgt_lens)
    assert loss.item() >= 0.0
    loss.backward()
    assert logits.grad is not None and torch.abs(logits.grad).sum().item() > 0.0


def test_tr03_ocr_dataset_and_collate() -> None:
    """TR-03: OCRLineDataset loads real labels_train.tsv with valid T >= target_len and no NaN."""
    codec = CharsetCodec.from_file("data/datasets/ocr_dataset/charset.txt")
    ds = OCRLineDataset(
        "data/datasets/ocr_dataset/labels_train.tsv",
        "data/datasets/ocr_dataset",
        codec,
        img_height=32,
        max_width=256,
        augment=False,
    )
    assert len(ds) > 0
    loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=ctc_collate_fn)
    batch = next(iter(loader))
    imgs = batch["images"]
    assert imgs.shape == (8, 1, 32, 256)
    assert torch.isfinite(imgs).all()
    for txt in batch["texts"]:
        assert ctc_required_length(txt) <= ds.max_time_steps


def test_tr04_crnn_overfit_single_batch() -> None:
    """TR-04: Smoke-train CRNN on 1 small batch -> loss_end < loss_start."""
    torch.manual_seed(42)
    codec = CharsetCodec.from_file("data/datasets/ocr_dataset/charset.txt")
    ds = OCRLineDataset(
        "data/datasets/ocr_dataset/labels_train.tsv",
        "data/datasets/ocr_dataset",
        codec,
        img_height=32,
        max_width=256,
        augment=False,
    )
    batch = ctc_collate_fn([ds[i] for i in range(4)])
    model = CRNN(num_classes=codec.num_classes)
    criterion = CRNNCTCLoss(blank_idx=0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model.train()
    losses: list[float] = []
    for _ in range(12):
        opt.zero_grad()
        logits = model(batch["images"])
        in_lens = torch.full((4,), logits.size(0), dtype=torch.long)
        loss = criterion(logits, batch["targets"], in_lens, batch["target_lengths"])
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]


def test_tr05_crnn_checkpoint_inference() -> None:
    """TR-05: Load models/best_crnn.pt and run inference on 1 sample from labels_test.tsv."""
    ckpt_path = Path("models/best_crnn.pt")
    assert ckpt_path.exists(), "Run CRNN training first to produce models/best_crnn.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    codec = CharsetCodec(ckpt["charset"])
    model = CRNN(num_classes=int(ckpt["num_classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    ds = OCRLineDataset(
        "data/datasets/ocr_dataset/labels_test.tsv",
        "data/datasets/ocr_dataset",
        codec,
        img_height=int(ckpt.get("img_height", 32)),
        max_width=int(ckpt.get("max_width", 256)),
        augment=False,
    )
    sample = ds[0]
    with torch.no_grad():
        logits = model(sample["image"].unsqueeze(0))  # (T, 1, C)
        pred_idx = logits[:, 0, :].argmax(dim=-1)
        pred_str = codec.decode_greedy(pred_idx)
    assert isinstance(pred_str, str)


def test_tr06_outputs_and_scope_check() -> None:
    """TR-06: Verify all weight files and test_metrics.json exist with valid sources & no container/ISO6346."""
    for weight_p in (
        "models/yolo_box.pt",
        "models/yolo_box.onnx",
        "models/yolo_label.pt",
        "models/yolo_label.onnx",
        "models/best_crnn.pt",
        "models/best_crnn.onnx",
    ):
        assert Path(weight_p).exists(), f"Missing exported weight: {weight_p}"

    for m_path in (
        "logs/training/yolo_box/test_metrics.json",
        "logs/training/yolo_label/test_metrics.json",
        "logs/training/crnn_ocr/test_metrics.json",
    ):
        p = Path(m_path)
        assert p.exists(), f"Missing metrics JSON: {m_path}"
        txt = p.read_text(encoding="utf-8")
        data = json.loads(txt)
        assert "data_source" in data
        low = txt.lower()
        assert "iso6346" not in low and "iso 6346" not in low and "container" not in low
