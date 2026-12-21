"""Training pipeline for Objective 1: PlantWild domain pretraining, PlantDoc fine-tuning, and Joint training.

Examples:
    # 1) Baseline / EfficientNet-B4 on Clean PlantDoc
    python -m src.vision.train --mode plantdoc_finetune --arch efficientnet_b4 --data-dir /content/data --manifest-dir manifests --out-dir artifacts/vision/effnet_b4_clean

    # 2) Stage-1 Domain-Adaptive Pretraining on PlantWild (89 classes)
    python -m src.vision.train --mode plantwild_pretrain --arch convnext_tiny --data-dir /content/data --manifest-dir manifests --out-dir artifacts/vision/convnext_plantwild_stage1

    # 3) Stage-2 Fine-tuning on Clean PlantDoc from PlantWild Stage-1 checkpoint
    python -m src.vision.train --mode plantdoc_finetune --arch convnext_tiny --init-checkpoint artifacts/vision/convnext_plantwild_stage1/best_model.pth --data-dir /content/data --manifest-dir manifests --out-dir artifacts/vision/convnext_plantwild_to_plantdoc

    # 4) Joint Fine-Tuning (Clean PlantDoc + Clean Matched-27 PlantWild) + Pure PlantDoc Polish
    python -m src.vision.train --mode joint_finetune --arch convnext_tiny --init-checkpoint artifacts/vision/convnext_plantwild_stage1/best_model.pth --data-dir /content/data --manifest-dir manifests --out-dir artifacts/vision/convnext_joint_plantdoc
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .calibrate import fit_temperature
from .constants import PLANTDOC_CLASSES
from .dataset import (
    ManifestImageDataset,
    build_transforms,
    load_plantdoc_samples,
    load_plantwild_samples,
    make_balanced_sampler,
    mixup_or_cutmix_batch,
    split_samples_stratified,
)
from .evaluate import collect_logits, evaluate_logits
from .losses import SoftTargetCrossEntropy
from .models import (
    build_model,
    get_model_spec,
    get_param_groups,
    set_backbone_trainable,
)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: SoftTargetCrossEntropy,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    num_classes: int,
    mixup_prob: float,
) -> float:
    model.train()
    running_loss = 0.0
    total_samples = 0
    use_amp = device.type == "cuda"

    for images, labels, weights in tqdm(loader, leave=False, desc="Train"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        weights = weights.to(device, non_blocking=True)

        if mixup_prob > 0.0:
            images, soft_targets, batch_weights = mixup_or_cutmix_batch(
                images, labels, num_classes=num_classes, sample_weights=weights, prob=mixup_prob
            )
        else:
            soft_targets = labels
            batch_weights = weights

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, soft_targets, sample_weights=batch_weights)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += float(loss.item()) * images.size(0)
        total_samples += images.size(0)

    return running_loss / max(total_samples, 1)


@torch.no_grad()
def _validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    all_preds, all_labels = [], []
    ce = torch.nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0

    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        logits = model(images)
        loss = ce(logits, labels)
        total_loss += float(loss.item()) * images.size(0)
        total += images.size(0)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return total_loss / max(total, 1), acc, macro_f1


def run_training_phase(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_classes: int,
    epochs: int,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float,
    label_smoothing: float,
    mixup_prob: float,
    patience: int,
    freeze_backbone: bool,
    checkpoint_path: Path,
    phase_name: str,
    global_best_score: float = -1.0,
) -> Tuple[List[Dict], float]:
    """Run one training phase with early stopping on mean(val_acc, val_macro_f1).

    Preserves the global best checkpoint across phases so a later phase (e.g. polish)
    never overwrites best_model.pth with a weaker model.
    """
    set_backbone_trainable(model, trainable=not freeze_backbone)
    param_groups = get_param_groups(
        model, head_lr=head_lr, backbone_lr=backbone_lr, weight_decay=weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-6
    )
    criterion = SoftTargetCrossEntropy(label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    phase_best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: List[Dict] = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = _train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, num_classes, mixup_prob
        )
        scheduler.step()
        val_loss, val_acc, val_f1 = _validate(model, val_loader, device)
        score = 0.5 * (val_acc + val_f1)
        elapsed = time.time() - t0

        row = {
            "phase": phase_name,
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "selection_score": round(score, 4),
            "seconds": round(elapsed, 1),
        }
        history.append(row)
        print(
            f"[{phase_name}] Epoch {epoch:02d}/{epochs:02d} | "
            f"TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | "
            f"ValAcc={val_acc*100:.2f}% | ValF1={val_f1:.4f} ({elapsed:.1f}s)"
        )

        if score > phase_best_score:
            phase_best_score = score
            no_improve = 0
        else:
            no_improve += 1

        if score > global_best_score:
            global_best_score = score
            best_state = copy.deepcopy(model.state_dict())
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": best_state,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "selection_score": score,
                    "phase": phase_name,
                    "epoch": epoch,
                },
                checkpoint_path,
            )

        if no_improve >= patience:
            print(f"[{phase_name}] Early stopping triggered at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    return history, global_best_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Objective 1 Crop Disease Detection models.")
    parser.add_argument(
        "--mode",
        choices=["plantwild_pretrain", "plantdoc_finetune", "joint_finetune"],
        required=True,
    )
    parser.add_argument(
        "--arch",
        choices=["efficientnet_b4", "convnext_tiny", "efficientnet_v2_s", "swin_tiny", "resnet18"],
        default="convnext_tiny",
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Root containing plantdoc_clean/ and plantwild_clean/")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=str, default=None, help="Optional Stage-1 PlantWild checkpoint")
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--warmup-epochs", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--polish-epochs", type=int, default=6, help="Pure-PlantDoc polish epochs after joint training")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--mixup-prob", type=float, default=0.45)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    spec = get_model_spec(args.arch, img_size=args.img_size)
    img_size = spec["img_size"]
    train_tf, eval_tf = build_transforms(img_size, mean=spec["mean"], std=spec["std"], strong_aug=True)

    pd_manifest = args.manifest_dir / "plantdoc_clean.csv"
    pw_manifest = args.manifest_dir / "plantwild_clean.csv"

    if args.mode == "plantwild_pretrain":
        pw_samples, class_names = load_plantwild_samples(args.data_dir, pw_manifest, matched_27_only=False, domain_weight=1.0)
        tr_samples, va_samples = split_samples_stratified(pw_samples, val_ratio=0.10, seed=args.seed)
        test_samples = []
        print(f"[PlantWild Stage-1] classes={len(class_names)}, train={len(tr_samples)}, val={len(va_samples)}")
    else:
        class_names = list(PLANTDOC_CLASSES)
        pd_train = load_plantdoc_samples(args.data_dir, pd_manifest, "train", domain_weight=1.0)
        pd_val = load_plantdoc_samples(args.data_dir, pd_manifest, "val", domain_weight=1.0)
        pd_test = load_plantdoc_samples(args.data_dir, pd_manifest, "test", domain_weight=1.0)

        if args.mode == "joint_finetune":
            pw_27, _ = load_plantwild_samples(args.data_dir, pw_manifest, matched_27_only=True, domain_weight=0.70)
            tr_samples = pd_train + pw_27
            print(f"[Joint Mode] PlantDoc train={len(pd_train)} + PlantWild-27={len(pw_27)} -> {len(tr_samples)} total | val={len(pd_val)} | test={len(pd_test)}")
        else:
            tr_samples = pd_train
            print(f"[PlantDoc Mode] train={len(tr_samples)} | val={len(pd_val)} | test={len(pd_test)}")
        va_samples = pd_val
        test_samples = pd_test

    num_classes = len(class_names)
    train_ds = ManifestImageDataset(tr_samples, transform=train_tf)
    val_ds = ManifestImageDataset(va_samples, transform=eval_tf)

    sampler = make_balanced_sampler(tr_samples, power=0.4)
    loader_timeout = 120 if args.num_workers > 0 else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        timeout=loader_timeout,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        timeout=loader_timeout,
    )

    model, used_timm = build_model(
        args.arch,
        num_classes=num_classes,
        pretrained=True,
        init_checkpoint=args.init_checkpoint,
    )
    model.to(device)
    print(f"Model={args.arch} (timm={used_timm}, img_size={img_size}, device={device})")

    ckpt_path = args.out_dir / "best_model.pth"
    all_history: List[Dict] = []
    global_best_score = -1.0

    if args.warmup_epochs > 0:
        hist_p1, global_best_score = run_training_phase(
            model,
            train_loader,
            val_loader,
            device,
            num_classes,
            epochs=args.warmup_epochs,
            head_lr=args.head_lr * 2.0,
            backbone_lr=0.0,
            weight_decay=args.weight_decay,
            label_smoothing=0.05,
            mixup_prob=0.2,
            patience=args.warmup_epochs + 1,
            freeze_backbone=True,
            checkpoint_path=ckpt_path,
            phase_name="phase1_head_warmup",
            global_best_score=global_best_score,
        )
        all_history.extend(hist_p1)

    hist_p2, global_best_score = run_training_phase(
        model,
        train_loader,
        val_loader,
        device,
        num_classes,
        epochs=args.epochs,
        head_lr=args.head_lr,
        backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay,
        label_smoothing=0.05,
        mixup_prob=args.mixup_prob,
        patience=args.patience,
        freeze_backbone=False,
        checkpoint_path=ckpt_path,
        phase_name="phase2_finetune",
        global_best_score=global_best_score,
    )
    all_history.extend(hist_p2)

    if args.mode == "joint_finetune" and args.polish_epochs > 0:
        # Polish strictly on pure PlantDoc train with low LR to lock into exact target distribution
        pd_only_ds = ManifestImageDataset(
            load_plantdoc_samples(args.data_dir, pd_manifest, "train", domain_weight=1.0),
            transform=train_tf,
        )
        pd_only_loader = DataLoader(
            pd_only_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        hist_p3, global_best_score = run_training_phase(
            model,
            pd_only_loader,
            val_loader,
            device,
            num_classes,
            epochs=args.polish_epochs,
            head_lr=args.head_lr * 0.25,
            backbone_lr=args.backbone_lr * 0.3,
            weight_decay=args.weight_decay,
            label_smoothing=0.05,
            mixup_prob=0.15,
            patience=args.polish_epochs + 1,
            freeze_backbone=False,
            checkpoint_path=ckpt_path,
            phase_name="phase3_plantdoc_polish",
            global_best_score=global_best_score,
        )
        all_history.extend(hist_p3)

    if ckpt_path.exists():
        best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        print(
            f"[Best Checkpoint Loaded] phase={best_ckpt.get('phase')} "
            f"epoch={best_ckpt.get('epoch')} score={best_ckpt.get('selection_score', 0):.4f}"
        )

    pd.DataFrame(all_history).to_csv(args.out_dir / "training_history.csv", index=False)

    # Post-hoc temperature scaling on validation set
    val_logits, val_labels = collect_logits(model, val_loader, device, use_tta=False)
    temperature, calib_stats = fit_temperature(val_logits, val_labels)
    print("Validation calibration:", calib_stats)

    config_out = {
        "arch": args.arch,
        "mode": args.mode,
        "img_size": img_size,
        "num_classes": num_classes,
        "class_names": class_names,
        "checkpoint_name": "best_model.pth",
        "temperature": temperature,
        "calibration": calib_stats,
    }
    with open(args.out_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(config_out, f, indent=2)

    if test_samples:
        test_ds = ManifestImageDataset(test_samples, transform=eval_tf)
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        logits_1x, test_labels = collect_logits(model, test_loader, device, use_tta=False)
        metrics_1x = evaluate_logits(
            logits_1x, test_labels, class_names, temperature=temperature, out_dir=args.out_dir, prefix="test_1x"
        )
        logits_tta, _ = collect_logits(model, test_loader, device, use_tta=True)
        metrics_tta = evaluate_logits(
            logits_tta, test_labels, class_names, temperature=temperature, out_dir=args.out_dir, prefix="test_tta"
        )
        print(f"[HELD-OUT TEST 1x]  {metrics_1x}")
        print(f"[HELD-OUT TEST TTA] {metrics_tta}")


if __name__ == "__main__":
    main()
