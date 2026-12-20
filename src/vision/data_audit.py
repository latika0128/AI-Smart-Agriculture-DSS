"""Leakage-free audit, deduplication, and stratified split builder for PlantDoc & PlantWild.

Usage:
    python -m src.vision.data_audit --root "." --out-dir "data/manifests"
    python -m src.vision.data_audit --root "." --out-dir "data/manifests" --extract-dir "/content/data"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .constants import PLANTDOC_CLASSES, PLANTWILD_TO_PLANTDOC

try:
    from PIL import Image, ImageOps

    HAS_PIL = True
except ImportError:
    HAS_PIL = False

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_dhash_from_bytes(data: bytes, hash_size: int = 8) -> Optional[str]:
    """Compute a 64-bit difference hash (dHash) hex string if Pillow is available."""
    if not HAS_PIL:
        return None
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img).convert("L")
            resized = img.resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
            pixels = list(resized.getdata())
        bits = []
        width = hash_size + 1
        for row in range(hash_size):
            offset = row * width
            for col in range(hash_size):
                bits.append("1" if pixels[offset + col] > pixels[offset + col + 1] else "0")
        return f"{int(''.join(bits), 2):016x}"
    except Exception:
        return "UNREADABLE"


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Hamming distance between two 64-bit hex dHash strings."""
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def _iter_plantdoc_entries(pd_source: Path) -> Iterable[Tuple[str, str, str, bytes]]:
    """Yield (orig_split, class_name, rel_key, raw_bytes) from zip or directory."""
    if pd_source.is_file() and pd_source.suffix.lower() == ".zip":
        with zipfile.ZipFile(pd_source, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                parts = info.filename.split("/")
                if len(parts) >= 4 and parts[1] in ("train", "test"):
                    ext = Path(parts[-1]).suffix.lower()
                    if ext in IMAGE_EXTS:
                        yield parts[1], parts[2], info.filename, zf.read(info.filename)
    else:
        base = pd_source / "PlantDoc-Dataset" if (pd_source / "PlantDoc-Dataset" / "train").exists() else pd_source
        for split in ("train", "test"):
            split_dir = base / split
            if not split_dir.exists():
                continue
            for cls_dir in sorted(split_dir.iterdir()):
                if not cls_dir.is_dir():
                    continue
                for img_path in sorted(cls_dir.rglob("*")):
                    if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                        rel = img_path.relative_to(base).as_posix()
                        yield split, cls_dir.name, rel, img_path.read_bytes()


def _iter_plantwild_entries(pw_source: Path) -> Iterable[Tuple[str, str, bytes]]:
    """Yield (plantwild_class, rel_key, raw_bytes) from zip or directory."""
    if pw_source.is_file() and pw_source.suffix.lower() == ".zip":
        with zipfile.ZipFile(pw_source, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                parts = info.filename.split("/")
                if len(parts) >= 4 and parts[1] == "images" and parts[3]:
                    ext = Path(parts[-1]).suffix.lower()
                    if ext in IMAGE_EXTS:
                        yield parts[2], info.filename, zf.read(info.filename)
    else:
        img_root = pw_source / "images" if (pw_source / "images").exists() else pw_source
        for cls_dir in sorted(img_root.iterdir()):
            if not cls_dir.is_dir():
                continue
            for img_path in sorted(cls_dir.rglob("*")):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                    rel = img_path.relative_to(pw_source).as_posix()
                    yield cls_dir.name, rel, img_path.read_bytes()


def stratified_train_val_split(
    records: List[Dict], val_ratio: float = 0.20, seed: int = 42
) -> Tuple[List[Dict], List[Dict]]:
    """Pure-Python stratified split by class label."""
    rng = random.Random(seed)
    by_class: Dict[str, List[Dict]] = defaultdict(list)
    for rec in records:
        by_class[rec["label"]].append(rec)

    train_out: List[Dict] = []
    val_out: List[Dict] = []
    for cls_name in sorted(by_class.keys()):
        items = list(by_class[cls_name])
        items.sort(key=lambda r: r["source_path"])
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_ratio))
        val_out.extend(items[:n_val])
        train_out.extend(items[n_val:])
    return train_out, val_out


def audit_plantdoc(
    pd_source: Path, val_ratio: float = 0.20, seed: int = 42, dhash_threshold: int = 4
) -> Tuple[List[Dict], Dict]:
    """Audit PlantDoc, quarantine duplicates/conflicts, and create train/val/test split."""
    raw_records = []
    unreadable = []
    for orig_split, cls_name, rel_key, data in _iter_plantdoc_entries(pd_source):
        if cls_name not in PLANTDOC_CLASSES:
            continue
        md5 = hashlib.md5(data).hexdigest()
        dhash = compute_dhash_from_bytes(data)
        if dhash == "UNREADABLE":
            unreadable.append((orig_split, cls_name, rel_key))
            continue
        raw_records.append(
            {
                "orig_split": orig_split,
                "label": cls_name,
                "label_idx": PLANTDOC_CLASSES.index(cls_name),
                "source_path": rel_key,
                "md5": md5,
                "dhash": dhash or "",
            }
        )

    # Group by exact MD5 first
    md5_groups: Dict[str, List[Dict]] = defaultdict(list)
    for rec in raw_records:
        md5_groups[rec["md5"]].append(rec)

    kept_after_md5: List[Dict] = []
    quarantined: List[Dict] = []

    for md5, grp in md5_groups.items():
        if len(grp) == 1:
            kept_after_md5.append(grp[0])
            continue

        splits = {r["orig_split"] for r in grp}
        labels = {r["label"] for r in grp}

        if len(labels) > 1:
            # Conflicting labels across exact-identical images -> quarantine all
            for r in grp:
                quarantined.append({**r, "reason": "md5_label_conflict"})
        elif len(splits) > 1:
            # Same label across train & test -> keep 1 train copy, quarantine test & extra train
            train_copies = sorted([r for r in grp if r["orig_split"] == "train"], key=lambda x: x["source_path"])
            kept_after_md5.append(train_copies[0])
            for r in train_copies[1:]:
                quarantined.append({**r, "reason": "md5_dup_train"})
            for r in grp:
                if r["orig_split"] == "test":
                    quarantined.append({**r, "reason": "md5_train_test_overlap"})
        else:
            # Same label within single split -> keep first deterministically
            ordered = sorted(grp, key=lambda x: x["source_path"])
            kept_after_md5.append(ordered[0])
            for r in ordered[1:]:
                quarantined.append({**r, "reason": "md5_within_split_dup"})

    # Optional perceptual dHash deduplication across train & test when Pillow is installed
    train_pool = [r for r in kept_after_md5 if r["orig_split"] == "train"]
    test_pool = [r for r in kept_after_md5 if r["orig_split"] == "test"]

    if HAS_PIL and dhash_threshold >= 0:
        test_dhashes = [(r["dhash"], r["label"]) for r in test_pool if r["dhash"]]
        filtered_train = []
        for r in train_pool:
            if r["dhash"] and any(
                hamming_distance_hex(r["dhash"], td) <= dhash_threshold for td, _ in test_dhashes
            ):
                quarantined.append({**r, "reason": "dhash_train_test_overlap"})
            else:
                filtered_train.append(r)
        train_pool = filtered_train

    train_split, val_split = stratified_train_val_split(train_pool, val_ratio=val_ratio, seed=seed)

    clean_rows: List[Dict] = []
    for split_name, subset in [("train", train_split), ("val", val_split), ("test", test_pool)]:
        for r in subset:
            clean_rows.append(
                {
                    "split": split_name,
                    "label": r["label"],
                    "label_idx": r["label_idx"],
                    "source_path": r["source_path"],
                    "md5": r["md5"],
                    "dhash": r["dhash"],
                }
            )

    summary = {
        "raw_total": len(raw_records),
        "unreadable_count": len(unreadable),
        "clean_train_full": len(train_pool),
        "clean_train": len(train_split),
        "clean_val": len(val_split),
        "clean_test": len(test_pool),
        "quarantined_count": len(quarantined),
        "quarantined": quarantined,
        "pil_dhash_enabled": HAS_PIL,
    }
    return clean_rows, summary


def audit_plantwild(
    pw_source: Path,
    protected_md5s: set[str],
    protected_dhashes: List[str],
    dhash_threshold: int = 4,
) -> Tuple[List[Dict], Dict]:
    """Audit PlantWild, removing any exact or perceptual match to protected PlantDoc val/test images."""
    clean_rows: List[Dict] = []
    excluded: List[Dict] = []
    unreadable = 0
    seen_md5s: set[str] = set()

    for pw_cls, rel_key, data in _iter_plantwild_entries(pw_source):
        md5 = hashlib.md5(data).hexdigest()
        if md5 in protected_md5s:
            excluded.append({"plantwild_class": pw_cls, "source_path": rel_key, "reason": "md5_leakage"})
            continue
        if md5 in seen_md5s:
            excluded.append({"plantwild_class": pw_cls, "source_path": rel_key, "reason": "md5_internal_dup"})
            continue

        dhash = compute_dhash_from_bytes(data)
        if dhash == "UNREADABLE":
            unreadable += 1
            continue
        if HAS_PIL and dhash and any(hamming_distance_hex(dhash, pdh) <= dhash_threshold for pdh in protected_dhashes):
            excluded.append({"plantwild_class": pw_cls, "source_path": rel_key, "reason": "dhash_leakage"})
            continue

        seen_md5s.add(md5)
        clean_rows.append(
            {
                "plantwild_class": pw_cls,
                "plantdoc_match_class": PLANTWILD_TO_PLANTDOC.get(pw_cls, ""),
                "source_path": rel_key,
                "md5": md5,
                "dhash": dhash or "",
            }
        )

    summary = {
        "clean_total": len(clean_rows),
        "matched_27_total": sum(1 for r in clean_rows if r["plantdoc_match_class"]),
        "excluded_count": len(excluded),
        "unreadable_count": unreadable,
    }
    return clean_rows, summary


def _write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def extract_clean_datasets(
    pd_source: Path,
    pw_source: Optional[Path],
    pd_rows: List[Dict],
    pw_rows: List[Dict],
    extract_dir: Path,
) -> None:
    """Materialize clean PlantDoc (train/val/test) and PlantWild folders for fast training."""
    pd_out = extract_dir / "plantdoc_clean"
    pd_map = {r["source_path"]: (r["split"], r["label"]) for r in pd_rows}

    if pd_source.is_file() and pd_source.suffix.lower() == ".zip":
        with zipfile.ZipFile(pd_source, "r") as zf:
            for src_path, (split_name, label) in pd_map.items():
                dst = pd_out / split_name / label / Path(src_path).name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zf.read(src_path))
    else:
        base = pd_source / "PlantDoc-Dataset" if (pd_source / "PlantDoc-Dataset" / "train").exists() else pd_source
        for src_path, (split_name, label) in pd_map.items():
            dst = pd_out / split_name / label / Path(src_path).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((base / src_path).read_bytes())

    if pw_source is not None and pw_rows:
        pw_out = extract_dir / "plantwild_clean"
        pw_map = {r["source_path"]: r["plantwild_class"] for r in pw_rows}
        if pw_source.is_file() and pw_source.suffix.lower() == ".zip":
            with zipfile.ZipFile(pw_source, "r") as zf:
                for src_path, pw_cls in pw_map.items():
                    dst = pw_out / pw_cls / Path(src_path).name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(zf.read(src_path))
        else:
            for src_path, pw_cls in pw_map.items():
                dst = pw_out / pw_cls / Path(src_path).name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes((pw_source / src_path).read_bytes())


def _resolve_source(root: Path, candidates: List[str]) -> Optional[Path]:
    for rel in candidates:
        p = root / rel
        if p.exists():
            return p
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit PlantDoc & PlantWild and build leakage-free manifests.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Project root or raw vision directory")
    parser.add_argument("--out-dir", type=Path, default=Path("data/manifests"), help="Directory for clean CSV manifests and report")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Stratified validation ratio from clean train set")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified split")
    parser.add_argument("--dhash-threshold", type=int, default=4, help="Max dHash Hamming distance treated as near-duplicate")
    parser.add_argument("--skip-plantwild", action="store_true", help="Only audit PlantDoc")
    parser.add_argument("--extract-dir", type=Path, default=None, help="Optional directory to extract clean datasets into")
    args = parser.parse_args()

    pd_source = _resolve_source(
        args.root,
        [
            "data/raw/vision/archive (1).zip",
            "archive (1).zip",
            "data/raw/vision/PlantDoc-Dataset",
            "PlantDoc-Dataset",
        ],
    )
    if pd_source is None:
        raise FileNotFoundError(f"Could not find PlantDoc zip or folder under {args.root}")

    pd_rows, pd_summary = audit_plantdoc(
        pd_source, val_ratio=args.val_ratio, seed=args.seed, dhash_threshold=args.dhash_threshold
    )
    _write_csv(
        args.out_dir / "plantdoc_clean.csv",
        pd_rows,
        ["split", "label", "label_idx", "source_path", "md5", "dhash"],
    )

    report = {"plantdoc": pd_summary}
    pw_rows: List[Dict] = []
    pw_source = _resolve_source(
        args.root,
        [
            "data/raw/vision/plantwild.zip",
            "plantwild.zip",
            "data/raw/vision/plantwild",
            "plantwild",
        ],
    )

    if not args.skip_plantwild and pw_source is not None:
        # Protect BOTH val and test splits from any leakage into PlantWild!
        protected_rows = [r for r in pd_rows if r["split"] in ("val", "test")]
        protected_md5s = {r["md5"] for r in protected_rows}
        protected_dhashes = [r["dhash"] for r in protected_rows if r["dhash"]]
        pw_rows, pw_summary = audit_plantwild(
            pw_source,
            protected_md5s=protected_md5s,
            protected_dhashes=protected_dhashes,
            dhash_threshold=args.dhash_threshold,
        )
        _write_csv(
            args.out_dir / "plantwild_clean.csv",
            pw_rows,
            ["plantwild_class", "plantdoc_match_class", "source_path", "md5", "dhash"],
        )
        report["plantwild"] = pw_summary

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "audit_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if args.extract_dir is not None:
        extract_clean_datasets(pd_source, pw_source if not args.skip_plantwild else None, pd_rows, pw_rows, args.extract_dir)

    print(json.dumps({k: {sk: sv for sk, sv in v.items() if sk != "quarantined"} for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
