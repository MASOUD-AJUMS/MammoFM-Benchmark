#!/usr/bin/env python3
"""Offline manuscript-method extraction and archive-gated feature replay (§3.5).

Exactly three frozen extractors were benchmarked. YOLOv8x-cls is an external
fine-tuned comparator and not an extractor implemented by this study.

'paper-padded' uses the documented geometry, with gray 114 from the later
ImageOps.pad-based source. Archived notebook cells 21–22 actually stretch the
image with bilinear interpolation; that separate candidate is not the §3.5
recipe. In legacy modes DINO uses L2-normalized last-layer CLS per the code
and cache; the new manuscript mode uses the CLS representation as described.
Modes are deliberately separate:
  manuscript   New experiment: Lanczos padding and literal manuscript pooling.
  paper-check  Legacy embedding path checked against every pinned archived row.
  candidate    Unverified legacy-extractor experiments; not a manuscript replay.
New manuscript embeddings cannot be substituted for archived results.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile

CLASS_NAMES = ("Benign", "Malignant", "Normal")
DIMS = {"convnext": 1024, "swin": 1024, "dino": 4096}
SPLITS = ("train", "test")
COUNTS = {"train": (6086, 10220, 8526), "test": (1124, 1441, 1881)}
FORMATS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}
SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
GRAY = (114, 114, 114)
BLACK = (0, 0, 0)


def padding_rgb(recipe, mode):
    if recipe != "paper-padded":
        return None
    return BLACK if mode == "manuscript" else GRAY
ATOL, RTOL = 1e-5, 1e-4

# Audited historical full_feature_cache_v1 float32 matrix bytes, not hashes
# supplied by a caller's cache or calculated from a regenerated candidate.
PAPER_MATRIX_SHA256 = {
    ("convnext", "train"): "fe6bb3001a1b1e6e3f72aa76a5fb28cf8685b1caed66a5a2e0be2e95bf723e75",
    ("convnext", "test"): "e76599b68de7f1ca5b869edb3d1bdd2a140d03838fa31dc9efe04f8f4034f23c",
    ("swin", "train"): "463b55899d342055d592a3fb0e4ef82a3662da1de2618acf2deab1d444eeb537",
    ("swin", "test"): "2e0ef9c5da513803cc699463782d8b5ed449b3bc1f31a51b1f5e7fdb02b89884",
    ("dino", "train"): "a2284c6ce81d301b65fe3f0aabaac04413798e38d70f9ec991c714d014a38c38",
    ("dino", "test"): "e095cda4b5c928ba7ff0ef13b17d16d7f326522abe14990605fbef97c80785e7",
}
# SHA-256 of compact JSON [[sample_id, label], ...] in archived row order.
PAPER_ORDER_SHA256 = {
    "train": "20fff9929f5511be2dc28a4b5351bf3a5494004e15161e3e16b3eb73029c9795",
    "test": "6a99ec2c54b40fadc80f8c5ce03fe4ba4d2a71cdc08aff4db1dbc676137ddce5",
}


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pixel_tensor(path_or_image, recipe, mode=None):
    """Match the two historically evidenced RGB spatial transforms."""
    import numpy as np
    from PIL import Image, ImageOps

    if isinstance(path_or_image, Image.Image):
        image = path_or_image.convert("RGB")
    else:
        with Image.open(path_or_image) as src:
            image = src.convert("RGB")
    if recipe == "paper-padded":
        image = ImageOps.pad(
            image, (SIZE, SIZE), method=Image.Resampling.LANCZOS,
            color=padding_rgb(recipe, mode), centering=(0.5, 0.5),
        )
    elif recipe == "archived-bilinear":
        image = image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    else:
        raise ValueError(f"Unknown preprocessing recipe: {recipe}")
    a = np.asarray(image, dtype=np.float32) / np.float32(255)
    a = (a - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
    return np.ascontiguousarray(a.transpose(2, 0, 1))


def dataset_index(root: Path, split: str):
    directory = (root / split).resolve(strict=True)
    visible = {p.name for p in directory.iterdir() if p.is_dir()}
    if visible != set(CLASS_NAMES):
        raise ValueError(f"{split} must contain exactly the historical class folders {CLASS_NAMES}")
    by_id = {}
    for label, name in enumerate(CLASS_NAMES):
        folder = directory / name
        for path in sorted(folder.rglob("*")):
            if path.suffix.casefold() not in FORMATS or not path.is_file():
                continue
            if not path.resolve(strict=True).is_relative_to(directory):
                raise ValueError("An input image points outside its requested split")
            image_id = path.relative_to(directory).as_posix()
            if image_id in by_id:
                raise ValueError("Duplicate relative image identifier")
            by_id[image_id] = (path, label)
    if not by_id:
        raise ValueError(f"No supported images in {split}")
    return by_id


def original_paths(root: Path, backbone: str, split: str):
    model = root / backbone / backbone
    cache = model / "full_feature_cache_v1" / f"{split}_full_features.npz"
    if backbone == "convnext":
        rel = Path("SVM/final_training/svm_full_train_cpu_v1") / f"{split}_manifest.json"
        manifest = model / rel
        if not manifest.is_file():
            archive = root / "outputs" / "archive_old_final_training" / backbone / backbone / rel
            if archive.is_file():
                manifest = archive
    else:
        manifest = model / "manifests" / f"{split}_manifest.json"
    return cache, manifest


def normalized_id(value, split, label):
    """Exact relative path, or a filename scoped by the archived class label."""
    if not isinstance(value, str) or not value:
        raise ValueError("Reference sample identifier must be nonempty text")
    raw = value.replace("\\", "/")
    path = PurePosixPath(raw)
    if path.is_absolute() or ":" in raw or ".." in path.parts:
        raise ValueError("Unsafe sample identifier in reference")
    parts = path.parts
    if len(parts) > 1 and parts[0] == split:
        parts = parts[1:]
    if len(parts) == 1:
        parts = (CLASS_NAMES[label], parts[0])
    if len(parts) < 2 or parts[0] != CLASS_NAMES[label]:
        raise ValueError("Reference sample identifier disagrees with its archived label")
    return PurePosixPath(*parts).as_posix()


def load_reference(root, backbone, split, index):
    import numpy as np

    cache, manifest = original_paths(root, backbone, split)
    if not cache.is_file() or not manifest.is_file():
        raise FileNotFoundError(f"Historical {backbone}/{split} cache and ordered manifest must both exist")
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if tuple(data["class_names"]) != CLASS_NAMES:
        raise ValueError("Reference uses a different class ordering")
    ids = [row["sample_id"] for row in data["samples"]]
    labels = [row["label"] for row in data["samples"]]
    if any(type(y) is not int or y not in range(3) for y in labels):
        raise ValueError("Invalid reference class labels")
    y = np.asarray(labels, dtype=np.int64)
    with np.load(cache, allow_pickle=False) as archived:
        x = archived["X"]
        actual_y = archived["y"]
        if "feature_extractor" in archived.files:
            tag = archived["feature_extractor"]
            if tag.shape != () or str(tag) != backbone:
                raise ValueError("Reference extractor tag disagrees with the requested backbone")
        if "sample_ids" in archived.files:
            if not np.array_equal(archived["sample_ids"], np.asarray(ids)):
                raise ValueError("Reference manifest identifiers disagree with the cache")
        elif "manifest_sha256" not in archived.files:
            raise ValueError("Reference provides neither ordered sample IDs nor a legacy manifest checksum")
        if "manifest_sha256" in archived.files:
            canonical = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
            if canonical != str(archived["manifest_sha256"]):
                raise ValueError("Reference manifest fails the archived canonical checksum")
        actual_matrix = hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
        if "matrix_sha256" in archived.files and actual_matrix != str(archived["matrix_sha256"]):
            raise ValueError("Reference feature matrix fails the archived checksum")
        if "reference_manifest_file_sha256" in archived.files:
            if digest(manifest) != str(archived["reference_manifest_file_sha256"]):
                raise ValueError("Reference manifest fails the archived checksum")
    if (x.shape != (sum(COUNTS[split]), DIMS[backbone]) or x.dtype != np.float32
            or not np.isfinite(x).all() or not np.array_equal(y, actual_y)
            or tuple(np.bincount(y, minlength=3)) != COUNTS[split]):
        raise ValueError("Reference feature matrix, labels, or split counts differ from the study")
    ordering = json.dumps(list(zip(ids, labels, strict=True)), ensure_ascii=True, separators=(",", ":"))
    actual_order = hashlib.sha256(ordering.encode()).hexdigest()
    if (actual_matrix != PAPER_MATRIX_SHA256[(backbone, split)]
            or actual_order != PAPER_ORDER_SHA256[split]):
        raise ValueError("Reference does not match the pinned historical matrix and row identities")
    keys = [normalized_id(i, split, int(c)) for i, c in zip(ids, y, strict=True)]
    if len(set(keys)) != len(keys) or set(keys) != set(index):
        raise ValueError("Image membership disagrees with the historical split manifest")
    if any(index[k][1] != int(c) for k, c in zip(keys, y, strict=True)):
        raise ValueError("Image label disagrees with archived split manifest")
    return keys, ids, y, x, {
        "cache_sha256": digest(cache), "manifest_sha256": digest(manifest),
        "pinned_historical_matrix_sha256": actual_matrix, "pinned_historical_order_sha256": actual_order,
    }


def load_model(args, network_files):
    # No model downloads, remote repositories, or remotely supplied model code.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    if args.backbone == "dino":
        from transformers import AutoModel
        model = AutoModel.from_pretrained(
            str(args.weights.resolve()), local_files_only=True,
            trust_remote_code=False, use_safetensors=True,
            dtype=torch.float16 if args.dtype == "float16" else torch.float32,
        )
        conf = model.config
        if (conf.model_type, conf.hidden_size, conf.num_hidden_layers, conf.patch_size,
                conf.num_register_tokens) != ("dinov3_vit", 4096, 40, 16, 4):
            raise ValueError("Local checkpoint config is not DINOv3 ViT-7B/16 with four registers")
    else:
        from torch import nn
        from torchvision.models import convnext_base, swin_v2_b
        model = (convnext_base if args.backbone == "convnext" else swin_v2_b)(weights=None)
        model.load_state_dict(
            torch.load(network_files[0], map_location="cpu", weights_only=True), strict=True,
        )
        if args.backbone == "convnext":
            if args.mode == "manuscript":
                model.classifier = nn.Identity()
            else:
                model.classifier[2] = nn.Identity()
        else:
            model.head = nn.Identity()
    model = model.to(device).eval().requires_grad_(False)
    return model, torch


def checkpoint_files(args):
    p = args.weights.resolve(strict=True)
    if args.backbone != "dino":
        if not p.is_file():
            raise ValueError("Pass a local TorchVision state-dict file")
        return [p]
    if not p.is_dir() or not (p / "config.json").is_file():
        raise ValueError("Pass a complete local DINOv3 snapshot directory")
    single, idx = p / "model.safetensors", p / "model.safetensors.index.json"
    if single.is_file() == idx.is_file():
        raise ValueError("DINO snapshot must contain exactly one single-file or sharded safetensors layout")
    result = [p / "config.json"]
    if single.is_file():
        return result + [single]
    names = set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values())
    if not names or any(Path(n).name != n or not n.endswith(".safetensors") for n in names):
        raise ValueError("Unsafe or empty shard list in DINO snapshot")
    result += [idx] + [(p / n) for n in sorted(names)]
    if not all(q.is_file() for q in result):
        raise FileNotFoundError("Incomplete local DINO snapshot; no download attempted")
    return result


def compare_features(actual, expected, split, offset=0):
    import numpy as np

    if actual.shape != expected.shape or actual.dtype != np.float32 or not np.isfinite(actual).all():
        raise ValueError("Extracted embeddings have invalid dtype, shape or values")
    diff = np.abs(actual - expected)
    ok = diff <= ATOL + RTOL * np.abs(expected)
    if not bool(ok.all()):
        rows = np.flatnonzero(~ok.all(axis=1))
        raise RuntimeError(
            f"{split}: archive parity failed at row {offset + int(rows[0])}; "
            f"{len(rows)} mismatches in batch, max absolute error {float(diff.max()):.6g}. "
            "No new cache will be accepted as paper reproduction. Use the original cache."
        )
    return float(diff.max(initial=0))


def versions():
    out = {}
    for name in ("numpy", "Pillow", "torch", "torchvision", "transformers"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def method_tag(mode):
    return {"manuscript": "manuscript", "paper-check": "archive_replay", "candidate": "candidate"}[mode]


def backbone_embedding(model, pixels, backbone, mode):
    """Literal manuscript representation for new experiments, legacy for archive checks."""
    if backbone == "dino":
        import torch
        cls = model(pixel_values=pixels).last_hidden_state[:, 0].float()
        return cls if mode == "manuscript" else torch.nn.functional.normalize(cls, p=2, dim=-1)
    if backbone == "convnext" and mode == "manuscript":
        # TorchVision classifier begins with LayerNorm. It is not part of plain GAP.
        return model.avgpool(model.features(pixels)).flatten(1)
    return model(pixels)


def ordered_membership(data, split, index):
    import numpy as np
    if tuple(data["class_names"]) != CLASS_NAMES:
        raise ValueError(f"{split}: unexpected reference classes")
    ordered = [(row["sample_id"], row["label"]) for row in data["samples"]]
    if any(type(label) is not int or label not in range(3) for _, label in ordered):
        raise ValueError(f"{split}: unexpected reference labels")
    identity = hashlib.sha256(json.dumps(ordered, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()
    if identity != PAPER_ORDER_SHA256[split]:
        raise ValueError(f"{split}: manifest does not match the pinned historical cohort")
    ids = [sample for sample, _ in ordered]
    keys = [normalized_id(sample, split, label) for sample, label in ordered]
    if len(set(keys)) != len(keys) or set(keys) != set(index):
        raise ValueError(f"{split}: image membership disagrees with the historical split manifest")
    if any(index[k][1] != label for k, (_, label) in zip(keys, ordered, strict=True)):
        raise ValueError(f"{split}: labels disagree with the historical split manifest")
    return keys, ids, np.asarray([label for _, label in ordered], dtype=np.int64), identity


def write_outputs(root, args, split, X, y, ids):
    import numpy as np

    cache, manifest = original_paths(root, args.backbone, split)
    cache.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # Only the required fields: do not copy source-machine paths or timestamp metadata.
    method = method_tag(args.mode)
    ms = {"class_names": CLASS_NAMES, "method": method, "split": split, "extractor": args.backbone,
          "samples": [{"sample_id": i, "label": int(c)} for i, c in zip(ids, y, strict=True)]}
    manifest.write_text(json.dumps(ms, indent=2), encoding="utf-8")
    np.savez(cache, X=X, y=y, sample_ids=np.asarray(ids), feature_extractor=args.backbone,
             method=method, split=split,
             matrix_sha256=hashlib.sha256(np.ascontiguousarray(X)).hexdigest(),
             reference_manifest_file_sha256=digest(manifest))


def run(args):
    import numpy as np

    if args.mode == "paper-check" and (args.recipe != "paper-padded" or args.cache_root is None):
        raise ValueError("Paper check requires --recipe paper-padded and --cache-root for row-level parity")
    if args.mode == "manuscript" and args.recipe != "paper-padded":
        raise ValueError("Manuscript mode requires the RGB/Lanczos/aspect-preserving padded recipe")
    if args.mode == "manuscript" and args.cache_root is None:
        raise ValueError("Manuscript mode requires --cache-root for the pinned historical cohort manifests")
    if args.mode == "candidate" and args.cache_root is not None:
        raise ValueError("--cache-root is only used in paper-check and manuscript modes")
    if args.recipe == "archived-bilinear" and args.backbone == "dino":
        raise ValueError("No matching DINO extraction source for the historical TorchVision bilinear recipe")
    if args.dtype == "float16" and (args.backbone != "dino" or args.device != "cuda"):
        raise ValueError("float16 is supported only for DINO on CUDA")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    out = args.output.resolve()
    code_dir = Path(__file__).resolve().parent
    enclosing_submission = next((p for p in (code_dir, *code_dir.parents)
                                 if p.name.casefold() == "final send"), code_dir)
    if out.exists() or out.is_relative_to(enclosing_submission):
        raise ValueError("Choose a new private output directory outside Final Send and the code package")
    network_files = checkpoint_files(args)
    indexed = {s: dataset_index(args.dataset_root, s) for s in SPLITS}
    membership = {}
    if args.cache_root is not None:
        for split, index in indexed.items():
            cache, manifest = original_paths(args.cache_root, args.backbone, split)
            if not manifest.is_file() or (args.mode == "paper-check" and not cache.is_file()):
                raise FileNotFoundError(f"Historical {args.backbone}/{split} reference missing")
            data = json.loads(manifest.read_text(encoding="utf-8-sig"))
            membership[split] = ordered_membership(data, split, index)
    model, torch = load_model(args, network_files)
    hashes = {p.name: digest(p) for p in network_files}
    if args.backbone == "dino":
        embedding = ("float32 last-layer CLS (no output L2 normalization)" if args.mode == "manuscript"
                     else "L2-normalized float32 last-layer CLS")
    elif args.backbone == "convnext":
        embedding = ("1024-D global average pool of final backbone feature map, no classifier LayerNorm"
                     if args.mode == "manuscript" else "1024-D after archived classifier LayerNorm and dropout-free evaluation")
    else:
        embedding = "1024-D global average pool of final normalized SwinV2 backbone feature map, no classification head"
    provenance = {
        "mode": args.mode, "method": method_tag(args.mode), "backbone": args.backbone, "recipe": args.recipe,
        "embedding": embedding,
        "reproduces_historical_results": False,
        "cohort": "pinned_historical_order" if membership else "locally_supplied_splits_unverified",
        "checkpoint_hashes": hashes, "pixel_size": SIZE, "mean": MEAN, "std": STD,
        "padding_rgb": padding_rgb(args.recipe, args.mode),
        "dtype": args.dtype, "device": args.device,
        "versions": versions(), "splits": {},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".feature-staging-", dir=out.parent) as tmp:
        stage = Path(tmp) / "features"
        stage.mkdir()
        for split, index in indexed.items():
            ref = args.mode == "paper-check"
            if ref:
                keys, ids, y, frozen, ref_provenance = load_reference(args.cache_root, args.backbone, split, index)
            else:
                if split in membership:
                    keys, ids, y, _ = membership[split]
                else:
                    keys = list(index)
                    ids = [f"{split}/{k}" for k in keys]
                    y = np.asarray([index[k][1] for k in keys], dtype=np.int64)
                frozen, ref_provenance = None, None
            features = np.empty((len(keys), DIMS[args.backbone]), dtype=np.float32)
            max_error = 0.0
            with torch.inference_mode():
                for offset in range(0, len(keys), args.batch_size):
                    group = keys[offset:offset + args.batch_size]
                    pixels = torch.from_numpy(np.stack([pixel_tensor(index[k][0], args.recipe, args.mode) for k in group]))
                    pixels = pixels.to(args.device, dtype=torch.float16 if args.dtype == "float16" else torch.float32)
                    batch = backbone_embedding(model, pixels, args.backbone, args.mode).cpu().numpy()
                    if batch.shape != (len(group), DIMS[args.backbone]) or batch.dtype != np.float32 or not np.isfinite(batch).all():
                        raise ValueError("Frozen backbone did not return valid float32 embeddings")
                    if ref:
                        max_error = max(max_error, compare_features(batch, frozen[offset:offset + len(group)], split, offset))
                    features[offset:offset + len(group)] = batch
            del frozen
            write_outputs(stage, args, split, features, y, ids)
            provenance["splits"][split] = {
                "count": len(keys), "reference": ref_provenance,
                "cohort_order_sha256": membership[split][3] if split in membership else None,
                "max_abs_error": max_error if ref else None,
            }
            print(f"{split}: {len(keys)} feature rows; archive parity {'passed' if ref else 'not checked'}", flush=True)
        provenance["archive_parity"] = ("passed_all_rows" if args.mode == "paper-check" else
                                        "not_applicable_new_method" if args.mode == "manuscript" else "not_verified")
        provenance["atol"] = ATOL if args.mode == "paper-check" else None
        provenance["rtol"] = RTOL if args.mode == "paper-check" else None
        (stage / "extraction_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        if out.exists():
            raise FileExistsError("Output directory appeared while extracting; nothing overwritten")
        stage.rename(out)
    print(f"Saved private feature cache: {out}")


def self_test():
    from PIL import Image
    import numpy as np

    # Synthetic portrait: gray padding at the sides; unlike direct stretching.
    image = Image.new("L", (90, 167), 255)
    p = pixel_tensor(image, "paper-padded")
    b = pixel_tensor(image, "archived-bilinear")
    assert p.shape == b.shape == (3, SIZE, SIZE) and p.dtype == np.float32
    gray = (np.float32(114) / np.float32(255) - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    assert np.array_equal(p[:, 0, 0], gray)
    assert np.array_equal(p[:, SIZE // 2, SIZE // 2], b[:, SIZE // 2, SIZE // 2])
    assert not np.array_equal(p, b)
    assert normalized_id("train/Normal/a.png", "train", 2) == "Normal/a.png"
    z = np.eye(2, dtype=np.float32)
    assert compare_features(z, z, "synthetic") == 0
    try:
        compare_features(z, z[::-1], "synthetic")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Mismatching replay was accepted")
    print("Synthetic preprocessing, path normalization, and fail-closed parity passed; no model executed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="Synthetic preprocessing and parity checks")
    parser.add_argument("--backbone", choices=tuple(DIMS))
    parser.add_argument("--dataset-root", type=Path, help="Local dataset with train/test class directories")
    parser.add_argument("--weights", type=Path, help="Existing local checkpoint; never downloaded")
    parser.add_argument("--cache-root", type=Path, help="Local archive (required to bind paper-check and manuscript modes to the original cohort)")
    parser.add_argument("--output", type=Path, help="New private output directory outside the code package")
    parser.add_argument("--mode", choices=("manuscript", "paper-check", "candidate"), default="paper-check")
    parser.add_argument("--recipe", choices=("paper-padded", "archived-bilinear"), default="paper-padded")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if any(getattr(args, field) is None for field in ("backbone", "dataset_root", "weights", "output")):
        parser.error("--backbone, --dataset-root, --weights and --output are required")
    try:
        run(args)
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError, ImportError) as error:
        print(f"Feature extraction stopped: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
