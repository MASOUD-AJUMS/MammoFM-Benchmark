"""Generate retrospective research predictions from saved features and a trusted fitted model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from feature_extraction import DIMS, PAPER_MATRIX_SHA256, PAPER_ORDER_SHA256
from validation import (CODE, MANUSCRIPT_METHOD, MANUSCRIPT_SCOPE, assert_historical_cohort, check_ids, check_labels,
                        check_order, check_prob)


def digest_file(path):
    digest = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_feature_file(path, manifest_path, extractor, metadata=None, *, exploratory=False, manuscript_new=False, return_provenance=False):
    with np.load(path, allow_pickle=False) as z:
        X = z["X"]
        method_tag = str(z["method"].item()) if "method" in z else None
        split_tag = str(z["split"].item()) if "split" in z else None
        extractor_tag = str(z["feature_extractor"].item()) if "feature_extractor" in z else None
        y = z["y"] if "y" in z else None
        ids = z["sample_ids"] if "sample_ids" in z else None
        key = "reference_manifest_file_sha256" if "reference_manifest_file_sha256" in z else None
        manifest_hash = str(z[key].item()) if key else None
        canonical_hash = str(z["manifest_sha256"].item()) if "manifest_sha256" in z else None
        matrix_hash = str(z["matrix_sha256"].item()) if "matrix_sha256" in z else None
        if extractor_tag is not None and extractor_tag != extractor:
            raise ValueError("Cache extractor differs from fitted run")
        if "class_names" in z:
            check_order(z)
    if manuscript_new:
        if (method_tag != "manuscript" or split_tag != "test" or extractor_tag != extractor
                or y is None or ids is None or not manifest_path or not manifest_hash or not matrix_hash):
            raise ValueError("New manuscript inference requires its tagged test features, IDs, labels, "
                             "digests and matching manifest")
    elif method_tag == "manuscript":
        raise ValueError("Use --manuscript-new for features produced by the new manuscript method")
    if X.ndim != 2 or not len(X) or X.dtype != np.float32 or not np.isfinite(X).all():
        raise ValueError("Expected finite nonempty float32 2D raw feature matrix")
    if X.shape[1] != DIMS[extractor]:
        raise ValueError("Feature width disagrees with the fitted backbone")
    observed_matrix = sha256(np.ascontiguousarray(X)).hexdigest()
    if matrix_hash and observed_matrix != matrix_hash:
        raise ValueError("Raw feature matrix SHA256 differs from cache metadata")
    if manifest_path:
        contents = manifest_path.read_bytes()
        supplied_manifest_hash = sha256(contents).hexdigest()
        if manifest_hash and supplied_manifest_hash != manifest_hash:
            raise ValueError("Feature archive's raw-file manifest SHA256 differs from supplied manifest")
        manifest = json.loads(contents.decode("utf-8-sig"))
        if manuscript_new and (manifest.get("method"), manifest.get("split"), manifest.get("extractor")) != (
                "manuscript", "test", extractor):
            raise ValueError("New manuscript feature manifest does not declare the matching method, test split, and extractor")
        canonical_manifest = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        if not manifest_hash and canonical_hash:
            if canonical_manifest != canonical_hash:
                raise ValueError("Legacy canonical manifest hash differs from supplied manifest")
        if ids is None and (not (manifest_hash or canonical_hash) or not matrix_hash):
            raise ValueError("ID-less cache requires verified manifest and matrix digests")
        if tuple(manifest["class_names"]) != CODE:
            raise ValueError("Manifest class order does not match model code order")
        raw_ids = [s["sample_id"] for s in manifest["samples"]]
        raw_labels = [s["label"] for s in manifest["samples"]]
        if any(not isinstance(i, str) or not i.strip() for i in raw_ids):
            raise ValueError("Manifest IDs must be nonempty strings before NumPy conversion")
        if any(type(label) is not int for label in raw_labels):
            raise ValueError("Manifest labels must be JSON integers before NumPy conversion")
        m_ids = np.asarray(raw_ids)
        m_y = np.asarray(raw_labels)
        check_ids(m_ids, len(X))
        check_labels(m_y, len(X))
        if ids is not None and not np.array_equal(ids, m_ids):
            raise ValueError("Feature IDs disagree with manifest order")
        if y is not None and not np.array_equal(y, m_y):
            raise ValueError("Feature labels disagree with manifest")
        ids, y = m_ids, m_y
    if ids is None:
        raise ValueError("Missing sample_ids. Supply the verified ordered manifest for this cache.")
    check_ids(ids, len(X))
    if y is not None:
        check_labels(y, len(X))
    # Cached archive metadata carries the same known cohort hashes even when
    # no external manifest is needed. Old ConvNeXt caches omit a backbone tag.
    cohort_digests = {h for h in (manifest_hash, canonical_hash) if h}
    if manifest_path:
        cohort_digests.update((supplied_manifest_hash, canonical_manifest))
    inputs = (metadata or {}).get("input_hashes", {})
    expected = {p["matrix_sha256"] for p in inputs.values() if isinstance(p, dict)
                and p.get("manifest_sha256") in cohort_digests and p.get("matrix_sha256")}
    if expected and (len(expected) != 1 or observed_matrix not in expected):
        raise ValueError("Feature matrix is not the one recorded for this backbone and manifest")
    known = next((key for key, digest in PAPER_MATRIX_SHA256.items() if digest == observed_matrix), None)
    if known is not None and known[0] != extractor:
        raise ValueError("This is an archived feature matrix from a different backbone")
    scope = "exploratory_unverified"
    if known is not None and y is not None:
        row_bytes = json.dumps(list(zip(ids.tolist(), y.tolist())), ensure_ascii=False,
                               separators=(",", ":")).encode("utf-8")
        if sha256(row_bytes).hexdigest() != PAPER_ORDER_SHA256[known[1]]:
            raise ValueError("The archived matrix has the wrong ordered case IDs or labels")
        scope = "verified_archived_input"
    if manuscript_new:
        # Keep the original held-out image membership and order, but treat
        # features, fitted weights and outcomes as newly generated.
        assert_historical_cohort(y, ids)
        scope = MANUSCRIPT_SCOPE
    if scope != "verified_archived_input" and not (exploratory or manuscript_new):
        raise ValueError("Feature matrix/ordered cohort is not an authoritative archive input; "
                         "use --exploratory-input only for an explicitly unverified research run")
    provenance = {"input_provenance": np.asarray(scope), "feature_extractor": np.asarray(extractor),
                  "feature_matrix_sha256": np.asarray(observed_matrix),
                  "feature_split": np.asarray("test" if manuscript_new else
                                             known[1] if scope == "verified_archived_input" else "unverified")}
    if manuscript_new:
        provenance["study_method"] = np.asarray(MANUSCRIPT_METHOD)
    return (X, y, ids, provenance) if return_provenance else (X, y, ids)


def configuration(run_dir, extractor, head, metadata=None):
    if metadata is None:
        metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8-sig"))
    config = metadata.get("configuration", metadata)
    recorded_head = config.get("classifier", config.get("model"))
    recorded_ext = config.get("extractor", config.get("feature_extractor"))
    aliases = {"convnext-base": "convnext", "convnext": "convnext",
               "dinov3": "dino", "dino": "dino", "swinv2": "swin", "swin": "swin"}
    if isinstance(recorded_ext, str):
        recorded_ext = aliases.get(recorded_ext.lower())
    if extractor is not None and recorded_ext is not None and extractor != recorded_ext:
        raise ValueError("--extractor disagrees with saved run metadata")
    if head is not None and recorded_head is not None and head != recorded_head:
        raise ValueError("--head disagrees with saved run metadata")
    extractor, head = extractor or recorded_ext, head or recorded_head
    if extractor not in {"convnext", "dino", "swin"} or head not in {
            "SVM", "MLP", "Logistic_Regression", "Extra_Trees", "CatBoost", "XGBoost", "K_NN"}:
        raise ValueError("Unsupported or unidentified paper model; check run metadata")
    raw = extractor == "convnext" and head == "SVM"
    for k in ("raw_features", "uses_raw_features", "raw_input"):
        if k in config and config[k] is not raw:
            raise ValueError("Raw-feature input flag disagrees with manuscript recipe")
    if "class_names" in config and tuple(config["class_names"]) != CODE:
        raise ValueError("Model metadata has the wrong class order")
    return extractor, head, raw


def verify_class_order(model):
    if not np.array_equal(np.asarray(model.classes_), np.arange(3)):
        raise ValueError("Saved model probability classes are not [0,1,2]")


def load_model(run, head, raw, feature_dim):
    if head == "MLP":
        import torch
        from torch import nn
        torch.set_num_threads(2)

        class MammographyMLP(nn.Module):
            def __init__(self, h, drop):
                super().__init__()
                self.classifier = nn.Sequential(
                    nn.Linear(feature_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop),
                    nn.Linear(h, h // 2), nn.BatchNorm1d(h // 2), nn.ReLU(), nn.Dropout(drop),
                    nn.Linear(h // 2, 3))

            def forward(self, x):
                return self.classifier(x)

        state = torch.load(run / "final_model.pt", map_location="cpu", weights_only=True)
        par = state["params"]
        if (tuple(state["class_names"]) != CODE or par["input_dim"] != feature_dim
                or par.get("output_dim", 3) != 3):
            raise ValueError("MLP inputs or output classes disagree with checkpoint metadata")
        m = MammographyMLP(par["hidden_dim"], par["dropout"]).eval()
        m.load_state_dict(state["model"], strict=True)

        def predict(X):
            with torch.inference_mode():
                return torch.softmax(m(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))), 1).numpy()

        return predict
    import joblib
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    m = joblib.load(run / "final_model.joblib")
    verify_class_order(m)
    if raw:
        if not isinstance(m, CalibratedClassifierCV) or not m.calibrated_classifiers_:
            raise ValueError("ConvNeXt SVM requires the saved calibrated pipeline, not the raw SVM")
        for calibrated in m.calibrated_classifiers_:
            est = calibrated.estimator
            if (not isinstance(est, Pipeline)
                    or not isinstance(est.named_steps.get("scaler"), StandardScaler)):
                raise ValueError("ConvNeXt SVM must contain its fitted StandardScaler")
    return m.predict_proba


def verify_artifact_hash(run_dir, name, expected):
    if expected is not None and digest_file(run_dir / name) != expected:
        raise ValueError(f"{name} SHA256 differs from run metadata")


def enclosing_release_root(script=None):
    code_dir = Path(script or __file__).resolve().parent
    named_release = next((p for p in (code_dir, *code_dir.parents)
                          if p.name.casefold().replace("_", " ") == "final send"), None)
    if named_release is not None:
        return named_release
    # In a portable release, peer documents and library files live next to codes/.
    return code_dir.parent if code_dir.name.casefold() in {"codes", "code"} else code_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Verified ordered JSON manifest for a legacy cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extractor", choices=("convnext", "dino", "swin"))
    parser.add_argument("--head")
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--exploratory-input", action="store_true",
                       help="Allow unverified non-archive research features; output is explicitly marked unverified")
    route.add_argument("--method", choices=("manuscript",),
                       help="Use newly extracted manuscript-method test features and a freshly fitted manuscript-method run")
    route.add_argument("--manuscript-new", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, help="Override the archived batch size (MLP 4096; others 1024)")
    parser.add_argument("--trust-artifacts", action="store_true",
                        help="Required: joblib can execute code on load; only use own trusted model and scaler")
    args = parser.parse_args()
    args.manuscript_new = args.manuscript_new or args.method == "manuscript"
    if not args.trust_artifacts or (args.batch_size is not None and args.batch_size < 1):
        parser.error("--trust-artifacts and a positive --batch-size are required")
    if args.output.suffix.lower() != ".npz" or args.output.exists():
        parser.error("--output must be a new .npz file")
    if any(part.casefold().replace("_", " ") == "final send" for part in args.output.resolve().parts):
        parser.error("Row-level predictions are private; use a scratch folder outside Final Send")
    if args.output.resolve().is_relative_to(enclosing_release_root()):
        parser.error("Row-level predictions must stay outside the submission root, including portable releases")
    metadata = json.loads((args.run_dir / "run_metadata.json").read_text(encoding="utf-8-sig"))
    extractor, head, raw = configuration(args.run_dir, args.extractor, args.head, metadata)
    recorded_method = metadata.get("study_method")
    if args.manuscript_new:
        cfg = metadata.get("configuration", {})
        if (recorded_method != MANUSCRIPT_METHOD or cfg.get("protocol_version") != MANUSCRIPT_METHOD
                or metadata.get("artifact_schema") != "paper_codes_training_v1"
                or metadata.get("status") != "completed"
                or not metadata.get("model_sha256") or not metadata.get("scaler_sha256")):
            raise ValueError("New manuscript inference requires a completed, hash-recorded fitted run of the same method")
    elif recorded_method == MANUSCRIPT_METHOD:
        raise ValueError("Use --manuscript-new with the newly fitted manuscript-method model")
    verify_artifact_hash(args.run_dir, "final_model.pt" if head == "MLP" else "final_model.joblib",
                         metadata.get("model_sha256"))
    cfg = metadata.get("configuration", {})
    input_hashes = metadata.get("input_hashes", {})
    fresh = (metadata.get("artifact_schema") == "paper_codes_training_v1" or "actual_versions" in cfg
             or {"features", "manifest", "parameters"} <= input_hashes.keys())
    scaler_digest = metadata.get("scaler_sha256")
    if fresh and not scaler_digest:
        raise ValueError("Fresh refit metadata must record the fitted scaler SHA256")
    if not raw or fresh:
        verify_artifact_hash(args.run_dir, "scaler.joblib", scaler_digest)
    X, y, ids, provenance = read_feature_file(
        args.features, args.manifest, extractor, metadata, exploratory=args.exploratory_input, manuscript_new=args.manuscript_new,
        return_provenance=True)
    import joblib
    scaler = None if raw else joblib.load(args.run_dir / "scaler.joblib")
    predict = load_model(args.run_dir, head, raw, X.shape[1])
    batch_size = args.batch_size or (4096 if head == "MLP" else 1024)
    chunks = []
    for i in range(0, len(X), batch_size):
        rows = X[i:i + batch_size]
        if scaler is not None:
            rows = scaler.transform(rows).astype(np.float32, copy=False)
        chunks.append(np.asarray(predict(rows), dtype=np.float64))
    p = np.concatenate(chunks)
    check_prob(p, len(X))
    bundle = dict(sample_ids=ids, y_pred=p.argmax(1), probabilities=p,
                  class_names=np.asarray(CODE), class_ids=np.arange(3), **provenance)
    if y is not None:
        bundle["y_true"] = y
    with args.output.open("xb") as f:
        np.savez_compressed(f, **bundle)


if __name__ == "__main__":
    main()
