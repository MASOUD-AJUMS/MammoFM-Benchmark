"""Recompute retrospective mammography study metrics; never fits or calibrates a model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

CODE = ("Benign", "Malignant", "Normal")
MANUSCRIPT_METHOD = "manuscript_described_new_v1"
MANUSCRIPT_SCOPE = "manuscript_described_new_not_historical"
PAPER = ("Normal", "Benign", "Malignant")
COLS = (2, 0, 1)
MAP = np.array([1, 2, 0])
# From the authoritative DINO test manifest, not from scorer predictions or aggregate metrics:
# SHA256 of compact UTF-8 JSON [[sample_id, code_label], ...] in manifest order.
TEST_COHORT_SHA256 = "6a99ec2c54b40fadc80f8c5ce03fe4ba4d2a71cdc08aff4db1dbc676137ddce5"
TEST_COUNTS = (1124, 1441, 1881)
BACKBONES = ("convnext", "dino", "swin")
HEADS = ("SVM", "MLP", "Logistic_Regression", "Extra_Trees", "CatBoost", "XGBoost", "K_NN")


def check_prob(p, n):
    if (p.shape != (n, 3) or n == 0 or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(1), 1, atol=1e-5, rtol=0)):
        raise ValueError("Invalid Nx3 probability matrix")


def check_labels(y, n):
    if y.shape != (n,) or not np.issubdtype(y.dtype, np.integer) or not np.isin(y, (0, 1, 2)).all():
        raise ValueError("Expected integer labels 0, 1, 2")
    return y


def check_ids(ids, n):
    if (ids.shape != (n,) or ids.dtype.kind != "U" or np.any(np.char.strip(ids) == "")
            or len(set(ids)) != n):
        raise ValueError("Expected unique, nonempty Unicode sample_ids")
    return ids


def check_order(z):
    if tuple(z["class_names"].tolist()) != CODE:
        raise ValueError("Expected class order Benign, Malignant, Normal")
    if "class_ids" in z and not np.array_equal(z["class_ids"], np.arange(3)):
        raise ValueError("Expected class_ids [0,1,2]")


def load(path, *, manuscript_new=False):
    with np.load(path, allow_pickle=False) as z:
        check_order(z)
        method = str(z["study_method"].item()) if "study_method" in z else None
        scope = str(z["input_provenance"].item()) if "input_provenance" in z else None
        if manuscript_new:
            split = str(z["feature_split"].item()) if "feature_split" in z else None
            if (method, scope, split) != (MANUSCRIPT_METHOD, MANUSCRIPT_SCOPE, "test"):
                raise ValueError("New manuscript validation requires fresh manuscript-method test predictions")
        elif method == MANUSCRIPT_METHOD or scope == MANUSCRIPT_SCOPE:
            raise ValueError("New manuscript-method predictions require --method manuscript; they are not historical")
        p = z["probabilities"].astype(np.float64, copy=False)
        check_prob(p, len(p))
        y = check_labels(z["y_true"], len(p))
        pred = check_labels(z["y_pred"], len(p))
        if not np.array_equal(pred, p.argmax(1)):
            raise ValueError("Saved labels disagree with probability argmax in original code order")
        ids = check_ids(z["sample_ids"], len(p))
        return y, pred, p, ids


def metrics(data):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                                 confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score)

    y0, pred0, p0, _ = data
    y, pred, p = MAP[y0], MAP[pred0], p0[:, COLS]
    cm = confusion_matrix(y, pred, labels=range(3))
    f1 = f1_score(y, pred, labels=range(3), average=None, zero_division=0)
    auc = [float(roc_auc_score(y == i, p[:, i])) if 0 < (y == i).sum() < len(y) else None
           for i in range(3)]
    result = {k: float(v) for k, v in zip(("F1_class0", "F1_class1", "F1_class2"), f1)}
    result.update(Accuracy=float(accuracy_score(y, pred)),
                  F1_macro=float(f1_score(y, pred, labels=range(3), average="macro", zero_division=0)),
                  AUC_macro=float(np.mean(auc)) if None not in auc else None)
    conf = p0.max(1)
    correct = pred0 == y0
    bin_id = np.minimum((conf * 15).astype(int), 14)
    ece = sum(float(mask.mean() * abs(correct[mask].mean() - conf[mask].mean()))
              for i in range(15) if (mask := bin_id == i).any())
    kappa = cohen_kappa_score(y, pred) if len(np.unique(np.r_[y, pred])) > 1 else None
    result.update(n_samples=len(y), class_names=list(PAPER), confusion_matrix=cm.tolist(),
                  balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                  mcc=float(matthews_corrcoef(y, pred)), cohen_kappa=None if kappa is None else float(kappa),
                  multiclass_brier=float(((p - np.eye(3)[y]) ** 2).sum(1).mean()), ece_15=ece,
                  ece_tie_order="saved predictor code order (Benign, Malignant, Normal)",
                  per_class={name: {"auc_ovr": auc[i],
                                    "sensitivity": float(cm[i,i] / cm[i].sum()) if cm[i].sum() else None,
                                    "specificity": float((cm.sum()-cm[i].sum()-cm[:,i].sum()+cm[i,i]) /
                                                         (cm.sum()-cm[i].sum())) if cm.sum() != cm[i].sum() else None}
                             for i, name in enumerate(PAPER)})
    return result


def compare(actual, reference, tolerance):
    y, pred, p, ids = actual
    ry, rp, rprob, rids = reference
    if set(ids) != set(rids):
        raise ValueError("Sample membership differs; cannot compare paired results")
    idx = {item: i for i, item in enumerate(rids)}
    ix = np.array([idx[item] for item in ids])
    if not np.array_equal(y, ry[ix]):
        raise ValueError("True labels disagree for matched IDs")
    d = float(np.max(np.abs(p - rprob[ix])))
    disagree = int(np.sum(pred != rp[ix]))
    return {"aligned_samples": len(ids), "max_abs_probability_difference": d,
            "prediction_disagreements": disagree, "tolerance": tolerance,
            "matches": disagree == 0 and d <= tolerance}


def assert_historical_cohort(y, ids):
    check_labels(y, sum(TEST_COUNTS))
    check_ids(ids, len(y))
    if tuple(np.bincount(y, minlength=3)) != TEST_COUNTS:
        raise ValueError("Archived label counts differ from the original held-out image cohort")
    payload = json.dumps(list(zip(ids.tolist(), y.tolist())), ensure_ascii=False, separators=(",", ":"))
    if sha256(payload.encode("utf-8")).hexdigest() != TEST_COHORT_SHA256:
        raise ValueError("The ordered ID/label cohort fingerprint differs from the original test manifest")


def historical(root, reference_file, tolerance):
    reference = json.loads(_PAPER_METRICS_JSON if reference_file is None else reference_file.read_text(encoding="utf-8-sig"))
    result = {}
    deltas = {}
    expected_keys = {f"{ext}_{head}" for ext in BACKBONES for head in HEADS}
    if set(reference) != expected_keys:
        raise ValueError("Reference metrics JSON must contain the 21 manuscript combinations")
    baseline = None
    for ext in BACKBONES:
        for head in HEADS:
            name = f"{ext}_{head}"
            src = root / ext / ext / head / "final_training" / "test_predictions.npz"
            data = load(src)
            if baseline is None:
                assert_historical_cohort(data[0], data[3])
                baseline = (data[0], data[3])
            elif not np.array_equal(data[3], baseline[1]) or not np.array_equal(data[0], baseline[0]):
                raise ValueError(f"{name}: archived case IDs or labels differ from the shared test order")
            result[name] = m = metrics(data)
            expected = reference[name]
            keys = ("Accuracy", "F1_macro", "AUC_macro", "F1_class0", "F1_class1", "F1_class2")
            if set(expected) != set(keys) or any(m[k] is None or not np.isfinite(expected[k]) for k in keys):
                raise ValueError(f"{name}: wrong reference keys, values, or undefined metric")
            deltas[name] = {k: abs(m[k] - expected[k]) for k in keys}
    max_delta = max(d for entry in deltas.values() for d in entry.values())
    return {"models": result, "archive_cohort_verified": True,
            "archive_cohort_sha256": TEST_COHORT_SHA256, "archive_class_counts_in_code_order": list(TEST_COUNTS),
            "paper_metric_absolute_deltas": deltas,
            "max_paper_metric_absolute_delta": max_delta, "matches_archived_paper_metrics": max_delta <= tolerance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predictions", type=Path)
    mode.add_argument("--historical-root", type=Path)
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--method", choices=("manuscript",),
                       help="Score a fresh manuscript-method run without historical comparison or equivalence")
    route.add_argument("--manuscript-new", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--paper-metrics-json", type=Path)
    parser.add_argument("--reference", type=Path, help="Reference NPZ for ID-aligned prediction parity")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-statistics", type=Path, help="Optional new folder for archived bootstrap, tests and plots")
    parser.add_argument("--historical-figures", type=Path, help="Optional new folder for archived ROC/confusion plots")
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    manuscript_new = args.manuscript_new or args.method == "manuscript"
    if manuscript_new and (args.historical_root or args.reference or args.paper_metrics_json
                           or args.historical_statistics or args.historical_figures):
        parser.error("New manuscript-method evaluation cannot be combined with archive inputs or reference parity")
    if not np.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol must be finite and nonnegative")
    if args.historical_root:
        if args.reference:
            parser.error("--historical-root does not take --reference")
        result = historical(args.historical_root, args.paper_metrics_json, args.atol)
        success = result["matches_archived_paper_metrics"]
        if success and args.historical_statistics:
            stats = _embedded_report("statistics")
            stats.run(args.historical_root, args.historical_statistics)
        if success and args.historical_figures:
            figures = _embedded_report("figures")
            figures.run(args.historical_root, args.historical_figures)
    else:
        if args.paper_metrics_json or args.historical_statistics or args.historical_figures:
            parser.error("Archived study options require --historical-root")
        data = load(args.predictions, manuscript_new=manuscript_new)
        if manuscript_new:
            assert_historical_cohort(data[0], data[3])
        result = metrics(data)
        result["archive_cohort_verified"] = False
        if manuscript_new:
            result["test_identity_matches_original"] = True
            result["study_method"] = MANUSCRIPT_METHOD
            result["input_provenance"] = MANUSCRIPT_SCOPE
            result["scoring_mode"] = "New manuscript-method test analysis; not a replay or validation of the published scores."
        else:
            result["scoring_mode"] = "Standalone scoring with caller-supplied predictions; cohort is not verified against the study archive."
        success = True
        if args.reference:
            result["reference_parity"] = compare(data, load(args.reference), args.atol)
            success = result["reference_parity"]["matches"]
    result["scope"] = "Retrospective image-level research; patient independence not verified. Not clinical validation."
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return 0 if success else 2


# The original numeric reference and archival report logic, bundled verbatim.
_PAPER_METRICS_JSON = '{\n  "convnext_SVM": {\n    "Accuracy": 0.8184885290148448,\n    "F1_macro": 0.7878782413939384,\n    "AUC_macro": 0.9315927697639163,\n    "F1_class0": 0.9013463892288862,\n    "F1_class1": 0.6590538336052202,\n    "F1_class2": 0.8032345013477089\n  },\n  "convnext_MLP": {\n    "Accuracy": 0.8351327035537562,\n    "F1_macro": 0.814140284825263,\n    "AUC_macro": 0.9612347261393793,\n    "F1_class0": 0.9253353581371805,\n    "F1_class1": 0.7219917012448133,\n    "F1_class2": 0.7950937950937951\n  },\n  "convnext_Logistic_Regression": {\n    "Accuracy": 0.8047683310841206,\n    "F1_macro": 0.7794669561799874,\n    "AUC_macro": 0.9343586467932529,\n    "F1_class0": 0.9140946502057613,\n    "F1_class1": 0.6663466154584734,\n    "F1_class2": 0.7579596028757275\n  },\n  "convnext_Extra_Trees": {\n    "Accuracy": 0.7629329734592892,\n    "F1_macro": 0.7064012184248579,\n    "AUC_macro": 0.9165529010633291,\n    "F1_class0": 0.8924813959455992,\n    "F1_class1": 0.48578811369509045,\n    "F1_class2": 0.7409341456338845\n  },\n  "convnext_CatBoost": {\n    "Accuracy": 0.8085919928025191,\n    "F1_macro": 0.7838989042114505,\n    "AUC_macro": 0.9362319947641874,\n    "F1_class0": 0.905284656624968,\n    "F1_class1": 0.6742687159147248,\n    "F1_class2": 0.7721433400946586\n  },\n  "convnext_XGBoost": {\n    "Accuracy": 0.7748538011695907,\n    "F1_macro": 0.7421157133922991,\n    "AUC_macro": 0.9173192174898167,\n    "F1_class0": 0.8982833717653087,\n    "F1_class1": 0.5991778006166495,\n    "F1_class2": 0.7288859677949392\n  },\n  "convnext_K_NN": {\n    "Accuracy": 0.7928475033738192,\n    "F1_macro": 0.7672297074028851,\n    "AUC_macro": 0.942317034188182,\n    "F1_class0": 0.8935103983963919,\n    "F1_class1": 0.663080684596577,\n    "F1_class2": 0.7450980392156863\n  },\n  "dino_SVM": {\n    "Accuracy": 0.8306342780026991,\n    "F1_macro": 0.8088464977752969,\n    "AUC_macro": 0.9492182758232848,\n    "F1_class0": 0.9235098490662573,\n    "F1_class1": 0.7117675083373035,\n    "F1_class2": 0.7912621359223301\n  },\n  "dino_MLP": {\n    "Accuracy": 0.8540260908681961,\n    "F1_macro": 0.8300122087976941,\n    "AUC_macro": 0.9674062604092216,\n    "F1_class0": 0.9310694374049671,\n    "F1_class1": 0.7189272821041774,\n    "F1_class2": 0.8400399068839375\n  },\n  "dino_Logistic_Regression": {\n    "Accuracy": 0.8364822312190733,\n    "F1_macro": 0.8150683368136039,\n    "AUC_macro": 0.9534453486525843,\n    "F1_class0": 0.9225641025641026,\n    "F1_class1": 0.7166504381694255,\n    "F1_class2": 0.8059904697072838\n  },\n  "dino_Extra_Trees": {\n    "Accuracy": 0.7757534862798021,\n    "F1_macro": 0.7295369652514997,\n    "AUC_macro": 0.9299046460568969,\n    "F1_class0": 0.8906923662186153,\n    "F1_class1": 0.5448992058643861,\n    "F1_class2": 0.7530193236714976\n  },\n  "dino_CatBoost": {\n    "Accuracy": 0.8171390013495277,\n    "F1_macro": 0.7940555154516947,\n    "AUC_macro": 0.9453422857025483,\n    "F1_class0": 0.9079251090023083,\n    "F1_class1": 0.6902038786673297,\n    "F1_class2": 0.784037558685446\n  },\n  "dino_XGBoost": {\n    "Accuracy": 0.8092667566351777,\n    "F1_macro": 0.7821819201353745,\n    "AUC_macro": 0.9436221816608379,\n    "F1_class0": 0.9138938277876556,\n    "F1_class1": 0.6646736422521176,\n    "F1_class2": 0.76797829036635\n  },\n  "dino_K_NN": {\n    "Accuracy": 0.8200629779577148,\n    "F1_macro": 0.7959854963357224,\n    "AUC_macro": 0.9488277233481108,\n    "F1_class0": 0.9065743944636678,\n    "F1_class1": 0.6980664352999504,\n    "F1_class2": 0.783315659243549\n  },\n  "swin_SVM": {\n    "Accuracy": 0.799370220422852,\n    "F1_macro": 0.7705126756865859,\n    "AUC_macro": 0.9301568087372235,\n    "F1_class0": 0.8942307692307693,\n    "F1_class1": 0.6410788381742739,\n    "F1_class2": 0.7762284196547145\n  },\n  "swin_MLP": {\n    "Accuracy": 0.8162393162393162,\n    "F1_macro": 0.7745593382758998,\n    "AUC_macro": 0.9582277573700361,\n    "F1_class0": 0.9036820287734699,\n    "F1_class1": 0.6073361395069152,\n    "F1_class2": 0.8126598465473146\n  },\n  "swin_Logistic_Regression": {\n    "Accuracy": 0.8027440395861448,\n    "F1_macro": 0.7761689132143798,\n    "AUC_macro": 0.9276090770385328,\n    "F1_class0": 0.9127757824525398,\n    "F1_class1": 0.6553890768487192,\n    "F1_class2": 0.7603418803418803\n  },\n  "swin_Extra_Trees": {\n    "Accuracy": 0.7390913180386864,\n    "F1_macro": 0.6841536127692619,\n    "AUC_macro": 0.9107429506458256,\n    "F1_class0": 0.870136698212408,\n    "F1_class1": 0.46433203631647213,\n    "F1_class2": 0.7179921037789058\n  },\n  "swin_CatBoost": {\n    "Accuracy": 0.7813765182186235,\n    "F1_macro": 0.755336620217221,\n    "AUC_macro": 0.9201707889043734,\n    "F1_class0": 0.8924281984334204,\n    "F1_class1": 0.635774788241156,\n    "F1_class2": 0.7378068739770868\n  },\n  "swin_XGBoost": {\n    "Accuracy": 0.7795771479982007,\n    "F1_macro": 0.7521565674255978,\n    "AUC_macro": 0.9207280665209208,\n    "F1_class0": 0.8961038961038961,\n    "F1_class1": 0.628287841191067,\n    "F1_class2": 0.7320779649818302\n  },\n  "swin_K_NN": {\n    "Accuracy": 0.7874493927125507,\n    "F1_macro": 0.7576642908705443,\n    "AUC_macro": 0.9345471737435108,\n    "F1_class0": 0.8873702860035434,\n    "F1_class1": 0.6264308012486993,\n    "F1_class2": 0.7591917853593906\n  }\n}'
_EMBEDDED_REPORTS = {'statistics': '"""Statistical and clinical analysis of the 21 final models (test set only, from saved predictions).\n\nOutputs -> outputs/paper_update/stats/\n  bootstrap_ci.csv        point estimate + 95% percentile CI (2,000 image-level resamples, seed 42)\n  mcnemar_vs_best.csv     exact McNemar test, best configuration vs the other 20, Holm-adjusted\n  delong_top.csv          DeLong tests of per-class AUC among the top-3 configurations, Holm-adjusted\n  calibration.csv         multiclass Brier score and top-label ECE (15 equal-width bins)\n  operating_points.csv    \'Malignant vs Rest\' and \'Abnormal vs Normal\': sensitivity at 90%/95% specificity\n                          (with bootstrap CI) and rule-out of Normal cases at 99% abnormal sensitivity\n  fig_reliability.png, fig_dca.png\nPatient identifiers are not available, so resampling is done at the image level.\nPaper class order: 0 Normal, 1 Benign, 2 Malignant.\n"""\nimport itertools\nimport json\nfrom pathlib import Path\n\nimport matplotlib\n\nmatplotlib.use("Agg")\nimport matplotlib.pyplot as plt  # noqa: E402\nimport numpy as np  # noqa: E402\nfrom scipy.stats import binomtest, norm  # noqa: E402\nfrom sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402\n\nROOT = None\nOUT = None\nEXT = {"dino": "DINOv3", "convnext": "ConvNeXt", "swin": "SwinV2"}\nCLF = ["SVM", "MLP", "Logistic_Regression", "Extra_Trees", "CatBoost", "XGBoost", "K_NN"]\nNAMES = ["Normal", "Benign", "Malignant"]\nCODE_TO_PAPER = np.array([1, 2, 0])  # code labels (0 Benign, 1 Malignant, 2 Normal) -> paper order\nPAPER_COLS = [2, 0, 1]               # probability columns in paper order\nB, SEED = 2000, 42\n\n\nfrom validation import load as load_verified\n\n\ndef run(root, out):\n    """Run the archived image-level analysis only after pairing all original rows."""\n    global ROOT, OUT\n    ROOT, OUT = root, out\n    if OUT.exists():\n        raise FileExistsError("Historical statistics require a fresh output directory")\n    main()\n\n\ndef load(e, c):\n    y, pred, prob, ids = load_verified(ROOT / e / e / c / "final_training" / "test_predictions.npz")\n    return CODE_TO_PAPER[y], CODE_TO_PAPER[pred], prob[:, PAPER_COLS], ids\n\n\ndef cm_metrics(y, p):\n    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3).astype(float)\n    n, tp = cm.sum(), np.diag(cm)\n    rows, cols = cm.sum(1), cm.sum(0)\n    rec = np.divide(tp, rows, out=np.zeros(3), where=rows > 0)\n    prec = np.divide(tp, cols, out=np.zeros(3), where=cols > 0)\n    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)\n    spec = (n - rows - cols + tp) / (n - rows)\n    acc = tp.sum() / n\n    pe = (rows * cols).sum() / n ** 2\n    kappa = (acc - pe) / (1 - pe)\n    mcc = (tp.sum() * n - (cols * rows).sum()) / np.sqrt((n ** 2 - (cols ** 2).sum()) * (n ** 2 - (rows ** 2).sum()))\n    out = {"accuracy": acc, "balanced_accuracy": rec.mean(), "macro_f1": f1.mean(), "mcc": mcc, "cohen_kappa": kappa}\n    for k, name in enumerate(NAMES):\n        out[f"f1_{name}"], out[f"sensitivity_{name}"], out[f"specificity_{name}"] = f1[k], rec[k], spec[k]\n    return out\n\n\ndef auc_metrics(y, prob):\n    return {f"auc_{name}": roc_auc_score(y == k, prob[:, k]) for k, name in enumerate(NAMES)}\n\n\n# ---------------------------------------------------------------- DeLong (Sun & Xu fast algorithm)\ndef _midrank(x):\n    order = np.argsort(x)\n    xs = x[order]\n    n, ranks, i = len(x), np.zeros(len(x)), 0\n    while i < n:\n        j = i\n        while j < n and xs[j] == xs[i]:\n            j += 1\n        ranks[i:j] = 0.5 * (i + j - 1) + 1\n        i = j\n    out = np.empty(n)\n    out[order] = ranks\n    return out\n\n\ndef delong(y_bin, s1, s2):\n    """Two-sided p-value for H0: AUC(s1) == AUC(s2) on the same cases."""\n    pos, neg = s1[y_bin], s1[~y_bin]\n    m, n = y_bin.sum(), (~y_bin).sum()\n    aucs, v10, v01 = [], [], []\n    for s in (s1, s2):\n        sp, sn = s[y_bin], s[~y_bin]\n        tx, ty, tz = _midrank(sp), _midrank(sn), _midrank(np.concatenate([sp, sn]))\n        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))\n        v10.append((tz[:m] - tx) / n)\n        v01.append(1 - (tz[m:] - ty) / m)\n    del pos, neg\n    v10, v01 = np.array(v10), np.array(v01)\n    cov = np.cov(v10) / m + np.cov(v01) / n\n    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]\n    difference = aucs[0] - aucs[1]\n    if var <= 0:\n        # Exact ties carry no evidence of a difference. A nonzero difference\n        # with degenerate variance has no usable normal-approximation p-value.\n        return aucs[0], aucs[1], 1.0 if np.isclose(difference, 0, atol=1e-14, rtol=0) else np.nan\n    z = difference / np.sqrt(var)\n    return aucs[0], aucs[1], float(2 * norm.sf(abs(z)))\n\n\ndef holm(pvals):\n    order = np.flatnonzero(np.isfinite(pvals))\n    order = order[np.argsort(pvals[order])]\n    adj, running = np.full(len(pvals), np.nan), 0.0\n    for rank, i in enumerate(order):\n        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))\n        adj[i] = running\n    return adj\n\n\ndef ece(y, prob, bins=15):\n    conf, correct = prob.max(1), prob.argmax(1) == y\n    idx = np.minimum((conf * bins).astype(int), bins - 1)\n    return sum((idx == b).mean() * abs(correct[idx == b].mean() - conf[idx == b].mean())\n               for b in range(bins) if (idx == b).any())\n\n\ndef sens_at_spec(y_bin, score, spec):\n    fpr, tpr, _ = roc_curve(y_bin, score)\n    return tpr[fpr <= 1 - spec + 1e-12].max()\n\n\ndef rule_out(y_abn, score_abn, target_sens=0.99):\n    """Threshold keeping >= target sensitivity for abnormal cases; share of Normal cases below it."""\n    thr = np.sort(score_abn[y_abn])[int(np.floor((1 - target_sens) * y_abn.sum()))]\n    ruled_out_normals = (score_abn[~y_abn] < thr).mean()\n    sens = (score_abn[y_abn] >= thr).mean()\n    return thr, sens, ruled_out_normals\n\n\ndef net_benefit(y_bin, score, pts):\n    n = len(y_bin)\n    return np.array([((score >= t) & y_bin).sum() / n - ((score >= t) & ~y_bin).sum() / n * t / (1 - t) for t in pts])\n\n\ndef main():\n    OUT.mkdir(parents=True, exist_ok=True)\n    rng = np.random.default_rng(SEED)\n    data_raw = {(e, c): load(e, c) for e in EXT for c in CLF}\n    y0, _, _, ids0 = next(iter(data_raw.values()))\n    for y, _, _, ids in data_raw.values():\n        if not np.array_equal(ids, ids0) or not np.array_equal(y, y0):\n            raise ValueError("Archived arrays lack identical row-level ID/label order; paired replay refused")\n    data = {k: v[:3] for k, v in data_raw.items()}\n    n = len(next(iter(data.values()))[0])\n    idx = rng.integers(0, n, (B, n))\n\n    # 1. bootstrap CIs for all metrics, all 21 models\n    rows = []\n    for (e, c), (y, p, prob) in data.items():\n        point = {**cm_metrics(y, p), **auc_metrics(y, prob)}\n        boots = [{**cm_metrics(y[i], p[i]), **auc_metrics(y[i], prob[i])} for i in idx]\n        for k, v in point.items():\n            lo, hi = np.percentile([b[k] for b in boots], [2.5, 97.5])\n            rows.append({"extractor": EXT[e], "classifier": c, "metric": k, "estimate": v, "ci_low": lo, "ci_high": hi})\n        print("bootstrap done:", EXT[e], c, flush=True)\n    _write(OUT / "bootstrap_ci.csv", rows)\n\n    acc = {k: (v[0] == v[1]).mean() for k, v in data.items()}\n    ranked = sorted(acc, key=acc.get, reverse=True)\n    best = ranked[0]\n\n    # 2. McNemar (exact) best vs all others + Holm\n    yb, pb, _ = data[best]\n    mc = []\n    for k in ranked[1:]:\n        y, p, _ = data[k]\n        b_only = int(((pb == yb) & (p != y)).sum())\n        o_only = int(((pb != yb) & (p == y)).sum())\n        mc.append({"comparison": f"{EXT[best[0]]}+{best[1]} vs {EXT[k[0]]}+{k[1]}", "acc_best": acc[best],\n                   "acc_other": acc[k], "best_correct_other_wrong": b_only, "other_correct_best_wrong": o_only,\n                   "p_value": binomtest(min(b_only, o_only), b_only + o_only, 0.5).pvalue if b_only + o_only else 1.0})\n    for r, a in zip(mc, holm(np.array([r["p_value"] for r in mc]))):\n        r["p_holm"] = a\n    _write(OUT / "mcnemar_vs_best.csv", mc)\n\n    # 3. DeLong among the top-3 configurations, per class, Holm over all tests\n    top = ranked[:3]\n    dl = []\n    for a, b in itertools.combinations(top, 2):\n        for k, name in enumerate(NAMES):\n            y = data[a][0] == k\n            auc_a, auc_b, pv = delong(y, data[a][2][:, k], data[b][2][:, k])\n            dl.append({"comparison": f"{EXT[a[0]]}+{a[1]} vs {EXT[b[0]]}+{b[1]}", "class": name,\n                       "auc_a": auc_a, "auc_b": auc_b, "p_value": pv})\n    for r, a in zip(dl, holm(np.array([r["p_value"] for r in dl]))):\n        r["p_holm"] = a\n    _write(OUT / "delong_top.csv", dl)\n\n    # 4. calibration\n    cal = []\n    for (e, c), (y, p, prob) in data.items():\n        cal.append({"extractor": EXT[e], "classifier": c,\n                    "brier": float(((prob - np.eye(3)[y]) ** 2).sum(1).mean()), "ece_15": float(ece(y, prob))})\n    _write(OUT / "calibration.csv", cal)\n\n    # 5. clinical operating points + 6. rule-out (all 21, bootstrap CI for sensitivities)\n    ops = []\n    for (e, c), (y, p, prob) in data.items():\n        tasks = {"Malignant vs Rest": (y == 2, prob[:, 2]), "Abnormal vs Normal": (y != 0, 1 - prob[:, 0])}\n        row = {"extractor": EXT[e], "classifier": c}\n        for t, (yb_, s) in tasks.items():\n            row[f"{t} AUC"] = roc_auc_score(yb_, s)\n            for spec in (0.90, 0.95):\n                val = sens_at_spec(yb_, s, spec)\n                bs = [sens_at_spec(yb_[i], s[i], spec) for i in idx[:1000]]\n                row[f"{t} sens@spec{int(spec * 100)}"] = val\n                row[f"{t} sens@spec{int(spec * 100)} CI"] = "%.3f-%.3f" % tuple(np.percentile(bs, [2.5, 97.5]))\n        thr, sens, ro = rule_out(y != 0, 1 - prob[:, 0])\n        row.update({"rule-out threshold": thr, "rule-out abnormal sensitivity": sens, "rule-out Normal share": ro})\n        ops.append(row)\n    _write(OUT / "operating_points.csv", ops)\n\n    # figures: reliability (top-3) and DCA (Malignant vs Rest, top-3)\n    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))\n    for ax, k in zip(axes, top):\n        y, p, prob = data[k]\n        conf, correct = prob.max(1), prob.argmax(1) == y\n        idx_b = np.minimum((conf * 15).astype(int), 14)\n        pts = [(conf[idx_b == b].mean(), correct[idx_b == b].mean(), (idx_b == b).sum()) for b in range(15) if (idx_b == b).any()]\n        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")\n        ax.plot([a for a, _, _ in pts], [b for _, b, _ in pts], "o-", color="#d62728", label="Model")\n        ax.set(title=f"{EXT[k[0]]} + {k[1].replace(\'_\', \' \')}\\nECE = {ece(y, prob):.3f}", xlabel="Confidence",\n               ylabel="Accuracy", xlim=(0, 1), ylim=(0, 1))\n        ax.legend(loc="upper left", fontsize=9)\n        ax.grid(alpha=0.3)\n    fig.tight_layout()\n    fig.savefig(OUT / "fig_reliability.png", dpi=300)\n    plt.close(fig)\n\n    pts = np.linspace(0.01, 0.80, 80)\n    fig, ax = plt.subplots(figsize=(7.5, 5))\n    y0 = data[top[0]][0] == 2\n    prev = y0.mean()\n    ax.plot(pts, prev - (1 - prev) * pts / (1 - pts), color="gray", lw=1.5, label="Treat all")\n    ax.axhline(0, color="black", lw=1.5, label="Treat none")\n    for k, col in zip(top, ["#d62728", "#1f77b4", "#2ca02c"]):\n        y, p, prob = data[k]\n        ax.plot(pts, net_benefit(y == 2, prob[:, 2], pts), color=col, lw=2,\n                label=f"{EXT[k[0]]} + {k[1].replace(\'_\', \' \')}")\n    ax.set(xlabel="Threshold probability", ylabel="Net benefit", title="Decision curve: Malignant vs Rest",\n           ylim=(-0.05, prev + 0.03))\n    ax.legend()\n    ax.grid(alpha=0.3)\n    fig.tight_layout()\n    fig.savefig(OUT / "fig_dca.png", dpi=300)\n    plt.close(fig)\n    (OUT / "summary.json").write_text(json.dumps({"best": f"{EXT[best[0]]}+{best[1]}",\n                                                  "top3": [f"{EXT[k[0]]}+{k[1]}" for k in top],\n                                                  "bootstrap_resamples": B, "seed": SEED,\n                                                  "paired_comparisons_scope": "Historical exploratory, winner and top three selected on this same test set; Holm does not undo selection",\n                                                  "ece_tie_rule": "Historical argmax in paper class order (can differ from saved KNN decisions for ties)",\n                                                  "delong_degenerate_variance": "Nonzero difference with zero estimated variance is undefined (NaN); exact tied AUCs use p=1.",\n                                                  "resampling_unit": "image (no patient IDs available)"}, indent=2))\n    print("done; best =", best, "top3 =", top)\n\n\ndef _write(path, rows):\n    import csv\n    with open(path, "w", newline="", encoding="utf-8") as f:\n        w = csv.DictWriter(f, fieldnames=list(rows[0]))\n        w.writeheader()\n        w.writerows(rows)\n\n\n', 'figures': '"""Paper metrics + ROC / confusion-matrix figures from the final models\' test predictions.\n\nReads <e>/<e>/<Classifier>/final_training/test_predictions.npz (final full-train models)\nand writes outputs/paper_update/:\n  paper_metrics.json  - per model: Accuracy, F1_macro, AUC_macro, F1_class0..2\n  figures/<e>_<clf>_{roc,cm}.jpg - same style/pixel size as the paper\'s figures\nPaper class order: class 0 = Normal, class 1 = Benign, class 2 = Malignant.\nROC 95% CIs: percentile bootstrap, 1000 resamples of the test set, seed 42.\n"""\nimport json\nfrom pathlib import Path\n\nimport matplotlib\n\nmatplotlib.use("Agg")\nimport matplotlib.pyplot as plt  # noqa: E402\nimport numpy as np  # noqa: E402\nimport seaborn as sns  # noqa: E402\nfrom PIL import Image  # noqa: E402\nfrom sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score,  # noqa: E402\n                             roc_auc_score, roc_curve)\n\nROOT = None\nOUT = None\nEXTRACTORS = ["convnext", "dino", "swin"]\nCLASSIFIERS = ["SVM", "MLP", "Logistic_Regression", "Extra_Trees", "CatBoost", "XGBoost", "K_NN"]\nPAPER_ORDER = [2, 0, 1]  # code labels of Normal, Benign, Malignant (code: 0 Benign, 1 Malignant, 2 Normal)\nNAMES = ["Normal", "Benign", "Malignant"]\nCOLORS = ["#e41a1c", "#ff7f00", "#999999"]\nROC_SIZE, CM_SIZE = (3043, 2113), (1977, 1764)\nN_BOOT, SEED = 1000, 42\n\n\ndef paper_view(y, proba, pred):\n    """Relabel to paper order (0 Normal, 1 Benign, 2 Malignant); pred keeps the model\'s own\n    argmax (taken in code column order, so probability ties break exactly as in the saved metrics)."""\n    remap = np.array([PAPER_ORDER.index(code) for code in range(3)])\n    return remap[y], proba[:, PAPER_ORDER], remap[pred]\n\n\ndef metrics(y, p, pred):\n    f1 = f1_score(y, pred, average=None, labels=[0, 1, 2])\n    return {"Accuracy": accuracy_score(y, pred), "F1_macro": f1_score(y, pred, average="macro"),\n            "AUC_macro": roc_auc_score(y, p, multi_class="ovr", average="macro"),\n            "F1_class0": f1[0], "F1_class1": f1[1], "F1_class2": f1[2]}\n\n\ndef boot_ci(yk, pk, rng):\n    n, vals = len(yk), []\n    for _ in range(N_BOOT):\n        i = rng.integers(0, n, n)\n        if yk[i].min() != yk[i].max():\n            vals.append(roc_auc_score(yk[i], pk[i]))\n    return np.percentile(vals, [2.5, 97.5])\n\n\ndef save_resized(fig, path, size):\n    tmp = path.with_suffix(".png")\n    fig.savefig(tmp, dpi=300, bbox_inches="tight")\n    plt.close(fig)\n    Image.open(tmp).convert("RGB").resize(size, Image.LANCZOS).save(path, quality=95, dpi=(96, 96))\n    tmp.unlink()\n\n\ndef roc_figure(y, p, path):\n    rng = np.random.default_rng(SEED)\n    oh = np.eye(3)[y]\n    fig, ax = plt.subplots(figsize=(10.2, 7.0))\n    fprs, tprs = [], []\n    for k in range(3):\n        fpr, tpr, _ = roc_curve(oh[:, k], p[:, k])\n        fprs.append(fpr), tprs.append(tpr)\n        lo, hi = boot_ci(oh[:, k], p[:, k], rng)\n        ax.plot(fpr, tpr, color=COLORS[k], lw=2,\n                label=f"{NAMES[k]} (AUC = {auc(fpr, tpr):.3f}, 95% CI: ({lo:.3f}, {hi:.3f}))")\n    fpr_mi, tpr_mi, _ = roc_curve(oh.ravel(), p.ravel())\n    ax.plot(fpr_mi, tpr_mi, ":", color="deeppink", lw=4, label=f"Micro-average (AUC = {auc(fpr_mi, tpr_mi):.3f})")\n    grid = np.unique(np.concatenate(fprs))\n    mean_tpr = np.mean([np.interp(grid, f, t) for f, t in zip(fprs, tprs)], axis=0)\n    ax.plot(grid, mean_tpr, ":", color="navy", lw=4, label=f"Macro-average (mean class AUC = {roc_auc_score(y, p, multi_class=\'ovr\', average=\'macro\'):.3f})")\n    ax.plot([0, 1], [0, 1], "k--", lw=2, label="Random classifier")\n    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="False Positive Rate", ylabel="True Positive Rate")\n    ax.set_title("Multiclass ROC Curves (One-vs-Rest)", fontsize=14)\n    ax.xaxis.label.set_size(13), ax.yaxis.label.set_size(13)\n    ax.grid(alpha=0.3)\n    ax.legend(loc="lower right", fontsize=11)\n    save_resized(fig, path, ROC_SIZE)\n\n\ndef cm_figure(y, pred, path):\n    cm = confusion_matrix(y, pred, labels=[0, 1, 2], normalize="true")\n    fig, ax = plt.subplots(figsize=(7.4, 6.6))\n    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", linewidths=0.5, linecolor="white",\n                xticklabels=NAMES, yticklabels=NAMES, ax=ax, annot_kws={"size": 12})\n    ax.set_title("Confusion Matrix (Normalized)", fontsize=15)\n    ax.set_xlabel("Predicted Label", fontsize=14)\n    ax.set_ylabel("True Label", fontsize=14)\n    save_resized(fig, path, CM_SIZE)\n\n\nfrom validation import load as load_verified\n\n\ndef run(root, out):\n    global ROOT, OUT\n    ROOT, OUT = root, out\n    if OUT.exists():\n        raise FileExistsError("Historical figures require a fresh output directory")\n    main()\n\n\ndef main():\n    (OUT / "figures").mkdir(parents=True, exist_ok=True)\n    allm = {}\n    for e in EXTRACTORS:\n        for c in CLASSIFIERS:\n            y0, pred0, p0, _ = load_verified(ROOT / e / e / c / "final_training" / "test_predictions.npz")\n            y, p, pred = paper_view(y0, p0, pred0)\n            allm[f"{e}_{c}"] = {k: float(v) for k, v in metrics(y, p, pred).items()}\n            roc_figure(y, p, OUT / "figures" / f"{e}_{c}_roc.jpg")\n            cm_figure(y, pred, OUT / "figures" / f"{e}_{c}_cm.jpg")\n            print(e, c, {k: round(v, 4) for k, v in allm[f"{e}_{c}"].items()}, flush=True)\n    (OUT / "paper_metrics.json").write_text(json.dumps(allm, indent=2))\n\n\n'}
def _embedded_report(name):
    import sys
    from types import ModuleType
    key = "_mamo_bundled_" + name
    # Embedded helpers import validation; use this loaded module even under __main__.
    sys.modules.setdefault("validation", sys.modules[__name__])
    if key not in sys.modules:
        module = ModuleType(key)
        module.__file__ = __file__
        sys.modules[key] = module
        exec(compile(_EMBEDDED_REPORTS[name], __file__ + ":embedded-" + name, "exec"), module.__dict__)
    return sys.modules[key]


if __name__ == "__main__":
    raise SystemExit(main())
