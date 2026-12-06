"""Archived ConvNeXt recipe or a new symmetric CatBoost study on manuscript features."""
import gc
import hashlib
import json
import os
import random
import shutil
import sqlite3
import tempfile
import time
import warnings

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import catboost
import numpy as np
import optuna
import sklearn
import torch
import torch.nn as nn
import xgboost

from catboost import CatBoostClassifier
from packaging.version import Version
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm
from xgboost import XGBClassifier


# ============================================================
# SETTINGS
# ============================================================
ROOT = None

FEATURE_ROOT = None
PACKED_MANIFEST = None
PACKED = None
COHORT_VERIFIED = False
STUDY_METHOD = "archive"
EXTRACTOR = "convnext"
CANDIDATE_HASHES = {}
RESULTS_ROOT = None

# Reuse the sample manifest and raw feature cache from earlier code.
DATA_DIR = None

# Separate run folder to preserve previous tuning results.
RUN_ID = "all_models_standard_cpu_v1"

# Automatically resume compatible studies when they exist.
RESUME = True

# Target finished attempts PER MODEL.
# COMPLETE, PRUNED, and FAIL trials count toward this budget.
N_TRIALS = 60

SEED = 42
DIM = 1024

CLASSES = ("Benign", "Malignant", "Normal")

READ_THREADS = 8
CPU_THREADS = max(1, min(4, os.cpu_count() or 1))

MODELS = [
    "Logistic_Regression",
    "MLP",
    "Extra_Trees",
    "CatBoost",
    "XGBoost",
    "SVM",
    "K_NN",
]

# CPU only.
DEVICE = torch.device("cpu")
torch.set_num_threads(CPU_THREADS)

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ============================================================
# SEARCH SPACES
#
# float:       ["float", low, high, logarithmic]
# int:         ["int", low, high, step]
# categorical: ["categorical", choices]
# ============================================================
SPACES = {
    "Logistic_Regression": {
        "C": ["float", 1e-5, 1e2, True],
        "l1_ratio": ["float", 0.0, 1.0, False],
    },

    "MLP": {
        "hidden_dim": ["categorical", [128, 256, 512, 1024]],
        "dropout": ["float", 0.0, 0.6, False],
        "learning_rate": ["float", 1e-4, 1e-2, True],
        "weight_decay": ["float", 1e-6, 1e-2, True],
        "epochs": ["int", 30, 150, 30],
        "batch_size": ["categorical", [32, 64, 128]],
    },

    "Extra_Trees": {
        "n_estimators": ["int", 100, 500, 100],
        "max_depth": ["categorical", [None, 8, 16, 24, 32]],
        "min_samples_split": ["int", 2, 20, 1],
        "min_samples_leaf": ["int", 1, 10, 1],
        "max_features": [
            "categorical",
            ["sqrt", "log2", 0.25, 0.5, 1.0],
        ],
    },

    "CatBoost": {
        "iterations": ["int", 200, 1000, 200],
        "depth": ["int", 4, 10, 1],
        "learning_rate": ["float", 1e-3, 0.3, True],
        "l2_leaf_reg": ["float", 1.0, 30.0, True],
        "bagging_temperature": ["float", 0.0, 1.0, False],
        "max_leaves": ["int", 15, 63, 1],
        "min_data_in_leaf": ["int", 1, 20, 1],
    },

    "XGBoost": {
        "n_estimators": ["int", 100, 600, 100],
        "max_depth": ["int", 3, 10, 1],
        "learning_rate": ["float", 0.005, 0.3, True],
        "subsample": ["float", 0.5, 1.0, False],
        "colsample_bytree": ["float", 0.5, 1.0, False],
        "min_child_weight": ["float", 1.0, 20.0, True],
        "reg_alpha": ["float", 1e-8, 10.0, True],
        "reg_lambda": ["float", 1e-4, 100.0, True],
        "gamma": ["float", 0.0, 5.0, False],
    },

    "SVM": {
        "C": ["float", 1e-3, 1e3, True],
        "gamma": ["float", 1e-6, 1.0, True],
    },

    "K_NN": {
        "n_neighbors": ["int", 1, 31, 2],

        # These weight neighboring examples, not classes.
        "weights": ["categorical", ["uniform", "distance"]],

        "p": ["categorical", [1, 2]],
    },
}


# ============================================================
# FIXED PARAMETERS
# No class weighting. CPU only.
# ============================================================
FIXED = {
    "Logistic_Regression": {
        "solver": "saga",
        "class_weight": None,
        "max_iter": 5000,
        "tol": 1e-3,
        "random_state": SEED,
    },

    "MLP": {
        "input_dim": DIM,
        "output_dim": 3,
        "device": "cpu",
        "optimizer": "AdamW",
        "loss": "unweighted_cross_entropy",
        "lr_step_size": 50,
        "lr_gamma": 0.5,
        "seed": SEED,
    },

    "Extra_Trees": {
        "class_weight": None,
        "random_state": SEED,
        "n_jobs": CPU_THREADS,
    },

    "CatBoost": {
        "task_type": "CPU",
        "thread_count": CPU_THREADS,
        "loss_function": "MultiClass",
        "grow_policy": "Lossguide",
        "bootstrap_type": "Bayesian",
        "random_seed": SEED,
        "class_weights": None,
        "auto_class_weights": None,
        "verbose": False,
        "allow_writing_files": False,
    },

    "XGBoost": {
        "device": "cpu",
        "tree_method": "hist",
        "booster": "gbtree",
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "random_state": SEED,
        "n_jobs": CPU_THREADS,
        "verbosity": 0,
    },

    "SVM": {
        "kernel": "rbf",
        "class_weight": None,
        "cache_size": 512,
        "tol": 1e-3,
        "max_iter": -1,
    },

    "K_NN": {
        "algorithm": "brute",
        "metric": "minkowski",
        "n_jobs": CPU_THREADS,
    },
}

# Older sklearn versions require the explicit penalty argument.
# Newer versions specify the penalty through l1_ratio.
if Version(sklearn.__version__) < Version("1.8"):
    FIXED["Logistic_Regression"]["penalty"] = "elasticnet"

VERSIONS = {
    "numpy": np.__version__,
    "sklearn": sklearn.__version__,
    "optuna": optuna.__version__,
    "torch": torch.__version__,
    "catboost": catboost.__version__,
    "xgboost": xgboost.__version__,
}


# ============================================================
# FILE AND DATA HELPERS
# ============================================================
def save_json(path, payload):
    temporary = path.with_name(path.name + ".tmp")

    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            allow_nan=False,
        )

    temporary.replace(path)


def hash_manifest(manifest):
    body = {
        key: value
        for key, value in manifest.items()
        if key != "sha256"
    }

    return hashlib.sha256(
        json.dumps(body, sort_keys=True).encode()
    ).hexdigest()


def read_feature(path):
    vector = np.load(path, allow_pickle=False)

    if vector.shape != (DIM,) or vector.dtype != np.float32:
        raise ValueError(f"Invalid shape/dtype: {path}")

    if (
        not np.isfinite(vector).all()
        or np.linalg.norm(vector.astype(np.float64)) == 0
    ):
        raise ValueError(f"Nonfinite or zero feature: {path}")

    return vector


def load_packed(root, manifest):
    import re
    from pathlib import PurePosixPath
    view = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if tuple(view["class_names"]) != CLASSES:
        raise ValueError("Unexpected packed class order")
    rows = view["samples"]
    with np.load(root, allow_pickle=False) as cache:
        x, y = cache["X"], cache["y"]
        ids = np.asarray([a["sample_id"] for a in rows])
        if "sample_ids" in cache and not np.array_equal(cache["sample_ids"], ids):
            raise ValueError("Packed cache sample order differs from manifest")
        if "reference_manifest_file_sha256" in cache and hashlib.sha256(manifest.read_bytes()).hexdigest() != str(cache["reference_manifest_file_sha256"]):
            raise ValueError("Packed cache manifest hash mismatch")
        if "matrix_sha256" in cache and hashlib.sha256(np.ascontiguousarray(x)).hexdigest() != str(cache["matrix_sha256"]):
            raise ValueError("Packed matrix hash mismatch")
    if x.shape != (len(rows), DIM) or x.dtype != np.float32 or not np.array_equal(y, [a["label"] for a in rows]):
        raise ValueError("Packed feature shape, type or row labels are inconsistent")
    positions = {}
    for i, (name, label) in enumerate(zip(ids, y, strict=True)):
        label = int(label)
        if label not in range(len(CLASSES)):
            raise ValueError("Unknown packed feature class")
        raw = str(name).replace(chr(92), "/")
        path = PurePosixPath(raw)
        parts = path.parts
        if not parts or path.is_absolute() or ":" in raw or ".." in parts:
            raise ValueError("Invalid sample identifier")
        if parts[0] == "train":
            parts = parts[1:]
        if len(parts) == 1:
            parts = (CLASSES[label], *parts)
        if len(parts) < 2 or parts[0] != CLASSES[label] or not PurePosixPath(*parts).suffix:
            raise ValueError("Packed sample identifier cannot be mapped to the historical class directory")
        key = PurePosixPath(*parts).with_suffix(".npy").as_posix()
        if key in positions:
            raise ValueError("Packed feature names collide after conversion to legacy feature IDs")
        positions[key] = i
    return x, positions


def verify_local_path(path):
    if not path.resolve(strict=True).is_relative_to(FEATURE_ROOT):
        raise ValueError("A feature points outside its requested root")
    return True


def prepare_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = DATA_DIR / "sample_split_manifest.json"
    cache_path = DATA_DIR / "tuning_features.npz"

    data_config = {
        "train_feature_root": str(FEATURE_ROOT.resolve()),
        "classes": list(CLASSES),
        "feature_dimension": DIM,
        "sampling_seed": SEED,
        "training_membership_verified": COHORT_VERIFIED,
        "split_seed": SEED,
        "sample_fraction_per_class": 0.30,
        "validation_fraction_of_selected": 0.20,
    }

    if PACKED is not None:
        with FEATURE_ROOT.open("rb") as stream:
            data_config["packed_features_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        data_config["packed_manifest_sha256"] = hashlib.sha256(PACKED_MANIFEST.read_bytes()).hexdigest()

    # --------------------------------------------------------
    # Reuse the exact previous sample and split if available.
    # --------------------------------------------------------
    if manifest_path.exists():
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if hash_manifest(manifest) != manifest["sha256"]:
            raise ValueError("The saved manifest has changed.")

        for key, value in data_config.items():
            if manifest["configuration"].get(key) != value:
                raise ValueError(
                    f"Sample setting differs: {key}. "
                    "Use another DATA_DIR."
                )

        print(
            "Reusing the previous exact 30% sample "
            "and 80/20 split."
        )

    else:
        if cache_path.exists():
            raise ValueError(
                "Existing cache has no manifest. "
                "Restore the manifest or change DATA_DIR."
            )

        rng = np.random.default_rng(SEED)
        samples = []
        totals = {}

        for label, name in enumerate(CLASSES):
            folder = FEATURE_ROOT / name

            if PACKED is not None:
                filenames = sorted(key for key in PACKED[1] if key.startswith(f"{name}/"))
            else:
                if not folder.is_dir():
                    raise FileNotFoundError(folder)
                filenames = sorted(
                    path.relative_to(FEATURE_ROOT).as_posix()
                    for path in folder.rglob("*.npy") if path.is_file() and verify_local_path(path)
                )

            totals[name] = len(filenames)
            count = int(np.floor(0.30 * len(filenames)))

            if count < 5:
                raise ValueError(
                    f"Too few selected features for {name}."
                )

            selected = sorted(
                rng.choice(
                    len(filenames),
                    count,
                    replace=False,
                ).tolist()
            )

            samples.extend(
                {
                    "sample_id": filenames[index],
                    "class": name,
                    "label": label,
                }
                for index in selected
            )

            print(
                f"{name}: available={len(filenames):,}; "
                f"selected={count:,}"
            )

        labels = np.asarray(
            [row["label"] for row in samples],
            dtype=np.int64,
        )

        fit_indices, _ = train_test_split(
            np.arange(len(samples)),
            test_size=0.20,
            stratify=labels,
            random_state=SEED,
            shuffle=True,
        )

        fit_set = set(fit_indices.tolist())

        for index, row in enumerate(samples):
            row["partition"] = (
                "fit" if index in fit_set else "validation"
            )

        manifest = {
            "configuration": data_config,
            "available_training_counts": totals,
            "rounding": (
                "floor(0.30 * each_class_count); "
                "stratified 20% holdout"
            ),
            "samples": samples,
        }

        manifest["sha256"] = hash_manifest(manifest)
        save_json(manifest_path, manifest)

    rows = manifest["samples"]

    sample_ids = np.asarray([
        row["sample_id"] for row in rows
    ])

    labels = np.asarray(
        [row["label"] for row in rows],
        dtype=np.int64,
    )

    # --------------------------------------------------------
    # Load the selected raw embeddings once.
    # --------------------------------------------------------
    if cache_path.exists():
        if COHORT_VERIFIED:
            raise ValueError("Verified runs cannot reuse a stored tuning cache; start with a fresh output directory")
        print("Loading consolidated raw feature cache.")

        with np.load(cache_path, allow_pickle=False) as cache:
            if (
                str(cache["manifest_sha256"].item())
                != manifest["sha256"]
                or not np.array_equal(
                    cache["sample_ids"], sample_ids
                )
                or not np.array_equal(cache["y"], labels)
            ):
                raise ValueError(
                    "Cache and manifest do not match."
                )

            matrix = cache["X"]

    else:
        if PACKED is not None:
            matrix = PACKED[0][[PACKED[1][r["sample_id"]] for r in rows]]
        else:
            paths = (FEATURE_ROOT / row["sample_id"] for row in rows)
            with ThreadPoolExecutor(max_workers=READ_THREADS) as executor:
                vectors = list(tqdm(executor.map(read_feature, paths), total=len(rows),
                                    desc="Loading selected TRAIN features", unit="file"))
            matrix = np.stack(vectors)

        temporary = cache_path.with_name(
            cache_path.name + ".tmp"
        )

        with temporary.open("wb") as handle:
            np.savez(
                handle,
                X=matrix,
                y=labels,
                sample_ids=sample_ids,
                manifest_sha256=np.asarray(
                    manifest["sha256"]
                ),
            )

        temporary.replace(cache_path)

    if (
        matrix.shape != (len(rows), DIM)
        or matrix.dtype != np.float32
        or not np.isfinite(matrix).all()
        or np.any(
            np.linalg.norm(
                matrix.astype(np.float64), axis=1
            ) == 0
        )
    ):
        raise ValueError("Invalid feature cache.")

    fit_mask = np.asarray([
        row["partition"] == "fit"
        for row in rows
    ])

    y_fit = labels[fit_mask]
    y_valid = labels[~fit_mask]

    # --------------------------------------------------------
    # StandardScaler fits ONLY on the fitting partition.
    # The same scaled data is reused by every model.
    # --------------------------------------------------------
    scaler = StandardScaler()

    x_fit = np.ascontiguousarray(
        scaler.fit_transform(matrix[fit_mask]),
        dtype=np.float32,
    )

    x_valid = np.ascontiguousarray(
        scaler.transform(matrix[~fit_mask]),
        dtype=np.float32,
    )

    counts = {
        name: {
            "fit": int(np.sum(y_fit == label)),
            "validation": int(np.sum(y_valid == label)),
        }
        for label, name in enumerate(CLASSES)
    }

    print(
        f"Selected={len(rows):,}; "
        f"fitting={len(y_fit):,}; "
        f"validation={len(y_valid):,}"
    )

    print(json.dumps(counts, indent=2))

    print(
        "StandardScaler fitted ONLY on the fitting partition. "
        "All training is CPU-only."
    )

    return (
        manifest,
        counts,
        x_fit,
        x_valid,
        y_fit,
        y_valid,
    )


# ============================================================
# PARAMETER SELECTION
# ============================================================
def suggest_parameters(name, trial):
    parameters = {}

    for key, specification in SPACES[name].items():
        kind = specification[0]

        if kind == "categorical":
            parameters[key] = trial.suggest_categorical(
                key,
                specification[1],
            )

        elif kind == "int":
            parameters[key] = trial.suggest_int(
                key,
                specification[1],
                specification[2],
                step=specification[3],
            )

        else:
            parameters[key] = trial.suggest_float(
                key,
                specification[1],
                specification[2],
                log=specification[3],
            )

    return {
        **parameters,
        **FIXED[name],
    }


# ============================================================
# PYTORCH MLP
# Same two-hidden-layer structure as the uploaded code.
# ============================================================
class MLP(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(DIM, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim // 2, 3),
        )

    def forward(self, x):
        return self.classifier(x)


class NonConvergedTrial(RuntimeError):
    pass


def train_mlp(
    trial,
    parameters,
    x_fit,
    x_valid,
    y_fit,
    y_valid,
):
    random.seed(SEED)
    np.random.seed(SEED)

    # Seed CPU generators without calling CUDA APIs.
    torch.random.default_generator.manual_seed(SEED)

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(SEED)

    train_x = torch.from_numpy(x_fit).to(DEVICE)
    valid_x = torch.from_numpy(x_valid).to(DEVICE)
    train_y = torch.from_numpy(y_fit).to(DEVICE)

    model = MLP(
        parameters["hidden_dim"],
        parameters["dropout"],
    ).to(DEVICE)

    # No class weights.
    loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=parameters["learning_rate"],
        weight_decay=parameters["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=parameters["lr_step_size"],
        gamma=parameters["lr_gamma"],
    )

    for epoch in range(1, parameters["epochs"] + 1):
        model.train()

        batches = list(
            torch.randperm(
                len(train_y),
                generator=generator,
            ).split(parameters["batch_size"])
        )

        # BatchNorm requires at least two training examples.
        # Merge a singleton remainder into the previous batch.
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2] = torch.cat((
                batches[-2],
                batches[-1],
            ))
            batches.pop()

        for indices in batches:
            optimizer.zero_grad(set_to_none=True)

            outputs = model(train_x[indices])

            loss = loss_function(
                outputs,
                train_y[indices],
            )

            if not torch.isfinite(loss):
                raise NonConvergedTrial(
                    "MLP loss became nonfinite."
                )

            loss.backward()
            optimizer.step()

        scheduler.step()

        if (
            epoch % 5 == 0
            or epoch == parameters["epochs"]
        ):
            model.eval()

            with torch.inference_mode():
                predictions = (
                    model(valid_x)
                    .argmax(dim=1)
                    .numpy()
                )

            score = float(f1_score(
                y_valid,
                predictions,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            ))

            trial.report(score, step=epoch)
            trial.set_user_attr("last_epoch", epoch)

            if (
                epoch % 10 == 0
                or epoch == parameters["epochs"]
            ):
                print(
                    f"    Epoch {epoch}/"
                    f"{parameters['epochs']}: "
                    f"macro-F1={score:.5f}",
                    flush=True,
                )

            if trial.should_prune():
                raise optuna.TrialPruned(
                    f"Pruned at epoch {epoch}."
                )

    # Return predictions from the configured final epoch.
    return predictions


# ============================================================
# OTHER CLASSIFIERS AND METRICS
# ============================================================
def build_estimator(name, parameters):
    constructors = {
        "Logistic_Regression": LogisticRegression,
        "Extra_Trees": ExtraTreesClassifier,
        "CatBoost": CatBoostClassifier,
        "XGBoost": XGBClassifier,
        "SVM": SVC,
        "K_NN": KNeighborsClassifier,
    }

    return constructors[name](**parameters)


def calculate_metrics(y_true, predictions):
    return {
        "macro_f1": float(f1_score(
            y_true,
            predictions,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        )),

        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "per_class_f1": dict(zip(
            CLASSES,
            f1_score(
                y_true,
                predictions,
                labels=[0, 1, 2],
                average=None,
                zero_division=0,
            ).tolist(),
        )),

        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1, 2],
        ).tolist(),

        "class_order": list(CLASSES),
    }


# ============================================================
# RUN ALL MODEL STUDIES
# ============================================================
def run_all():
    if (
        N_TRIALS < 1
        or READ_THREADS < 1
        or not MODELS
        or len(set(MODELS)) != len(MODELS)
    ):
        raise ValueError(
            "Invalid trial count, thread count, or model list."
        )

    if any(name not in SPACES for name in MODELS):
        raise ValueError("Unknown model in MODELS.")

    (
        manifest,
        counts,
        x_fit,
        x_valid,
        y_fit,
        y_valid,
    ) = prepare_data()

    # Convert once for these estimators, rather than each trial.
    x_fit64 = np.ascontiguousarray(
        x_fit, dtype=np.float64
    )

    x_valid64 = np.ascontiguousarray(
        x_valid, dtype=np.float64
    )

    results = {}

    for name in MODELS:
        folder = (
            RESULTS_ROOT
            / name
            / "hyperparamter"
            / RUN_ID
        )

        folder.mkdir(parents=True, exist_ok=True)

        report_path = folder / "hyper_optuma.json"
        database_path = folder / "optuna_study.sqlite3"

        if not RESUME and (
            report_path.exists()
            or database_path.exists()
        ):
            raise FileExistsError(
                f"{name}: outputs exist. "
                "Set RESUME=True or change RUN_ID."
            )

        if (
            report_path.exists()
            and not database_path.exists()
        ):
            raise FileNotFoundError(
                f"{name}: JSON exists but "
                "database checkpoint is missing."
            )

        configuration = {
            **CANDIDATE_HASHES,
            "study_method": STUDY_METHOD,
            "study_run_id": RUN_ID,
            "archival_reproduction": False,
            "excluded_leaf_controls": ["max_leaves", "min_data_in_leaf"] if STUDY_METHOD != "archive" else [],
            "protocol_version": 1,
            "model": name,
            "feature_extractor": EXTRACTOR,
            "manifest_sha256": manifest["sha256"],
            "preprocessing": "StandardScaler",
            "scaler_fitted_on": "fitting_partition_only",
            "class_weighting": False,
            "seed": SEED,
            "device": "cpu",
            "cpu_threads": CPU_THREADS,
            "search_space": SPACES[name],
            "fixed_parameters": FIXED[name],
            "objective": "validation_macro_f1",
            "versions": VERSIONS,
            "sampler": "TPESampler",
            "startup_trials": 12,
            "pruning": (
                "MedianPruner(startup=8,warmup=20,interval=5)"
                if name == "MLP"
                else None
            ),
        }

        print(
            f"\n{'=' * 60}\n"
            f"TUNING {name} â€” CPU ONLY\n"
            f"{'=' * 60}",
            flush=True,
        )

        # ----------------------------------------------------
        # Objective for the current model.
        # ----------------------------------------------------
        def objective(trial):
            parameters = suggest_parameters(
                name, trial
            )

            trial.set_user_attr(
                "full_parameters", parameters
            )

            print(
                f"\n{name} trial {trial.number + 1}: "
                f"{trial.params}",
                flush=True,
            )

            started = time.perf_counter()

            if name == "MLP":
                predictions = train_mlp(
                    trial,
                    parameters,
                    x_fit,
                    x_valid,
                    y_fit,
                    y_valid,
                )

            else:
                estimator = build_estimator(
                    name, parameters
                )

                if name in (
                    "SVM",
                    "Logistic_Regression",
                ):
                    train = x_fit64
                    validation = x_valid64
                else:
                    train = x_fit
                    validation = x_valid

                with warnings.catch_warnings(
                    record=True
                ) as captured:
                    warnings.simplefilter("always")
                    estimator.fit(train, y_fit)

                trial.set_user_attr(
                    "warnings",
                    [str(w.message) for w in captured],
                )

                # Exclude incomplete optimization rather than
                # treating it as a converged candidate.
                if any(
                    issubclass(
                        warning.category,
                        ConvergenceWarning,
                    )
                    for warning in captured
                ):
                    raise NonConvergedTrial(
                        "Estimator did not converge; "
                        "trial excluded."
                    )

                predictions = np.asarray(
                    estimator.predict(validation)
                ).reshape(-1)

            result = calculate_metrics(
                y_valid, predictions
            )

            trial.set_user_attr(
                "validation_metrics", result
            )

            trial.set_user_attr(
                "fit_and_predict_seconds",
                time.perf_counter() - started,
            )

            print(
                f"  Macro-F1={result['macro_f1']:.6f}; "
                f"accuracy={result['accuracy']:.6f}; "
                f"time={time.perf_counter() - started:.1f}s",
                flush=True,
            )

            return result["macro_f1"]

        # ----------------------------------------------------
        # Keep active SQLite on local disk.
        # Back it up to Drive after each trial.
        # ----------------------------------------------------
        with tempfile.TemporaryDirectory(
            prefix="convnext_cpu_"
        ) as local_directory:
            local_database = (
                Path(local_directory) / "study.sqlite3"
            )

            if database_path.exists():
                shutil.copy2(
                    database_path,
                    local_database,
                )

            if name == "MLP":
                pruner = optuna.pruners.MedianPruner(
                    n_startup_trials=8,
                    n_warmup_steps=20,
                    interval_steps=5,
                )
            else:
                pruner = optuna.pruners.NopPruner()

            storage = optuna.storages.RDBStorage(url="sqlite:///" + local_database.as_posix())
            try:
                study = optuna.create_study(
                    study_name=f"{RUN_ID}_{name}",
                    direction="maximize",
                    sampler=optuna.samplers.TPESampler(
                        seed=SEED,
                        n_startup_trials=12,
                    ),
                    pruner=pruner,
                    storage=storage,
                    load_if_exists=RESUME,
                )

                previous_configuration = (
                    study.user_attrs.get("configuration")
                )

                if (
                    previous_configuration is not None
                    and previous_configuration != configuration
                ):
                    raise ValueError(
                        f"{name}: configuration or package "
                        "versions changed. Choose a new RUN_ID."
                    )

                if previous_configuration is None:
                    if study.trials:
                        raise ValueError(
                            f"{name}: existing study "
                            "has no configuration."
                        )

                    study.set_user_attr(
                        "configuration",
                        configuration,
                    )

                if RESUME:
                    for trial in study.trials:
                        if (
                            trial.state
                            == optuna.trial.TrialState.RUNNING
                        ):
                            study.tell(
                                trial.number,
                                state=optuna.trial.TrialState.FAIL,
                            )

                # Give the new SVM study a scale-based baseline.
                if not study.trials and name == "SVM":
                    baseline_gamma = 1.0 / (
                        DIM * float(x_fit64.var())
                    )

                    study.enqueue_trial({
                        "C": 1.0,
                        "gamma": float(np.clip(
                            baseline_gamma,
                            1e-6,
                            1.0,
                        )),
                    })

                # ------------------------------------------------
                # Export study checkpoint and JSON.
                # ------------------------------------------------
                def checkpoint(status):
                    temporary = database_path.with_name(
                        database_path.name + ".tmp"
                    )

                    with closing(
                        sqlite3.connect(
                            str(local_database)
                        )
                    ) as source, closing(
                        sqlite3.connect(
                            str(temporary)
                        )
                    ) as destination:
                        source.backup(destination)

                    temporary.replace(database_path)

                    completed = [
                        trial
                        for trial in study.trials
                        if (
                            trial.state
                            == optuna.trial.TrialState.COMPLETE
                        )
                    ]

                    best = None

                    if completed:
                        trial = study.best_trial

                        best = {
                            "trial_number": trial.number,
                            "validation_macro_f1": trial.value,
                            "optimized_parameters": trial.params,
                            "full_parameters": (
                                trial.user_attrs[
                                    "full_parameters"
                                ]
                            ),
                            "validation_metrics": (
                                trial.user_attrs[
                                    "validation_metrics"
                                ]
                            ),
                        }

                    payload = {
                        "updated_at_utc": datetime.now(
                            timezone.utc
                        ).isoformat(),

                        "status": status,
                        "configuration": configuration,
                        "requested_finished_trials": N_TRIALS,
                        "completed_trials": len(completed),

                        "pruned_trials": sum(
                            trial.state
                            == optuna.trial.TrialState.PRUNED
                            for trial in study.trials
                        ),

                        "failed_trials": sum(
                            trial.state
                            == optuna.trial.TrialState.FAIL
                            for trial in study.trials
                        ),

                        "selected_total": len(
                            manifest["samples"]
                        ),

                        "partition_counts": counts,

                        "shared_sample_manifest": str(
                            DATA_DIR
                            / "sample_split_manifest.json"
                        ),

                        "shared_raw_feature_cache": str(
                            DATA_DIR / "tuning_features.npz"
                        ),

                        "best": best,
                        "test_set_used": False if COHORT_VERIFIED else None,
            "training_membership_verified": COHORT_VERIFIED,
                        "final_full_training_performed": False,

                        "limitations": [
                            (
                                "Image-level holdout; no verified "
                                "patient or augmentation-source groups."
                            ),
                            (
                                "Best validation scores are selection "
                                "scores, not unbiased test estimates."
                            ),
                            (
                                "Hyperparameters selected on 30% "
                                "may not be optimal on 100%."
                            ),
                        ],

                        "trials": [
                            {
                                "number": trial.number,
                                "state": trial.state.name,
                                "value": trial.value,
                                "parameters": trial.params,
                                "attributes": trial.user_attrs,

                                "duration_seconds": (
                                    trial.duration.total_seconds()
                                    if trial.duration
                                    else None
                                ),

                                "distributions": {
                                    key: json.loads(
                                        optuna.distributions
                                        .distribution_to_json(
                                            distribution
                                        )
                                    )
                                    for key, distribution
                                    in trial.distributions.items()
                                },
                            }
                            for trial in study.trials
                        ],
                    }

                    save_json(report_path, payload)
                    return best

                def callback(
                    current_study,
                    finished_trial,
                ):
                    best = checkpoint("running")

                    if best:
                        print(
                            f"  Best {name} macro-F1: "
                            f"{best['validation_macro_f1']:.6f}",
                            flush=True,
                        )

                finished = sum(
                    trial.state.is_finished()
                    for trial in study.trials
                )

                remaining = max(
                    0, N_TRIALS - finished
                )

                print(
                    f"Finished={finished}; "
                    f"additional trials={remaining}",
                    flush=True,
                )

                checkpoint("running")

                try:
                    if remaining:
                        study.optimize(
                            objective,
                            n_trials=remaining,
                            n_jobs=1,
                            callbacks=[callback],
                            gc_after_trial=True,
                            catch=(NonConvergedTrial,),
                        )

                except BaseException:
                    checkpoint(
                        "interrupted_or_failed"
                    )
                    raise

                best = checkpoint("completed")
                results[name] = best

                print(f"Saved: {report_path}")

                if best:
                    print(json.dumps(
                        best["optimized_parameters"],
                        indent=2,
                    ))
                else:
                    print(
                        "No completed valid trial. "
                        "Inspect failed/pruned trial history."
                    )
            finally:
                storage.remove_session()
                storage.engine.dispose()

        gc.collect()

    # --------------------------------------------------------
    # Final validation-tuning summary.
    # --------------------------------------------------------
    print("\n=== VALIDATION TUNING SUMMARY ===")

    ranking = sorted(
        [
            (name, best)
            for name, best in results.items()
            if best
        ],
        key=lambda pair: (
            pair[1]["validation_macro_f1"]
        ),
        reverse=True,
    )

    for name, best in ranking:
        print(
            f"{name:<22} "
            f"macro-F1={best['validation_macro_f1']:.6f}  "
            f"accuracy="
            f"{best['validation_metrics']['accuracy']:.6f}"
        )

    print(
        "\nNo separate test input opened. "
        "No final model fitted on 100% of training data."
    )

    print(
        "Run again in a fresh private output directory to change the trial budget."
    )


def main(argv=None):
    import argparse
    global FEATURE_ROOT, RESULTS_ROOT, DATA_DIR, MODELS, N_TRIALS, RESUME, PACKED_MANIFEST, PACKED, COHORT_VERIFIED
    global STUDY_METHOD, EXTRACTOR, CANDIDATE_HASHES, DIM, RUN_ID
    parser = argparse.ArgumentParser(description="Tune on verified training features only; choose archived ConvNeXt or new manuscript CatBoost.")
    parser.add_argument("--method", choices=("archive", "manuscript"), default="archive")
    parser.add_argument("--extractor", choices=("convnext", "dino", "swin"), default="convnext")
    parser.add_argument("--train-features", type=Path, required=True,
                        help="Tagged packed training NPZ, or archival/explicit research inputs")
    parser.add_argument("--manifest", type=Path, help="Ordered training manifest, required for a packed .npz")
    parser.add_argument("--output", type=Path, required=True,
                        help="Private working output outside the publication package; manifests can contain local identifiers")
    parser.add_argument("--legacy-research-input", action="store_true", help="Unverified cohort for research only; not a manuscript rerun")
    parser.add_argument("--model", choices=MODELS, nargs="+", default=None)
    parser.add_argument("--trials", type=int, default=60, help="Finished trials per model, default 60")
    parser.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    import train
    if args.method == "manuscript":
        if args.legacy_research_input or args.model not in (None, ["CatBoost"]):
            parser.error("manuscript HPO supports only CatBoost and requires the verified tagged training cohort")
        STUDY_METHOD = train.MANUSCRIPT_METHOD
        RUN_ID = train.MANUSCRIPT_STUDY
        EXTRACTOR, DIM = args.extractor, train.DIMS[args.extractor]
        SPACES["CatBoost"] = {k:v for k,v in SPACES["CatBoost"].items() if k not in train.SYMMETRIC_EXCLUSIONS}
        FIXED["CatBoost"] = {**FIXED["CatBoost"], "grow_policy": "SymmetricTree"}
        args.model = ["CatBoost"]
    elif args.extractor != "convnext":
        parser.error("archive HPO is documented for ConvNeXt only")
    if args.model is None:
        args.model = MODELS
    if args.resume:
        parser.error("start in a fresh directory; saved tuning caches are not re-attested on resume")
    FEATURE_ROOT = args.train_features.resolve(strict=True)
    if FEATURE_ROOT.is_file():
        if FEATURE_ROOT.suffix.lower() != ".npz" or args.manifest is None:
            parser.error("packed inputs require a .npz and --manifest")
        PACKED_MANIFEST = args.manifest.resolve(strict=True)
        if args.method == "manuscript":
            _, _, CANDIDATE_HASHES = train.manuscript_training_data(FEATURE_ROOT, PACKED_MANIFEST, EXTRACTOR)
            COHORT_VERIFIED = True
        elif not args.legacy_research_input:
            config, _ = train.settings(None, "convnext", "SVM")
            train.checked_training_data(FEATURE_ROOT, PACKED_MANIFEST, "convnext", config, allow_repacked=True)
            COHORT_VERIFIED = True
        PACKED = load_packed(FEATURE_ROOT, PACKED_MANIFEST)
    elif args.method == "manuscript":
        parser.error("manuscript HPO requires a tagged packed NPZ and --manifest")
    elif args.manifest is not None:
        parser.error("--manifest applies only to packed .npz input")
    elif not args.legacy_research_input:
        parser.error("unverified .npy directories require --legacy-research-input; use the verified packed training cohort for manuscript runs")
    RESULTS_ROOT = args.output.resolve()
    DATA_DIR = RESULTS_ROOT / "_selection"
    MODELS, N_TRIALS, RESUME = args.model, args.trials, args.resume
    if not args.resume and RESULTS_ROOT.exists():
        parser.error("output exists; use a new private directory")
    if RESULTS_ROOT == FEATURE_ROOT or FEATURE_ROOT in RESULTS_ROOT.parents:
        parser.error("do not write output into the feature tree")
    from train import restricted_output
    if restricted_output(RESULTS_ROOT):
        parser.error("tuning manifests may contain sample identifiers; use a private output directory")
    with threadpool_limits(limits=CPU_THREADS):
        run_all()


if __name__ == "__main__":
    main()
