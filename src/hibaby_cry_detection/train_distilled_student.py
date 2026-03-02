from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import librosa
import numpy as np
import sklearn
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

try:
    from .upgrade_common import (
        AudioWindowConfig,
        TinyCryFormerConfig,
        build_distillation_targets,
        build_split_arrays,
        build_tiny_cryformer,
        class_distribution,
        compute_class_weights,
        ensure_dir,
        evaluate_binary_metrics,
        extract_deep_spectrum_features,
        hard_accuracy_metric,
        load_deep_spectrum_feature_extractor,
        make_distillation_loss,
        probabilities_from_logits,
        save_json,
        set_global_determinism,
    )
except ImportError:
    from upgrade_common import (  # type: ignore
        AudioWindowConfig,
        TinyCryFormerConfig,
        build_distillation_targets,
        build_split_arrays,
        build_tiny_cryformer,
        class_distribution,
        compute_class_weights,
        ensure_dir,
        evaluate_binary_metrics,
        extract_deep_spectrum_features,
        hard_accuracy_metric,
        load_deep_spectrum_feature_extractor,
        make_distillation_loss,
        probabilities_from_logits,
        save_json,
        set_global_determinism,
    )


@dataclass
class DistillRunConfig:
    mode: str
    capacity_preset: str
    data_root: Optional[str]
    manifest_path: Optional[str]
    deep_spectrum_model_path: str
    teacher_classifier_path: Optional[str]
    teacher_cache_train: Optional[str]
    teacher_cache_val: Optional[str]
    teacher_cache_test: Optional[str]
    synthetic_samples: int
    synthetic_val_samples: int
    output_dir: str
    seed: int
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    clipnorm: float
    label_smoothing: float
    train_noise_std: float
    alpha: float
    temperature: float
    early_stop_patience: int
    threshold: float
    audio: AudioWindowConfig
    student: TinyCryFormerConfig


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train TinyCryFormer student with deep_spectrum teacher distillation."
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help=(
            "Dataset root folder. Optional when using --teacher-cache-train/--teacher-cache-val "
            "for cache-based distillation."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["student_only", "full", "data_free"],
        default="student_only",
        help=(
            "student_only (default): train only student from teacher outputs using an existing "
            "teacher classifier. full: train teacher classifier first, then student. "
            "data_free: distill deep_spectrum feature representation without task data."
        ),
    )
    parser.add_argument(
        "--manifest-path",
        default=None,
        help="Optional CSV with columns: audio_path,label,split.",
    )
    parser.add_argument(
        "--deep-spectrum-model-path",
        default="models/hibaby_cry_detection_model/deep_spectrum.h5",
        help="Path to deep_spectrum.h5 teacher model.",
    )
    parser.add_argument(
        "--teacher-classifier-path",
        default=None,
        help=(
            "Path to existing teacher classifier (.joblib). "
            "Required in student_only mode unless output-dir already contains teacher_classifier.joblib."
        ),
    )
    parser.add_argument(
        "--teacher-cache-train",
        default=None,
        help=(
            "Optional train cache npz for distillation-only mode. "
            "Must contain keys: x, teacher_probs. Optional key: y."
        ),
    )
    parser.add_argument(
        "--teacher-cache-val",
        default=None,
        help=(
            "Optional val cache npz for distillation-only mode. "
            "Must contain keys: x, teacher_probs. Optional key: y."
        ),
    )
    parser.add_argument(
        "--teacher-cache-test",
        default=None,
        help=(
            "Optional test cache npz for evaluation in distillation-only mode. "
            "Must contain keys: x, teacher_probs. Optional key: y."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="models/hibaby_cry_detection_model/upgrade_artifacts",
        help="Output directory for all artifacts.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--clipnorm", type=float, default=1.0, help="Gradient clipping norm.")
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.05,
        help="Hard-label smoothing factor for distillation CE term.",
    )
    parser.add_argument(
        "--train-noise-std",
        type=float,
        default=0.015,
        help="Gaussian noise std applied to training mel windows for regularization.",
    )
    parser.add_argument("--alpha", type=float, default=0.7, help="Weight of distillation KL loss.")
    parser.add_argument("--temperature", type=float, default=3.0, help="Distillation temperature.")
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for binary metrics.")

    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--window-sec", type=float, default=5.0)
    parser.add_argument("--hop-sec", type=float, default=1.0)
    parser.add_argument("--n-fft", type=int, default=980)
    parser.add_argument("--hop-length", type=int, default=490)
    parser.add_argument("--n-mels", type=int, default=225)
    parser.add_argument("--max-windows-per-file", type=int, default=128)

    parser.add_argument(
        "--capacity-preset",
        choices=["tiny", "base", "large", "xlarge"],
        default="large",
        help="Student capacity preset; use large/xlarge when teacher alignment is weak.",
    )
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--mlp-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=4096,
        help="Number of synthetic train windows for data-free distillation.",
    )
    parser.add_argument(
        "--synthetic-val-samples",
        type=int,
        default=1024,
        help="Number of synthetic val windows for data-free distillation.",
    )
    return parser.parse_args()


def _load_train_val(
    data_root: Path,
    manifest_path: Optional[Path],
    audio_cfg: AudioWindowConfig,
    seed: int,
) -> Dict[str, np.ndarray]:
    train_x, train_y, _ = build_split_arrays(
        data_root=data_root,
        split="train",
        audio_cfg=audio_cfg,
        manifest_path=manifest_path,
        seed=seed,
        shuffle=True,
    )

    try:
        val_x, val_y, _ = build_split_arrays(
            data_root=data_root,
            split="val",
            audio_cfg=audio_cfg,
            manifest_path=manifest_path,
            seed=seed,
            shuffle=False,
        )
    except ValueError:
        train_x, val_x, train_y, val_y = train_test_split(
            train_x,
            train_y,
            test_size=0.2,
            random_state=seed,
            stratify=train_y if len(np.unique(train_y)) > 1 else None,
        )

    return {
        "train_x": train_x,
        "train_y": train_y,
        "val_x": val_x,
        "val_y": val_y,
    }


def _load_optional_test(
    data_root: Path,
    manifest_path: Optional[Path],
    audio_cfg: AudioWindowConfig,
    seed: int,
) -> Dict[str, Optional[np.ndarray]]:
    try:
        test_x, test_y, _ = build_split_arrays(
            data_root=data_root,
            split="test",
            audio_cfg=audio_cfg,
            manifest_path=manifest_path,
            seed=seed,
            shuffle=False,
        )
        return {"test_x": test_x, "test_y": test_y}
    except ValueError:
        return {"test_x": None, "test_y": None}


def _train_teacher_classifier(x_feat_train: np.ndarray, y_train: np.ndarray, seed: int) -> Pipeline:
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2500,
                    class_weight="balanced",
                    random_state=seed,
                    solver="liblinear",
                ),
            ),
        ]
    )
    pipeline.fit(x_feat_train, y_train)
    return pipeline


def _environment_snapshot() -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "librosa": librosa.__version__,
        "platform": platform.platform(),
    }


CAPACITY_PRESETS = {
    "tiny": TinyCryFormerConfig(patch_size=15, embed_dim=96, depth=2, num_heads=3, mlp_dim=192, dropout=0.20),
    "base": TinyCryFormerConfig(patch_size=15, embed_dim=128, depth=3, num_heads=4, mlp_dim=256, dropout=0.20),
    "large": TinyCryFormerConfig(patch_size=15, embed_dim=192, depth=5, num_heads=6, mlp_dim=384, dropout=0.25),
    "xlarge": TinyCryFormerConfig(patch_size=15, embed_dim=256, depth=6, num_heads=8, mlp_dim=512, dropout=0.25),
}


def _resolve_student_cfg(args: argparse.Namespace) -> TinyCryFormerConfig:
    preset = CAPACITY_PRESETS[args.capacity_preset]
    cfg = TinyCryFormerConfig(
        patch_size=int(args.patch_size if args.patch_size is not None else preset.patch_size),
        embed_dim=int(args.embed_dim if args.embed_dim is not None else preset.embed_dim),
        depth=int(args.depth if args.depth is not None else preset.depth),
        num_heads=int(args.num_heads if args.num_heads is not None else preset.num_heads),
        mlp_dim=int(args.mlp_dim if args.mlp_dim is not None else preset.mlp_dim),
        dropout=float(args.dropout if args.dropout is not None else preset.dropout),
        num_classes=2,
    )
    if cfg.embed_dim % cfg.num_heads != 0:
        raise ValueError(
            f"embed_dim ({cfg.embed_dim}) must be divisible by num_heads ({cfg.num_heads})."
        )
    return cfg


def _build_optimizer(args: argparse.Namespace) -> keras.optimizers.Optimizer:
    if hasattr(keras.optimizers, "AdamW"):
        return keras.optimizers.AdamW(
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            clipnorm=args.clipnorm,
        )
    return keras.optimizers.Adam(
        learning_rate=args.learning_rate,
        clipnorm=args.clipnorm,
    )


def _apply_train_noise(x: np.ndarray, noise_std: float, seed: int) -> np.ndarray:
    if noise_std <= 0:
        return x
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_std, size=x.shape).astype(np.float32)
    return np.clip(x + noise, 0.0, 1.0).astype(np.float32)


def _build_training_diagnostics(history_dict: Dict[str, list]) -> Dict[str, object]:
    train = np.asarray(history_dict.get("loss", []), dtype=np.float32)
    val = np.asarray(history_dict.get("val_loss", []), dtype=np.float32)
    if len(train) == 0 or len(val) == 0:
        return {"status": "unknown", "reason": "loss or val_loss missing from history"}

    best_epoch = int(np.argmin(val) + 1)
    best_val = float(np.min(val))
    final_train = float(train[-1])
    final_val = float(val[-1])
    train_drop = float(train[0] - train[-1])
    val_drift_from_best = float(final_val - best_val)
    generalization_gap = float(final_val - final_train)

    status = "stable"
    recommendations = []
    if val_drift_from_best > max(0.02, 0.15 * max(best_val, 1e-6)) and generalization_gap > 0.02:
        status = "overfit"
        recommendations = [
            "Decrease learning rate (e.g., 5e-5) and keep ReduceLROnPlateau enabled.",
            "Increase regularization (dropout, weight decay, train-noise-std).",
            "Use stronger validation coverage and earlier stopping at best epoch.",
        ]
    elif train_drop < 0.01 and abs(final_val - float(val[0])) < 0.01:
        status = "underfit"
        recommendations = [
            "Increase capacity preset to large/xlarge.",
            "Train longer and reduce weight decay if gradients are too constrained.",
            "Lower distillation temperature if student is too smooth.",
        ]
    else:
        recommendations = [
            "Keep current capacity and use best checkpoint by val_loss.",
        ]

    return {
        "status": status,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "final_train_loss": final_train,
        "final_val_loss": final_val,
        "train_loss_drop": train_drop,
        "val_loss_drift_from_best": val_drift_from_best,
        "generalization_gap_final": generalization_gap,
        "recommendations": recommendations,
    }


def _normalize_teacher_probs(raw: np.ndarray) -> np.ndarray:
    probs = np.asarray(raw, dtype=np.float32)
    if probs.ndim == 1:
        probs = np.stack([1.0 - probs, probs], axis=1)
    if probs.ndim != 2:
        raise ValueError(f"teacher_probs must be 2D (N,2) or 1D (N,), got shape={probs.shape}")
    if probs.shape[1] != 2:
        raise ValueError(f"teacher_probs must have 2 columns for binary task, got shape={probs.shape}")

    row_sums = probs.sum(axis=1, keepdims=True)
    looks_like_probs = (
        np.all(probs >= 0.0)
        and np.all(probs <= 1.0)
        and np.allclose(row_sums, 1.0, atol=1e-3)
    )
    if not looks_like_probs:
        probs = probabilities_from_logits(probs)
    return probs.astype(np.float32)


def _load_teacher_cache_npz(cache_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    with np.load(cache_path.as_posix()) as data:
        keys = set(data.files)
        required = {"x", "teacher_probs"}
        if not required.issubset(keys):
            raise ValueError(
                f"Cache {cache_path.as_posix()} must include keys {sorted(required)}. Found keys: {sorted(keys)}"
            )

        x = np.asarray(data["x"], dtype=np.float32)
        if x.ndim == 3:
            x = x[:, :, :, np.newaxis]
        if x.ndim != 4:
            raise ValueError(
                f"Cache x must have shape (N,H,W,C) or (N,H,W). Got shape={x.shape} in {cache_path.as_posix()}"
            )

        teacher_probs = _normalize_teacher_probs(data["teacher_probs"])
        if x.shape[0] != teacher_probs.shape[0]:
            raise ValueError(
                f"Row count mismatch in {cache_path.as_posix()}: "
                f"x has {x.shape[0]}, teacher_probs has {teacher_probs.shape[0]}"
            )

        if "y" in keys:
            y = np.asarray(data["y"], dtype=np.int32).reshape(-1)
            if len(y) != len(x):
                raise ValueError(
                    f"Label count mismatch in {cache_path.as_posix()}: y has {len(y)}, x has {len(x)}"
                )
            has_ground_truth = True
        else:
            y = np.argmax(teacher_probs, axis=1).astype(np.int32)
            has_ground_truth = False
    return x, y, teacher_probs, has_ground_truth


def _distillation_alignment_metrics(teacher_probs: np.ndarray, student_probs: np.ndarray) -> Dict[str, float]:
    teacher_probs = np.asarray(teacher_probs, dtype=np.float32)
    student_probs = np.asarray(student_probs, dtype=np.float32)

    teacher_label = np.argmax(teacher_probs, axis=1)
    student_label = np.argmax(student_probs, axis=1)
    agreement = float(np.mean(teacher_label == student_label))

    eps = 1e-7
    kl = np.sum(teacher_probs * np.log((teacher_probs + eps) / (student_probs + eps)), axis=1)
    return {
        "teacher_student_argmax_agreement": agreement,
        "avg_kl_teacher_to_student": float(np.mean(kl)),
    }


def _resolve_teacher_classifier_path(
    explicit_path: Optional[Path],
    output_dir: Path,
) -> Path:
    if explicit_path is not None:
        if explicit_path.exists():
            return explicit_path
        raise FileNotFoundError(f"Teacher classifier not found: {explicit_path.as_posix()}")

    fallback = output_dir / "teacher_classifier.joblib"
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        "student_only mode requires a teacher classifier. "
        "Provide --teacher-classifier-path or run once with --mode full."
    )


def _generate_synthetic_mel_windows(
    num_samples: int,
    input_shape: Tuple[int, int, int],
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.random((num_samples, *input_shape), dtype=np.float32)
    x = tf.nn.avg_pool2d(x, ksize=3, strides=1, padding="SAME").numpy()
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    return x


def _run_data_free_feature_distillation(
    args: argparse.Namespace,
    deep_spectrum_model_path: Path,
    output_dir: Path,
    student_cfg: TinyCryFormerConfig,
) -> None:
    teacher_model = keras.models.load_model(deep_spectrum_model_path.as_posix(), compile=False)
    input_shape = teacher_model.input_shape
    if input_shape is None or len(input_shape) != 4:
        raise ValueError(f"Unsupported teacher input shape: {input_shape}")
    teacher_input_shape = (
        int(input_shape[1]),
        int(input_shape[2]),
        int(input_shape[3]),
    )

    if len(teacher_model.layers) < 2:
        raise ValueError("Teacher model needs at least 2 layers for feature distillation.")
    teacher_feature_extractor = keras.Model(
        inputs=teacher_model.input,
        outputs=teacher_model.layers[-2].output,
        name="deep_spectrum_feature_extractor",
    )

    train_x = _generate_synthetic_mel_windows(
        num_samples=args.synthetic_samples,
        input_shape=teacher_input_shape,
        seed=args.seed,
    )
    val_x = _generate_synthetic_mel_windows(
        num_samples=args.synthetic_val_samples,
        input_shape=teacher_input_shape,
        seed=args.seed + 1,
    )

    train_teacher_feat = teacher_feature_extractor.predict(train_x, batch_size=args.batch_size, verbose=0)
    val_teacher_feat = teacher_feature_extractor.predict(val_x, batch_size=args.batch_size, verbose=0)
    train_teacher_feat = np.asarray(train_teacher_feat, dtype=np.float32).reshape(len(train_x), -1)
    val_teacher_feat = np.asarray(val_teacher_feat, dtype=np.float32).reshape(len(val_x), -1)
    feat_mean = train_teacher_feat.mean(axis=0, keepdims=True)
    feat_std = train_teacher_feat.std(axis=0, keepdims=True) + 1e-6
    train_teacher_feat = (train_teacher_feat - feat_mean) / feat_std
    val_teacher_feat = (val_teacher_feat - feat_mean) / feat_std
    np.savez(
        (output_dir / "teacher_feature_norm_stats.npz").as_posix(),
        mean=feat_mean.astype(np.float32),
        std=feat_std.astype(np.float32),
    )
    train_x = _apply_train_noise(train_x, noise_std=args.train_noise_std, seed=args.seed)

    feature_dim = int(train_teacher_feat.shape[1])
    student_repr_cfg = TinyCryFormerConfig(
        patch_size=student_cfg.patch_size,
        embed_dim=student_cfg.embed_dim,
        depth=student_cfg.depth,
        num_heads=student_cfg.num_heads,
        mlp_dim=student_cfg.mlp_dim,
        dropout=student_cfg.dropout,
        num_classes=feature_dim,
    )
    student_model = build_tiny_cryformer(input_shape=teacher_input_shape, cfg=student_repr_cfg)
    student_model.compile(
        optimizer=_build_optimizer(args),
        loss=keras.losses.Huber(delta=1.0),
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )

    best_student_path = output_dir / "student_data_free_best.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=best_student_path.as_posix(),
            monitor="val_loss",
            save_best_only=True,
        ),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.early_stop_patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = student_model.fit(
        x=train_x,
        y=train_teacher_feat,
        validation_data=(val_x, val_teacher_feat),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    save_json(output_dir / "student_data_free_train_history.json", history.history)
    diagnostics = _build_training_diagnostics(history.history)
    save_json(output_dir / "training_diagnostics.json", diagnostics)

    final_student_path = output_dir / "student_data_free_final.keras"
    student_model.save(final_student_path.as_posix())

    val_pred = student_model.predict(val_x, batch_size=args.batch_size, verbose=0).astype(np.float32)
    eps = 1e-7
    val_mse = float(np.mean((val_pred - val_teacher_feat) ** 2))
    val_mae = float(np.mean(np.abs(val_pred - val_teacher_feat)))
    cosine = np.sum(val_pred * val_teacher_feat, axis=1) / (
        np.linalg.norm(val_pred, axis=1) * np.linalg.norm(val_teacher_feat, axis=1) + eps
    )
    val_cosine = float(np.mean(cosine))

    metrics_bundle = {
        "metric_mode": "data_free_feature_distillation",
        "training_diagnostics_status": diagnostics.get("status", "unknown"),
        "student_val_alignment": {
            "feature_mse": val_mse,
            "feature_mae": val_mae,
            "feature_cosine_similarity": val_cosine,
        },
    }
    save_json(output_dir / "student_val_metrics.json", metrics_bundle["student_val_alignment"])
    save_json(output_dir / "metrics_summary.json", metrics_bundle)

    data_summary = {
        "train": {"total": int(len(train_x)), "source": "synthetic"},
        "val": {"total": int(len(val_x)), "source": "synthetic"},
        "teacher_input_shape": list(teacher_input_shape),
        "teacher_feature_dim": feature_dim,
    }
    save_json(output_dir / "data_summary.json", data_summary)

    teacher_artifact = {
        "deep_spectrum_model_path": deep_spectrum_model_path.as_posix(),
        "classifier_path": None,
        "teacher_output_cache_only": False,
        "data_free_distillation": True,
    }
    save_json(output_dir / "teacher_artifact.json", teacher_artifact)

    print(json.dumps(metrics_bundle, indent=2))
    print(f"Artifacts saved in: {output_dir.as_posix()}")


def main() -> None:
    args = _parse_args()
    set_global_determinism(args.seed)

    output_dir = Path(args.output_dir).resolve()
    ensure_dir(output_dir)

    cache_train_path = Path(args.teacher_cache_train).resolve() if args.teacher_cache_train else None
    cache_val_path = Path(args.teacher_cache_val).resolve() if args.teacher_cache_val else None
    cache_test_path = Path(args.teacher_cache_test).resolve() if args.teacher_cache_test else None
    use_teacher_cache = any([cache_train_path, cache_val_path, cache_test_path])

    # Convenience fallback: allow zero-arg startup when default cache files already exist.
    if not use_teacher_cache and args.data_root is None:
        default_cache_train = output_dir / "teacher_cache_train.npz"
        default_cache_val = output_dir / "teacher_cache_val.npz"
        default_cache_test = output_dir / "teacher_cache_test.npz"
        if default_cache_train.exists() and default_cache_val.exists():
            cache_train_path = default_cache_train
            cache_val_path = default_cache_val
            if default_cache_test.exists():
                cache_test_path = default_cache_test
            use_teacher_cache = True

    if use_teacher_cache and (cache_train_path is None or cache_val_path is None):
        raise SystemExit(
            "Cache mode requires both --teacher-cache-train and --teacher-cache-val."
        )

    if args.mode == "full" and use_teacher_cache:
        raise SystemExit(
            "Mode 'full' is for raw-data flow only. Remove teacher-cache arguments or use --mode student_only."
        )

    data_root = Path(args.data_root).resolve() if args.data_root else None
    manifest_path = Path(args.manifest_path).resolve() if args.manifest_path else None
    if args.mode == "data_free":
        effective_mode = "data_free"
    elif args.mode == "student_only" and not use_teacher_cache and data_root is None:
        effective_mode = "data_free"
    else:
        effective_mode = args.mode

    if effective_mode == "full" and data_root is None:
        raise SystemExit("Mode 'full' requires --data-root.")
    if effective_mode != "data_free" and not use_teacher_cache and data_root is None:
        raise SystemExit(
            "No training input provided.\n"
            "Use one of:\n"
            "1) --data-root <dataset_root>\n"
            "2) --teacher-cache-train <train.npz> --teacher-cache-val <val.npz>\n"
            "3) Use --mode data_free to distill from deep_spectrum.h5 without task data."
        )

    deep_spectrum_model_path = Path(args.deep_spectrum_model_path).resolve()
    teacher_classifier_arg_path = Path(args.teacher_classifier_path).resolve() if args.teacher_classifier_path else None

    teacher_classifier_resolved_path: Optional[Path] = None
    if effective_mode == "student_only" and not use_teacher_cache:
        teacher_classifier_resolved_path = _resolve_teacher_classifier_path(
            explicit_path=teacher_classifier_arg_path,
            output_dir=output_dir,
        )

    audio_cfg = AudioWindowConfig(
        sample_rate=args.sample_rate,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
        max_windows_per_file=args.max_windows_per_file,
    )
    student_cfg = _resolve_student_cfg(args)

    run_cfg = DistillRunConfig(
        mode=effective_mode,
        capacity_preset=args.capacity_preset,
        data_root=data_root.as_posix() if data_root else None,
        manifest_path=manifest_path.as_posix() if manifest_path else None,
        deep_spectrum_model_path=deep_spectrum_model_path.as_posix(),
        teacher_classifier_path=(
            teacher_classifier_resolved_path.as_posix()
            if teacher_classifier_resolved_path is not None
            else (teacher_classifier_arg_path.as_posix() if teacher_classifier_arg_path else None)
        ),
        teacher_cache_train=cache_train_path.as_posix() if cache_train_path else None,
        teacher_cache_val=cache_val_path.as_posix() if cache_val_path else None,
        teacher_cache_test=cache_test_path.as_posix() if cache_test_path else None,
        synthetic_samples=args.synthetic_samples,
        synthetic_val_samples=args.synthetic_val_samples,
        output_dir=output_dir.as_posix(),
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        clipnorm=args.clipnorm,
        label_smoothing=args.label_smoothing,
        train_noise_std=args.train_noise_std,
        alpha=args.alpha,
        temperature=args.temperature,
        early_stop_patience=args.early_stop_patience,
        threshold=args.threshold,
        audio=audio_cfg,
        student=student_cfg,
    )
    save_json(output_dir / "run_config.json", asdict(run_cfg))
    save_json(output_dir / "environment.json", _environment_snapshot())

    if effective_mode == "data_free":
        _run_data_free_feature_distillation(
            args=args,
            deep_spectrum_model_path=deep_spectrum_model_path,
            output_dir=output_dir,
            student_cfg=student_cfg,
        )
        return

    teacher_classifier_path: Optional[Path] = None
    teacher_train_probs: np.ndarray
    teacher_val_probs: np.ndarray
    teacher_test_probs: Optional[np.ndarray] = None
    val_has_ground_truth = True
    test_has_ground_truth = True
    teacher_metric_mode = "ground_truth"

    if use_teacher_cache:
        train_x, train_y, teacher_train_probs, train_has_ground_truth = _load_teacher_cache_npz(cache_train_path)  # type: ignore[arg-type]
        val_x, val_y, teacher_val_probs, val_has_ground_truth = _load_teacher_cache_npz(cache_val_path)  # type: ignore[arg-type]

        if cache_test_path is not None:
            test_x, test_y, teacher_test_probs, test_has_ground_truth = _load_teacher_cache_npz(cache_test_path)
        else:
            test_x, test_y = None, None

        if not train_has_ground_truth:
            teacher_metric_mode = "pseudo_labels_from_teacher"
        if not val_has_ground_truth or (test_x is not None and not test_has_ground_truth):
            teacher_metric_mode = "mixed_ground_truth_and_teacher_pseudo"
    else:
        if data_root is None:
            raise RuntimeError("Internal error: data_root is required for raw-data flow.")

        arrays = _load_train_val(
            data_root=data_root,
            manifest_path=manifest_path,
            audio_cfg=audio_cfg,
            seed=args.seed,
        )
        test_arrays = _load_optional_test(
            data_root=data_root,
            manifest_path=manifest_path,
            audio_cfg=audio_cfg,
            seed=args.seed,
        )

        train_x = arrays["train_x"]
        train_y = arrays["train_y"]
        val_x = arrays["val_x"]
        val_y = arrays["val_y"]
        test_x = test_arrays["test_x"]
        test_y = test_arrays["test_y"]

        feature_extractor = load_deep_spectrum_feature_extractor(deep_spectrum_model_path)
        train_features = extract_deep_spectrum_features(feature_extractor, train_x, batch_size=args.batch_size)
        val_features = extract_deep_spectrum_features(feature_extractor, val_x, batch_size=args.batch_size)

        if effective_mode == "full":
            teacher_classifier = _train_teacher_classifier(train_features, train_y, seed=args.seed)
            teacher_classifier_path = output_dir / "teacher_classifier.joblib"
            joblib.dump(teacher_classifier, teacher_classifier_path)
        else:
            if teacher_classifier_resolved_path is None:
                raise RuntimeError("Internal error: teacher classifier path was not resolved for student_only mode.")
            teacher_classifier_path = teacher_classifier_resolved_path
            teacher_classifier = joblib.load(teacher_classifier_path.as_posix())

        teacher_train_probs = _normalize_teacher_probs(teacher_classifier.predict_proba(train_features))
        teacher_val_probs = _normalize_teacher_probs(teacher_classifier.predict_proba(val_features))

        if test_x is not None and test_y is not None:
            test_features = extract_deep_spectrum_features(feature_extractor, test_x, batch_size=args.batch_size)
            teacher_test_probs = _normalize_teacher_probs(teacher_classifier.predict_proba(test_features))

    data_summary: Dict[str, object] = {
        "train": class_distribution(train_y),
        "val": class_distribution(val_y),
        "label_source": {
            "train": "ground_truth" if use_teacher_cache is False or teacher_metric_mode == "ground_truth" else "teacher_pseudo_or_mixed",
            "val": "ground_truth" if val_has_ground_truth else "teacher_pseudo",
            "test": "ground_truth" if (test_has_ground_truth and test_x is not None) else ("teacher_pseudo" if test_x is not None else "not_available"),
        },
    }
    if test_x is not None and test_y is not None:
        data_summary["test"] = class_distribution(test_y)
    save_json(output_dir / "data_summary.json", data_summary)

    if val_has_ground_truth:
        teacher_val_metrics = evaluate_binary_metrics(val_y, teacher_val_probs, threshold=args.threshold)
    else:
        teacher_val_metrics = {"note": "No ground-truth labels in validation cache; using teacher outputs only."}
    save_json(output_dir / "teacher_val_metrics.json", teacher_val_metrics)  # type: ignore[arg-type]

    y_train_distill = build_distillation_targets(train_y, teacher_train_probs, num_classes=2)
    y_val_distill = build_distillation_targets(val_y, teacher_val_probs, num_classes=2)
    train_x_for_fit = _apply_train_noise(train_x, noise_std=args.train_noise_std, seed=args.seed)

    student_model = build_tiny_cryformer(input_shape=train_x.shape[1:], cfg=student_cfg)
    distill_loss = make_distillation_loss(
        alpha=args.alpha,
        temperature=args.temperature,
        label_smoothing=args.label_smoothing,
    )
    student_model.compile(
        optimizer=_build_optimizer(args),
        loss=distill_loss,
        metrics=[hard_accuracy_metric],
    )

    class_weights = compute_class_weights(train_y)
    sample_weights = np.where(train_y == 1, class_weights[1], class_weights[0]).astype(np.float32)

    best_student_path = output_dir / "student_best.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=best_student_path.as_posix(),
            monitor="val_loss",
            save_best_only=True,
        ),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.early_stop_patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = student_model.fit(
        x=train_x_for_fit,
        y=y_train_distill,
        validation_data=(val_x, y_val_distill),
        sample_weight=sample_weights,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    save_json(output_dir / "student_train_history.json", history.history)
    diagnostics = _build_training_diagnostics(history.history)
    save_json(output_dir / "training_diagnostics.json", diagnostics)

    final_student_path = output_dir / "student_final.keras"
    student_model.save(final_student_path.as_posix())

    student_val_logits = student_model.predict(val_x, batch_size=args.batch_size, verbose=0)
    student_val_probs = probabilities_from_logits(student_val_logits)
    if val_has_ground_truth:
        student_val_metrics = evaluate_binary_metrics(val_y, student_val_probs, threshold=args.threshold)
    else:
        student_val_metrics = _distillation_alignment_metrics(teacher_val_probs, student_val_probs)
    save_json(output_dir / "student_val_metrics.json", student_val_metrics)

    metrics_bundle: Dict[str, object] = {
        "metric_mode": teacher_metric_mode,
        "training_diagnostics_status": diagnostics.get("status", "unknown"),
        "teacher_val": teacher_val_metrics,
        "student_val": student_val_metrics,
    }

    if test_x is not None and test_y is not None:
        student_test_logits = student_model.predict(test_x, batch_size=args.batch_size, verbose=0)
        student_test_probs = probabilities_from_logits(student_test_logits)
        if test_has_ground_truth:
            if teacher_test_probs is None:
                raise RuntimeError("Internal error: missing teacher test probabilities.")
            teacher_test_metrics = evaluate_binary_metrics(test_y, teacher_test_probs, threshold=args.threshold)
            student_test_metrics = evaluate_binary_metrics(test_y, student_test_probs, threshold=args.threshold)
        else:
            if teacher_test_probs is None:
                raise RuntimeError("Internal error: missing teacher test probabilities.")
            teacher_test_metrics = {"note": "No ground-truth labels in test cache; using teacher outputs only."}
            student_test_metrics = _distillation_alignment_metrics(teacher_test_probs, student_test_probs)

        save_json(output_dir / "teacher_test_metrics.json", teacher_test_metrics)
        save_json(output_dir / "student_test_metrics.json", student_test_metrics)
        metrics_bundle["teacher_test"] = teacher_test_metrics
        metrics_bundle["student_test"] = student_test_metrics

    save_json(output_dir / "metrics_summary.json", metrics_bundle)

    teacher_artifact = {
        "deep_spectrum_model_path": deep_spectrum_model_path.as_posix(),
        "classifier_path": teacher_classifier_path.as_posix() if teacher_classifier_path else None,
        "teacher_output_cache_only": use_teacher_cache,
    }
    save_json(output_dir / "teacher_artifact.json", teacher_artifact)

    print(json.dumps(metrics_bundle, indent=2))
    print(f"Artifacts saved in: {output_dir.as_posix()}")


if __name__ == "__main__":
    main()
    # python src/hibaby_cry_detection/train_distilled_student.py `
    #   --data-root C:\path\to\data `
    #   --teacher-classifier-path models/hibaby_cry_detection_model/upgrade_artifacts/teacher_classifier.joblib `
    #   --deep-spectrum-model-path models/hibaby_cry_detection_model/deep_spectrum.h5 `
    #   --output-dir models/hibaby_cry_detection_model/upgrade_artifacts `
    #   --epochs 35 --batch-size 32 --alpha 0.7 --temperature 3.0
