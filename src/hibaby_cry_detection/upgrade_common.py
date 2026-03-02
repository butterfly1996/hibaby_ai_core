from __future__ import annotations

import csv
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tensorflow import keras


CRY_LABEL_NAMES = {"cry", "crying", "positive", "pos", "1", "yes"}
NON_CRY_LABEL_NAMES = {"non_cry", "non-cry", "not_cry", "negative", "neg", "0", "no"}


@dataclass
class AudioWindowConfig:
    sample_rate: int = 22050
    window_sec: float = 5.0
    hop_sec: float = 1.0
    n_fft: int = 980
    hop_length: int = 490
    n_mels: int = 225
    mel_floor_db: float = -80.0
    max_windows_per_file: int = 128


@dataclass
class TinyCryFormerConfig:
    patch_size: int = 15
    embed_dim: int = 128
    depth: int = 3
    num_heads: int = 4
    mlp_dim: int = 256
    dropout: float = 0.1
    num_classes: int = 2


def set_global_determinism(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _to_json_compatible(value):
    if isinstance(value, dict):
        return {str(k): _to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json_compatible(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return value.as_posix()
    return value


def save_json(path: Path, payload: Dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_to_json_compatible(payload), handle, indent=2, sort_keys=True)


def save_dataclass(path: Path, obj) -> None:
    save_json(path, asdict(obj))


def _normalize_label_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def label_from_name(name: str) -> Optional[int]:
    normalized = _normalize_label_name(name)
    if normalized in CRY_LABEL_NAMES:
        return 1
    if normalized in NON_CRY_LABEL_NAMES:
        return 0
    return None


def load_index_from_directory(data_root: Path, split: str) -> List[Tuple[Path, int]]:
    split_dir = data_root / split
    if not split_dir.exists():
        return []

    rows: List[Tuple[Path, int]] = []
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = label_from_name(class_dir.name)
        if label is None:
            continue
        for audio_path in sorted(class_dir.rglob("*.wav")):
            rows.append((audio_path, label))
    return rows


def load_index_from_manifest(manifest_path: Path, split: str, base_dir: Optional[Path]) -> List[Tuple[Path, int]]:
    rows: List[Tuple[Path, int]] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"audio_path", "label", "split"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"Manifest must contain columns {sorted(required)}. "
                f"Found: {reader.fieldnames}"
            )
        for line in reader:
            if line["split"].strip().lower() != split.strip().lower():
                continue
            label_text = line["label"].strip()
            try:
                label = int(float(label_text))
            except ValueError:
                label = label_from_name(label_text)
                if label is None:
                    raise ValueError(
                        f"Unsupported label '{label_text}' in manifest. "
                        "Use 0/1 or label names like cry/non_cry."
                    )
            audio_path = Path(line["audio_path"])
            if not audio_path.is_absolute():
                if base_dir is None:
                    raise ValueError(
                        "Relative audio_path found in manifest, but no data_root/base_dir provided."
                    )
                audio_path = (base_dir / audio_path).resolve()
            rows.append((audio_path, int(label)))
    return rows


def load_split_index(
    data_root: Path,
    split: str,
    manifest_path: Optional[Path] = None,
) -> List[Tuple[Path, int]]:
    if manifest_path is not None:
        return load_index_from_manifest(manifest_path, split, base_dir=data_root)
    return load_index_from_directory(data_root, split)


def _window_frame_counts(cfg: AudioWindowConfig) -> Tuple[int, int]:
    frames_per_window = int(round(cfg.window_sec * cfg.sample_rate / cfg.hop_length))
    frames_per_hop = int(round(cfg.hop_sec * cfg.sample_rate / cfg.hop_length))
    return max(frames_per_window, 1), max(frames_per_hop, 1)


def _mel_db_clip(y: np.ndarray, cfg: AudioWindowConfig) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        fmax=None,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = np.maximum(mel_db, cfg.mel_floor_db)
    mel_db = mel_db - cfg.mel_floor_db
    mel_db = np.clip(mel_db, 0.0, abs(cfg.mel_floor_db))
    return mel_db


def extract_mel_windows(audio_path: Path, cfg: AudioWindowConfig) -> List[np.ndarray]:
    y, _ = librosa.load(audio_path.as_posix(), sr=cfg.sample_rate, mono=True)
    mel_db = _mel_db_clip(y, cfg)

    frames_per_window, frames_per_hop = _window_frame_counts(cfg)
    num_frames = mel_db.shape[1]
    if num_frames == 0:
        return []

    starts = list(range(0, max(num_frames - frames_per_window, 0) + 1, frames_per_hop))
    if not starts:
        starts = [0]

    windows: List[np.ndarray] = []
    for start in starts:
        end = start + frames_per_window
        window = mel_db[:, start:end]
        if window.shape[1] != frames_per_window:
            window = librosa.util.fix_length(window, size=frames_per_window, axis=1)
        windows.append((window / abs(cfg.mel_floor_db)).astype(np.float32))
        if len(windows) >= cfg.max_windows_per_file:
            break
    return windows


def build_split_arrays(
    data_root: Path,
    split: str,
    audio_cfg: AudioWindowConfig,
    manifest_path: Optional[Path] = None,
    seed: int = 42,
    shuffle: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    records = load_split_index(data_root=data_root, split=split, manifest_path=manifest_path)
    if not records:
        raise ValueError(
            f"No audio files found for split='{split}'. "
            "Check folder structure data/{split}/{cry,non_cry}/*.wav "
            "or provide a valid manifest CSV."
        )

    x_data: List[np.ndarray] = []
    y_data: List[int] = []
    sources: List[str] = []
    for audio_path, label in records:
        try:
            windows = extract_mel_windows(audio_path=audio_path, cfg=audio_cfg)
        except Exception:
            continue
        for window in windows:
            x_data.append(window[:, :, np.newaxis])
            y_data.append(label)
            sources.append(audio_path.as_posix())

    x = np.asarray(x_data, dtype=np.float32)
    y = np.asarray(y_data, dtype=np.int32)
    if len(y) == 0:
        raise ValueError(
            f"No valid windows produced for split='{split}'. "
            "Check audio files and preprocessing parameters."
        )

    if shuffle:
        rng = np.random.default_rng(seed)
        permutation = rng.permutation(len(y))
        x = x[permutation]
        y = y[permutation]
        sources = [sources[idx] for idx in permutation.tolist()]

    return x, y, sources


def class_distribution(y: np.ndarray) -> Dict[str, int]:
    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())
    return {"non_cry": negatives, "cry": positives, "total": int(len(y))}


def compute_class_weights(y: np.ndarray) -> Dict[int, float]:
    positives = max(float((y == 1).sum()), 1.0)
    negatives = max(float((y == 0).sum()), 1.0)
    total = positives + negatives
    return {
        0: total / (2.0 * negatives),
        1: total / (2.0 * positives),
    }


def load_deep_spectrum_feature_extractor(model_path: Path) -> keras.Model:
    model = keras.models.load_model(model_path.as_posix(), compile=False)
    if len(model.layers) < 2:
        raise ValueError("deep_spectrum model has fewer than 2 layers; cannot build feature extractor.")
    return keras.Model(inputs=model.input, outputs=model.layers[-2].output, name="deep_spectrum_feature_extractor")


def extract_deep_spectrum_features(
    feature_extractor: keras.Model,
    x_mel: np.ndarray,
    batch_size: int = 64,
) -> np.ndarray:
    features = feature_extractor.predict(x_mel, batch_size=batch_size, verbose=0)
    return np.asarray(features, dtype=np.float32)


def transformer_encoder_block(
    x: tf.Tensor,
    embed_dim: int,
    num_heads: int,
    mlp_dim: int,
    dropout: float,
) -> tf.Tensor:
    residual = x
    x = keras.layers.LayerNormalization(epsilon=1e-6)(x)
    x = keras.layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=embed_dim // num_heads,
        dropout=dropout,
    )(x, x)
    x = keras.layers.Add()([residual, x])

    residual = x
    x = keras.layers.LayerNormalization(epsilon=1e-6)(x)
    x = keras.layers.Dense(mlp_dim, activation=tf.nn.gelu)(x)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.Dense(embed_dim)(x)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.Add()([residual, x])
    return x


def build_tiny_cryformer(
    input_shape: Tuple[int, int, int],
    cfg: TinyCryFormerConfig,
) -> keras.Model:
    inputs = keras.Input(shape=input_shape, name="mel_input")

    x = keras.layers.Conv2D(
        filters=cfg.embed_dim,
        kernel_size=cfg.patch_size,
        strides=cfg.patch_size,
        padding="valid",
        name="patch_embedding",
    )(inputs)
    patch_h = x.shape[1]
    patch_w = x.shape[2]
    if patch_h is None or patch_w is None:
        raise ValueError("Static patch dimensions are required for positional embeddings.")
    num_patches = int(patch_h) * int(patch_w)

    x = keras.layers.Reshape((num_patches, cfg.embed_dim), name="flatten_patches")(x)

    positions = tf.range(start=0, limit=num_patches, delta=1)
    pos_embed = keras.layers.Embedding(input_dim=num_patches, output_dim=cfg.embed_dim, name="position_embedding")
    x = x + pos_embed(positions)

    for _ in range(cfg.depth):
        x = transformer_encoder_block(
            x=x,
            embed_dim=cfg.embed_dim,
            num_heads=cfg.num_heads,
            mlp_dim=cfg.mlp_dim,
            dropout=cfg.dropout,
        )

    x = keras.layers.LayerNormalization(epsilon=1e-6)(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dropout(cfg.dropout)(x)
    logits = keras.layers.Dense(cfg.num_classes, name="logits")(x)
    return keras.Model(inputs=inputs, outputs=logits, name="TinyCryFormer")


def to_one_hot(y: np.ndarray, num_classes: int = 2) -> np.ndarray:
    return keras.utils.to_categorical(y.astype(np.int32), num_classes=num_classes).astype(np.float32)


def build_distillation_targets(
    hard_labels: np.ndarray,
    teacher_probs: np.ndarray,
    num_classes: int = 2,
) -> np.ndarray:
    hard_one_hot = to_one_hot(hard_labels, num_classes=num_classes)
    teacher_probs = np.asarray(teacher_probs, dtype=np.float32)
    return np.concatenate([hard_one_hot, teacher_probs], axis=1)


def make_distillation_loss(
    alpha: float,
    temperature: float,
    label_smoothing: float = 0.0,
) -> Callable[[tf.Tensor, tf.Tensor], tf.Tensor]:
    ce = keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    kl = keras.losses.KLDivergence()

    def loss_fn(y_true: tf.Tensor, y_pred_logits: tf.Tensor) -> tf.Tensor:
        hard = y_true[:, :2]
        soft_teacher = y_true[:, 2:]

        student_probs = tf.nn.softmax(y_pred_logits, axis=-1)
        hard_loss = ce(hard, student_probs)

        student_soft = tf.nn.softmax(y_pred_logits / temperature, axis=-1)
        distill_loss = kl(soft_teacher, student_soft) * (temperature ** 2)

        return (1.0 - alpha) * hard_loss + alpha * distill_loss

    return loss_fn


def hard_accuracy_metric(y_true: tf.Tensor, y_pred_logits: tf.Tensor) -> tf.Tensor:
    hard = y_true[:, :2]
    return keras.metrics.categorical_accuracy(hard, tf.nn.softmax(y_pred_logits, axis=-1))


def probabilities_from_logits(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def evaluate_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(np.int32)
    probs = np.asarray(probs, dtype=np.float32)
    positive_scores = probs[:, 1]
    y_pred = (positive_scores >= threshold).astype(np.int32)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, positive_scores))
    except ValueError:
        metrics["roc_auc"] = float("nan")
    try:
        metrics["pr_auc"] = float(average_precision_score(y_true, positive_scores))
    except ValueError:
        metrics["pr_auc"] = float("nan")
    return metrics


def measure_latency_ms(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x_batch: np.ndarray,
    warmup_runs: int = 3,
    timed_runs: int = 10,
) -> float:
    for _ in range(warmup_runs):
        _ = predict_fn(x_batch)

    start = time.perf_counter()
    for _ in range(timed_runs):
        _ = predict_fn(x_batch)
    elapsed = time.perf_counter() - start

    return (elapsed * 1000.0) / (timed_runs * max(len(x_batch), 1))
