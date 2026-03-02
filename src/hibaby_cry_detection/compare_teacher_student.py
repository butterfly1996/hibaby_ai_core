from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from tensorflow import keras

try:
    from .upgrade_common import (
        AudioWindowConfig,
        build_split_arrays,
        ensure_dir,
        evaluate_binary_metrics,
        extract_deep_spectrum_features,
        load_deep_spectrum_feature_extractor,
        measure_latency_ms,
        probabilities_from_logits,
        save_json,
        set_global_determinism,
    )
except ImportError:
    from upgrade_common import (  # type: ignore
        AudioWindowConfig,
        build_split_arrays,
        ensure_dir,
        evaluate_binary_metrics,
        extract_deep_spectrum_features,
        load_deep_spectrum_feature_extractor,
        measure_latency_ms,
        probabilities_from_logits,
        save_json,
        set_global_determinism,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare deep_spectrum teacher pipeline and TinyCryFormer student."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument(
        "--deep-spectrum-model-path",
        default="models/hibaby_cry_detection_model/deep_spectrum.h5",
    )
    parser.add_argument(
        "--teacher-classifier-path",
        required=True,
        help="Path to teacher classifier (.joblib) trained on deep-spectrum features.",
    )
    parser.add_argument("--student-model-path", required=True, help="Path to student .keras model.")
    parser.add_argument(
        "--output-dir",
        default="models/hibaby_cry_detection_model/compare_outputs",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--latency-batch-size", type=int, default=16)
    parser.add_argument("--saliency-samples", type=int, default=6)

    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--window-sec", type=float, default=5.0)
    parser.add_argument("--hop-sec", type=float, default=1.0)
    parser.add_argument("--n-fft", type=int, default=980)
    parser.add_argument("--hop-length", type=int, default=490)
    parser.add_argument("--n-mels", type=int, default=225)
    parser.add_argument("--max-windows-per-file", type=int, default=128)

    return parser.parse_args()


def _plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, title: str, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["non_cry", "cry"],
        yticklabels=["non_cry", "cry"],
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(path.as_posix(), dpi=160)
    plt.close()


def _plot_roc_pr(
    y_true: np.ndarray,
    teacher_probs: np.ndarray,
    student_probs: np.ndarray,
    output_dir: Path,
) -> None:
    try:
        t_fpr, t_tpr, _ = roc_curve(y_true, teacher_probs[:, 1])
        s_fpr, s_tpr, _ = roc_curve(y_true, student_probs[:, 1])

        plt.figure(figsize=(6, 5))
        plt.plot(t_fpr, t_tpr, label="Teacher")
        plt.plot(s_fpr, s_tpr, label="Student")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.title("ROC Curve")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.tight_layout()
        plt.savefig((output_dir / "roc_curve.png").as_posix(), dpi=160)
        plt.close()
    except ValueError:
        pass

    try:
        t_p, t_r, _ = precision_recall_curve(y_true, teacher_probs[:, 1])
        s_p, s_r, _ = precision_recall_curve(y_true, student_probs[:, 1])

        plt.figure(figsize=(6, 5))
        plt.plot(t_r, t_p, label="Teacher")
        plt.plot(s_r, s_p, label="Student")
        plt.title("Precision-Recall Curve")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.legend()
        plt.tight_layout()
        plt.savefig((output_dir / "pr_curve.png").as_posix(), dpi=160)
        plt.close()
    except ValueError:
        pass


def _plot_metric_bars(metrics: Dict[str, Dict[str, float]], output_path: Path) -> None:
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    teacher_values = [metrics["teacher"][key] for key in keys]
    student_values = [metrics["student"][key] for key in keys]

    x = np.arange(len(keys))
    width = 0.35
    plt.figure(figsize=(8, 4.6))
    plt.bar(x - width / 2, teacher_values, width, label="Teacher")
    plt.bar(x + width / 2, student_values, width, label="Student")
    plt.xticks(x, keys, rotation=25)
    plt.ylim(0.0, 1.0)
    plt.title("Metric Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path.as_posix(), dpi=160)
    plt.close()


def _save_student_saliency(
    student_model: keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    sources: list[str],
    output_dir: Path,
    sample_count: int,
) -> None:
    indices = np.where(y_test == 1)[0].tolist()
    if not indices:
        indices = list(range(min(sample_count, len(y_test))))
    else:
        indices = indices[:sample_count]
    if not indices:
        return

    x_batch = tf.convert_to_tensor(x_test[indices], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x_batch)
        logits = student_model(x_batch, training=False)
        target_score = logits[:, 1]
    grads = tape.gradient(target_score, x_batch).numpy()
    saliency = np.max(np.abs(grads), axis=-1)

    for idx, source_idx in enumerate(indices):
        mel = x_test[source_idx, :, :, 0]
        sal = saliency[idx]
        sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-7)

        plt.figure(figsize=(7, 3.2))
        plt.subplot(1, 2, 1)
        plt.imshow(mel, origin="lower", aspect="auto", cmap="magma")
        plt.title("Input Mel")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(mel, origin="lower", aspect="auto", cmap="gray")
        plt.imshow(sal, origin="lower", aspect="auto", cmap="jet", alpha=0.45)
        plt.title("Student Saliency")
        plt.axis("off")

        source_name = Path(sources[source_idx]).name if source_idx < len(sources) else f"sample_{idx}"
        out_path = output_dir / f"saliency_{idx:02d}_{source_name}.png"
        plt.tight_layout()
        plt.savefig(out_path.as_posix(), dpi=150)
        plt.close()


def _size_mb(path: Path) -> float:
    return path.stat().st_size / (1024.0 * 1024.0)


def _observation_report(
    teacher_metrics: Dict[str, float],
    student_metrics: Dict[str, float],
    teacher_latency_ms: float,
    student_latency_ms: float,
    teacher_size_mb: float,
    student_size_mb: float,
) -> str:
    lines = []
    lines.append("# Teacher vs Student Observations")
    lines.append("")
    lines.append("## Core Results")
    lines.append(
        f"- Teacher F1: {teacher_metrics['f1']:.4f}, Student F1: {student_metrics['f1']:.4f}"
    )
    lines.append(
        f"- Teacher Recall: {teacher_metrics['recall']:.4f}, Student Recall: {student_metrics['recall']:.4f}"
    )
    lines.append(
        f"- Teacher PR-AUC: {teacher_metrics['pr_auc']:.4f}, Student PR-AUC: {student_metrics['pr_auc']:.4f}"
    )
    lines.append(
        f"- Teacher latency (ms/sample): {teacher_latency_ms:.3f}, "
        f"Student latency (ms/sample): {student_latency_ms:.3f}"
    )
    lines.append(
        f"- Teacher artifact size (MB): {teacher_size_mb:.2f}, "
        f"Student artifact size (MB): {student_size_mb:.2f}"
    )
    lines.append("")

    lines.append("## Interpretation")
    f1_delta = student_metrics["f1"] - teacher_metrics["f1"]
    recall_delta = student_metrics["recall"] - teacher_metrics["recall"]
    pr_auc_delta = student_metrics["pr_auc"] - teacher_metrics["pr_auc"]

    if f1_delta > 0.01:
        lines.append("- Student improves cry-detection balance (higher F1), indicating distillation transferred useful teacher signal.")
    elif f1_delta < -0.01:
        lines.append("- Student underperforms on F1; increase model depth/width or reduce distillation alpha to recover hard-label fit.")
    else:
        lines.append("- Student F1 is close to teacher, indicating successful compression with minimal classification loss.")

    if recall_delta > 0.01:
        lines.append("- Student recall is higher, which can reduce missed cry events.")
    elif recall_delta < -0.01:
        lines.append("- Student recall is lower; threshold tuning or class-imbalance reweighting is recommended.")
    else:
        lines.append("- Recall is broadly matched between models.")

    if pr_auc_delta > 0.01:
        lines.append("- Better PR-AUC suggests stronger ranking quality for cry-positive windows.")
    elif pr_auc_delta < -0.01:
        lines.append("- PR-AUC drop suggests student confidence ranking needs calibration.")
    else:
        lines.append("- PR-AUC is comparable across models.")

    latency_ratio = student_latency_ms / max(teacher_latency_ms, 1e-8)
    size_ratio = student_size_mb / max(teacher_size_mb, 1e-8)
    lines.append(
        f"- Efficiency: latency ratio={latency_ratio:.3f}, size ratio={size_ratio:.3f}. "
        "Lower is better for deployment."
    )

    lines.append("")
    lines.append("## Recommendation")
    if f1_delta >= -0.01 and latency_ratio <= 0.6 and size_ratio <= 0.5:
        lines.append("- Student is a good deployment candidate; proceed with threshold tuning on validation slices.")
    else:
        lines.append("- Keep teacher as reference and iterate student hyperparameters before production cutover.")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = _parse_args()
    set_global_determinism(args.seed)

    data_root = Path(args.data_root).resolve()
    manifest_path = Path(args.manifest_path).resolve() if args.manifest_path else None
    deep_spectrum_model_path = Path(args.deep_spectrum_model_path).resolve()
    teacher_classifier_path = Path(args.teacher_classifier_path).resolve()
    student_model_path = Path(args.student_model_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    ensure_dir(output_dir)

    audio_cfg = AudioWindowConfig(
        sample_rate=args.sample_rate,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
        max_windows_per_file=args.max_windows_per_file,
    )

    x_test, y_test, sources = build_split_arrays(
        data_root=data_root,
        split="test",
        audio_cfg=audio_cfg,
        manifest_path=manifest_path,
        seed=args.seed,
        shuffle=False,
    )
    if len(y_test) == 0:
        raise ValueError("Test split is empty; comparison requires a test set.")

    feature_extractor = load_deep_spectrum_feature_extractor(deep_spectrum_model_path)
    teacher_classifier = joblib.load(teacher_classifier_path.as_posix())
    student_model = keras.models.load_model(student_model_path.as_posix(), compile=False)

    teacher_features = extract_deep_spectrum_features(feature_extractor, x_test, batch_size=args.batch_size)
    teacher_probs = teacher_classifier.predict_proba(teacher_features)

    student_logits = student_model.predict(x_test, batch_size=args.batch_size, verbose=0)
    student_probs = probabilities_from_logits(student_logits)

    teacher_metrics = evaluate_binary_metrics(y_test, teacher_probs, threshold=args.threshold)
    student_metrics = evaluate_binary_metrics(y_test, student_probs, threshold=args.threshold)

    teacher_pred = (teacher_probs[:, 1] >= args.threshold).astype(np.int32)
    student_pred = (student_probs[:, 1] >= args.threshold).astype(np.int32)

    _plot_confusion(y_test, teacher_pred, "Teacher Confusion Matrix", output_dir / "teacher_confusion_matrix.png")
    _plot_confusion(y_test, student_pred, "Student Confusion Matrix", output_dir / "student_confusion_matrix.png")
    _plot_roc_pr(y_test, teacher_probs, student_probs, output_dir=output_dir)
    _plot_metric_bars(
        metrics={"teacher": teacher_metrics, "student": student_metrics},
        output_path=output_dir / "metric_comparison.png",
    )
    _save_student_saliency(
        student_model=student_model,
        x_test=x_test,
        y_test=y_test,
        sources=sources,
        output_dir=output_dir,
        sample_count=args.saliency_samples,
    )

    latency_inputs = x_test[: min(args.latency_batch_size, len(x_test))]
    teacher_latency = measure_latency_ms(
        predict_fn=lambda batch: teacher_classifier.predict_proba(
            extract_deep_spectrum_features(feature_extractor, batch, batch_size=args.batch_size)
        ),
        x_batch=latency_inputs,
    )
    student_latency = measure_latency_ms(
        predict_fn=lambda batch: probabilities_from_logits(
            student_model.predict(batch, batch_size=args.batch_size, verbose=0)
        ),
        x_batch=latency_inputs,
    )

    teacher_size = _size_mb(deep_spectrum_model_path) + _size_mb(teacher_classifier_path)
    student_size = _size_mb(student_model_path)

    summary = {
        "teacher_metrics": teacher_metrics,
        "student_metrics": student_metrics,
        "teacher_latency_ms_per_sample": teacher_latency,
        "student_latency_ms_per_sample": student_latency,
        "teacher_artifact_size_mb": teacher_size,
        "student_artifact_size_mb": student_size,
    }
    save_json(output_dir / "comparison_summary.json", summary)

    report = _observation_report(
        teacher_metrics=teacher_metrics,
        student_metrics=student_metrics,
        teacher_latency_ms=teacher_latency,
        student_latency_ms=student_latency,
        teacher_size_mb=teacher_size,
        student_size_mb=student_size,
    )
    (output_dir / "observations.md").write_text(report, encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Comparison artifacts saved in: {output_dir.as_posix()}")


if __name__ == "__main__":
    main()
