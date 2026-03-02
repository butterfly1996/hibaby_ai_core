# Cry Detection Accuracy + Efficiency Improvement Plan

## 1) Baseline (Current)
- Inference flow: high-pass preprocessing -> 5s mel windows (4s overlap) -> `deep_spectrum.h5` penultimate features -> external SVM -> heuristic event smoothing.
- Main limitations:
  - Two-stage model (`CNN feature extractor + SVM`) is harder to optimize end-to-end.
  - Large teacher backbone (`deep_spectrum.h5`) is expensive for on-device/real-time usage.
  - Limited calibration and probability quality for threshold-sensitive event detection.

## 2) Target Metrics
- Primary: improve `F1` on cry class and reduce false negatives.
- Secondary: keep or improve `ROC-AUC`, `PR-AUC`, and calibration quality.
- Efficiency goals:
  - Student size <= 25% of teacher pipeline size.
  - Student latency <= 40% of teacher latency on same batch size.
  - Deterministic training/evaluation artifacts (seeded runs + config snapshots).

## 3) Data-Centric Improvements
- Standardize dataset format:
  - Preferred folder structure: `data/{train,val,test}/{cry,non_cry}/*.wav`
  - Or CSV manifest with `audio_path,label,split`.
- Use clip-to-window conversion aligned with original method:
  - 5-second windows, 1-second hop.
  - 225x225 mel representation (compatible with `deep_spectrum.h5` input).
- Balance strategy:
  - Class weighting + optional under/over-sampling during training.
  - Per-split class distribution report before training.

## 4) Model Strategy
- Teacher:
  - Keep `deep_spectrum.h5` frozen as feature extractor (penultimate layer).
  - Train calibrated classifier head on extracted features (SVM or logistic head).
- Student:
  - Compact transformer (`TinyCryFormer`) operating directly on 225x225 mel input.
  - Patch embedding + 2-4 lightweight transformer blocks + global pooling head.
- Distillation:
  - Loss = `(1 - alpha) * CE(hard_labels) + alpha * KL(teacher_soft, student_soft / T) * T^2`.
  - Tune `alpha` and `temperature` with validation F1 as selection criterion.

## 5) Training Plan (Deterministic)
- Fix seeds for Python/NumPy/TensorFlow and snapshot config to output directory.
- Stage A: train teacher classifier on frozen deep-spectrum features.
- Stage B: train student with hard labels + teacher soft targets.
- Stage C: optional fine-tune student with focal loss (low LR) for cry-recall recovery.
- Save:
  - Best student checkpoint
  - Teacher classifier artifact
  - Metrics JSON and confusion matrices
  - Plot artifacts (ROC, PR, metric bars)

## 6) Evaluation + Analysis
- Compare teacher vs student on identical test windows:
  - Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC.
  - Latency (ms/sample) and artifact size (MB).
- Visualization:
  - Confusion matrices
  - ROC and PR curves
  - Side-by-side metric bar chart
- Observation report:
  - Automatically explain which model wins per metric.
  - Highlight tradeoff (accuracy vs latency/size).
  - Recommend deployment threshold adjustment based on PR curve.

## 7) Production Optimization Checklist
- Export student in `.keras` + optional quantized format (TFLite/ONNX in follow-up).
- Add confidence threshold and temporal smoothing at inference.
- Add drift monitoring: class prior shift + confidence histogram shift by week.
- Gate promotion only when student meets:
  - F1 tolerance to teacher
  - latency and size targets
  - stable behavior across validation slices.
