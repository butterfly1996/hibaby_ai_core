# Cry Model Upgrade (Teacher -> Student Distillation)

## Files Added
- `upgrade_common.py`: shared data loading, mel-window prep, model builders, metrics utilities.
- `train_distilled_student.py`: distills to `TinyCryFormer` with mode control:
  - `student_only` (default): train only student from teacher outputs.
  - `full`: train teacher classifier first, then student.
- `compare_teacher_student.py`: compares teacher vs student on one split and outputs plots + observation report.
- `models/hibaby_cry_detection_model/doc/improvement_plan_transformer_distill.md`: optimization plan.

## Dataset Input
Use one of the two formats below.

### Option A: Folder structure
```text
<data_root>/
  train/
    cry/*.wav
    non_cry/*.wav
  val/
    cry/*.wav
    non_cry/*.wav
  test/
    cry/*.wav
    non_cry/*.wav
```

### Option B: Manifest CSV
Required columns: `audio_path,label,split`

Example:
```csv
audio_path,label,split
train/clip_001.wav,1,train
train/clip_002.wav,0,train
val/clip_003.wav,1,val
test/clip_010.wav,0,test
```

## Train Distilled Student
Default behavior now: if you run without `--data-root` and without cache paths, the script auto-switches to `data_free` mode and distills from `deep_spectrum.h5` using synthetic mel inputs.

### A) Distill from teacher output cache only (no `--data-root`)
Prepare cache files (`.npz`) with:
- Required keys: `x`, `teacher_probs`
- Optional key: `y` (ground-truth label, 0/1)
- Zero-arg convenience: if `teacher_cache_train.npz` and `teacher_cache_val.npz` exist in `--output-dir`, you can run `python train_distilled_student.py` without extra input arguments.

```powershell
python src/hibaby_cry_detection/train_distilled_student.py `
  --teacher-cache-train C:\path\to\teacher_cache_train.npz `
  --teacher-cache-val C:\path\to\teacher_cache_val.npz `
  --teacher-cache-test C:\path\to\teacher_cache_test.npz `
  --output-dir models/hibaby_cry_detection_model/upgrade_artifacts `
  --epochs 35 --batch-size 32 --alpha 0.7 --temperature 3.0
```

### B) Distill from raw data with existing teacher classifier
Default is `student_only` mode (compact first), so provide a pretrained teacher classifier:
```powershell
python src/hibaby_cry_detection/train_distilled_student.py `
  --data-root C:\path\to\data `
  --teacher-classifier-path models/hibaby_cry_detection_model/upgrade_artifacts/teacher_classifier.joblib `
  --deep-spectrum-model-path models/hibaby_cry_detection_model/deep_spectrum.h5 `
  --output-dir models/hibaby_cry_detection_model/upgrade_artifacts `
  --epochs 35 --batch-size 32 --alpha 0.7 --temperature 3.0
```

### C) Train teacher classifier + student together
If teacher classifier is not available yet, run once in `full` mode:
```powershell
python src/hibaby_cry_detection/train_distilled_student.py `
  --data-root C:\path\to\data `
  --mode full `
  --deep-spectrum-model-path models/hibaby_cry_detection_model/deep_spectrum.h5 `
  --output-dir models/hibaby_cry_detection_model/upgrade_artifacts `
  --epochs 35 --batch-size 32 --alpha 0.7 --temperature 3.0
```

Optional manifest:
```powershell
python src/hibaby_cry_detection/train_distilled_student.py `
  --data-root C:\path\to\data `
  --teacher-classifier-path models/hibaby_cry_detection_model/upgrade_artifacts/teacher_classifier.joblib `
  --manifest-path C:\path\to\manifest.csv
```

## Compare Teacher vs Student
```powershell
python src/hibaby_cry_detection/compare_teacher_student.py `
  --data-root C:\path\to\data `
  --deep-spectrum-model-path models/hibaby_cry_detection_model/deep_spectrum.h5 `
  --teacher-classifier-path models/hibaby_cry_detection_model/upgrade_artifacts/teacher_classifier.joblib `
  --student-model-path models/hibaby_cry_detection_model/upgrade_artifacts/student_best.keras `
  --output-dir models/hibaby_cry_detection_model/compare_outputs
```

## Output Artifacts
- Metrics JSON: `metrics_summary.json`, `comparison_summary.json`
- Training diagnostics: `training_diagnostics.json` (overfit/underfit/stable + recommendations)
- Plots: confusion matrices, ROC curve, PR curve, metric bar chart
- Explainability: student saliency PNGs
- Report: `observations.md`

## Troubleshooting Val Loss
If `loss` decreases while `val_loss` increases, try:
```powershell
python src/hibaby_cry_detection/train_distilled_student.py `
  --capacity-preset large `
  --learning-rate 5e-5 `
  --weight-decay 3e-4 `
  --label-smoothing 0.08 `
  --train-noise-std 0.02
```
