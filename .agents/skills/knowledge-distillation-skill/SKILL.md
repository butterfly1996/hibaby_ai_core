---
name: KD_XAI_PRODUCTION
description: >
  Run knowledge distillation (teacher->student) and explainability analysis (XAI)
  with notebook-friendly outputs and production-runnable, deterministic artifacts.
---

## Goal
- Run **Knowledge Distillation** (teacher → student) with config-driven training.
- Generate **XAI reports** in:
  - **Notebook mode** (plots + interactive review)
  - **Production mode** (deterministic JSON + summary stats)

## Inputs
- task_type: classification | regression | ranking | seq2seq
- teacher: checkpoint/tag/endpoint
- student: architecture/checkpoint
- data: train/val/test spec
- targets: metric tolerance + latency goals
- xai: method + slices + top_k + output format

## Outputs
- student model artifacts (best/last), metrics, benchmarks
- XAI artifacts: plots (notebook) + JSON schema outputs (prod)
- reproducibility: config snapshot, seeds, versions

## Default approach
- KD: soft logits + hard labels (alpha, temperature)
- XAI: SHAP (tabular), Captum IG (DL), plus drift/stability checks

## Quality gates
- Student within tolerance of teacher on key metrics
- Meets latency/throughput constraints
- XAI stability + teacher-vs-student attribution divergence reported


