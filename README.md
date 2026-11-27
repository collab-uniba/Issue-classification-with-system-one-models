# Benchmarking large language models for automated labeling: The case of issue report classification
 
Replication material for:
 
> Giuseppe Colavito, Filippo Lanubile, Nicole Novielli.
> "Benchmarking large language models for automated labeling: The case of issue report classification."
> *Information and Software Technology*, 2025, 107758. ISSN 0950-5849.
> https://doi.org/10.1016/j.infsof.2025.107758
 
## Contents
 
- [Datasets](#datasets)
- [Laya: training and evaluation](#laya-training-and-evaluation)
  - [1. Environment setup](#1-environment-setup)
  - [2. Dataset format](#2-dataset-format)
  - [3. Check your data first (smoke test)](#3-check-your-data-first-smoke-test)
  - [4. Fine-tune Laya](#4-fine-tune-laya)
  - [5. Adapt an existing checkpoint to another dataset](#5-adapt-an-existing-checkpoint-to-another-dataset)
  - [6. Evaluate a model](#6-evaluate-a-model)
  - [7. Output files](#7-output-files)
  - [8. Troubleshooting](#8-troubleshooting)
  - [9. Results](#9-results)
---
 
## Datasets
 
All datasets are public and come from earlier work, as described in the paper. Two datasets of GitHub issues from open source projects were used. Both were collected for the issue-classification challenges of the Natural Language-Based Software Engineering (NLBSE) workshop.
 
| Dataset | Classes | Source |
|---|---|---|
| NLBSE '23 (manually annotated subset) | bug, feature, question, documentation | https://doi.org/10.5281/zenodo.7628150 |
| NLBSE '24 | bug, feature, question | https://ieeexplore.ieee.org/document/10189143 |
 
The Laya section below also uses **NLBSE '22** (classes: bug, enhancement, question) as a fine-tuning source. NLBSE '22 calls the feature class `enhancement`, so pass the label names that match the file you are using (see `--labels` below).
 
---
 
## Laya: training and evaluation
 
Laya (`convaiinnovations/laya`) is the model fine-tuned here to classify issue reports. This section explains how to fine-tune it and evaluate it, either as released ("vanilla") or after fine-tuning.
 
Scripts used in this section (in the same folder as this README):
 
| File | Purpose |
|---|---|
| `train.py` | Fine-tunes Laya, or continues from an existing checkpoint |
| `eval.py` | Evaluates vanilla or fine-tuned Laya and records timing |
| `requirements.txt` | Python dependencies |
 
### 1. Environment setup
 
Use a dedicated virtual environment. Laya's dependencies conflict with those of the SetFit training environment, so do not install both into the same one.
 
```bash
python -m venv laya-venv
source laya-venv/bin/activate        # Windows: laya-venv\Scripts\activate
pip install -r requirements.txt
```
 
A GPU is strongly recommended for training.
 
### 2. Dataset format
 
Both scripts read CSV files. By default they expect these columns:
 
| Column | Required | Description |
|---|---|---|
| `title` | yes | Issue title |
| `body` | yes | Issue description |
| `label` | yes | Ground-truth class (e.g. `bug`) |
| `id` | no | Issue identifier. If missing, a row index is generated. |
 
If your file uses other column names, map them with `--title-col`, `--body-col`, `--label-col` and `--id-col`. For example, a file with columns `issue_title`, `issue_body` and `issue_label`:
 
```bash
python train.py ... --title-col issue_title --body-col issue_body --label-col issue_label
```
 
The values passed to `--labels` must match the values in the label column exactly. Class names differ between datasets:
 
| Dataset | `--labels` |
|---|---|
| NLBSE '22 | `bug enhancement question` |
| NLBSE '23 | `bug feature question documentation` |
| NLBSE '24 | `bug feature question` |
 
### 3. Check your data first (smoke test)
 
Before a long run, add `--smoke`. It checks the dataset schema on up to 20 examples and exits **without training**.
 
```bash
python train.py \
  --train "path/to/train22.csv" \
  --test  "path/to/test22.csv" \
  --labels bug enhancement question \
  --smoke \
  --out runs/smoke
```
 
If this fails with a `KeyError` or a label error, fix the column names or labels before continuing (see [Troubleshooting](#8-troubleshooting)).
 
### 4. Fine-tune Laya
 
Example: fine-tune the original Laya model on NLBSE '22.
 
```bash
python train.py \
  --model-id "convaiinnovations/laya" \
  --train "path/to/train22.csv" \
  --test  "path/to/test22.csv" \
  --labels bug enhancement question \
  --epochs 4 \
  --seeds 1 \
  --micro-batch 8 \
  --grad-accum 4 \
  --save-every-epoch \
  --keep-training-state \
  --skip-eval \
  --out runs/laya_ft22
```
 
Replace the paths with your own files. `--skip-eval` turns off the automatic evaluation after training, so evaluate separately with [step 6](#6-evaluate-a-model).
 
#### Training parameters
 
| Argument | Default | Description |
|---|---|---|
| `--model-id` | `convaiinnovations/laya` | Base model, or path to a local checkpoint |
| `--train` | none | Path to the training CSV |
| `--test` | none | Path to the test CSV |
| `--labels` | depends on dataset | Class names, space-separated |
| `--out` | none | Output directory |
| `--epochs` | 4 | Number of training epochs |
| `--seeds` | 1 | Number of random seeds to run |
| `--micro-batch` | 8 | Examples per forward pass |
| `--grad-accum` | 4 | Gradient accumulation steps (effective batch = micro-batch × grad-accum = 32 by default) |
| `--lr-encoder` | 2.5e-5 | Learning rate of the encoder |
| `--lr-head` | 1e-4 | Learning rate of the classification head |
| `--group-size` | 4 | Group size used by the RLCD loss |
| `--sigma-start` | 0.4 | Initial sigma |
| `--sigma-end` | 0.1 | Final sigma |
| `--max-len` | 1024 | Maximum input length in tokens |
| `--head-max-len` | 256 | Maximum length used by the classification head |
| `--max-tokens-per-batch` | 4096 | Token budget per batch |
| `--calib-frac` | 0.1 | Fraction of training data held out for calibration (at most 400 examples) |
 
If you run out of GPU memory, lower `--micro-batch` and raise `--grad-accum` so the effective batch size stays the same (for example `--micro-batch 4 --grad-accum 8`).
 
#### Additional options
 
| Argument | Description |
|---|---|
| `--save-every-epoch` | Saves a resumable training state after every epoch. A model checkpoint is exported after every epoch regardless of this flag. |
| `--keep-training-state` | Keeps the training state after training finishes |
| `--skip-eval` | Skips the automatic evaluation after training |
| `--eval-every-epoch` | Evaluates each exported checkpoint after training. Do not combine with `--skip-eval`. |
| `--smoke` | Validates the dataset schema on up to 20 examples, without training |
| `--eval-limit N` | Evaluates only N examples, for quick diagnostic runs |
| `--resume` | Continues an **interrupted** run. Not for moving to a new dataset (see step 5). |
 
### 5. Adapt an existing checkpoint to another dataset
 
To continue from a model you already fine-tuned, pass its checkpoint folder to `--model-id`. Example: start from the NLBSE '22 model and adapt it to NLBSE '23.
 
```bash
python train.py \
  --model-id runs/laya_ft22/model_seed1/checkpoint_epoch_04 \
  --train "path/to/train23.csv" \
  --test  "path/to/test23.csv" \
  --labels bug feature question documentation \
  --epochs 4 \
  --seeds 1 \
  --micro-batch 8 \
  --grad-accum 4 \
  --save-every-epoch \
  --keep-training-state \
  --skip-eval \
  --out runs/laya_ft22_to_23
```
 
This starts a **new** training run from the saved weights, with a fresh optimizer and learning-rate schedule. Do not use `--resume` here; it is only for continuing an interrupted run.
 
### 6. Evaluate a model
 
`eval.py` works independently of training and can evaluate either vanilla Laya or any saved checkpoint.
 
**Vanilla Laya on NLBSE '24:**
 
```bash
python eval.py \
  --test "path/to/test24.csv" \
  --labels bug feature question \
  --model-path "convaiinnovations/laya" \
  --out results/vanilla/24
```
 
**A fine-tuned checkpoint on NLBSE '23:**
 
```bash
python eval.py \
  --test "path/to/test23.csv" \
  --labels bug feature question documentation \
  --model-path runs/laya_ft23/model_seed1/checkpoint_epoch_04 \
  --out results/ft23/23
```
 
| Argument | Description |
|---|---|
| `--test` | Path to the evaluation CSV |
| `--labels` | Class names, space-separated (must match the label column) |
| `--model-path` | `convaiinnovations/laya`, or a local checkpoint folder |
| `--out` | Folder for the results. Use a **different folder for every evaluation** so earlier results are not overwritten. |
 
The column options from [step 2](#2-dataset-format) (`--title-col` etc.) apply here as well.
 
### 7. Output files
 
#### Training output (`--out` of `train.py`)
 
```text
runs/laya_ft23/
├── model_seed1/
│   ├── checkpoint_epoch_01/
│   ├── checkpoint_epoch_02/
│   ├── checkpoint_epoch_03/
│   ├── checkpoint_epoch_04/          <- final model after 4 epochs
│   │   ├── model.safetensors
│   │   ├── rl_agent_config.json
│   │   ├── encoder/
│   │   ├── tokenizer/
│   │   └── epoch_info.json
│   └── training_state.pt             <- only with --keep-training-state
└── run_info.json
```
 
| File or folder | Description |
|---|---|
| `checkpoint_epoch_XX/` | Model exported after epoch XX. You can evaluate any of them without retraining. |
| `model.safetensors` | Fine-tuned weights |
| `rl_agent_config.json` | Model configuration and calibration parameters |
| `encoder/` | Encoder configuration |
| `tokenizer/` | Tokenizer |
| `epoch_info.json` | Loss and duration for that epoch |
| `training_state.pt` | Resumable training state |
| `run_info.json` | Training configuration and package versions (when available) |
 
 
#### Evaluation output (`--out` of `evaluate_laya_router_timed.py`)
 
```text
results/ft23/23/
├── predictions_zeroshot.csv
├── metrics_zeroshot.json
└── classification_report_zeroshot.json
```
 
| File | Description |
|---|---|
| `predictions_zeroshot.csv` | Ground-truth label, predicted label and confidence for each issue |
| `metrics_zeroshot.json` | Overall classification, calibration and timing metrics |
| `classification_report_zeroshot.json` | Per-class precision, recall, F1 and support |
 
 
### 8. Troubleshooting
 
| Problem | Likely cause and fix |
|---|---|
| `KeyError: 'label'` (or `'title'`, `'body'`) | Your CSV uses different column names. Pass `--label-col`, `--title-col`, `--body-col`. Run `--smoke` to confirm. |
| Label not found / `KeyError: 'LABEL_3'` | `--labels` does not match the file, or the number of labels differs from the model's classes. Use the correct list from [step 2](#2-dataset-format). |
| Out of GPU memory | Lower `--micro-batch`, raise `--grad-accum` to keep the effective batch size. |
| Previous results overwritten | Use a new `--out` folder for each run or evaluation. |
| Dependency conflicts | Install into a dedicated environment ([step 1](#1-environment-setup)), separate from SetFit. |
| Windows: `OSError 1455` (paging file too small) | Increase the Windows page file, or run on Linux. |
 

### 9. Results
The experimental results for the NLBSE’23 and NLBSE’24 benchmarks are provided in 'LayaTrain' directory. They include comparisons between Vanilla Laya, fine-tuned Laya configurations, and encoder-based classifiers. The evaluation focuses on classification performance, the impact of transfer learning, and computational efficiency in terms of training and inference time.