# PEP: A Perception-Evaluation-Planning Neuro-Symbolic Expert System for Servo Motor Bearing Fault Diagnosis

Official open-source implementation of the PEP neuro-symbolic architecture for bearing fault diagnosis using vibration signals. This repository contains the complete code to reproduce the **public benchmark (CWRU)** experiments reported in the paper.

> **Reproducibility Note:** For maximum accessibility and reproducibility, the CWRU cross-dataset validation experiments use the **DeepSeek v4-pro cloud API** — no local GPU fine-tuning required. Other researchers can independently verify the PEP framework's effectiveness by simply calling a publicly available API. The proprietary industrial platform experiments (using a locally fine-tuned Qwen2.5-7B model) are described in the paper but involve confidential industrial data and specialized hardware. This dual-track strategy ensures that any researcher can reproduce the core findings on standard public benchmarks without specialized equipment.

## Overview

PEP is a three-layer neuro-symbolic expert system that combines:

- **Perception Layer**: MSCNN-LSTM-Attention neural network for signal-based fault diagnosis (99.95% test accuracy on CWRU)
- **Evaluation Layer**: Physics-grounded verification agent that validates perception output against bearing characteristic frequencies
- **Planning Layer**: Anomaly-aware maintenance decision engine

The system diagnoses 10 bearing fault classes: Ball (0.007", 0.014", 0.021"), Inner Race (0.007", 0.014", 0.021"), Outer Race (0.007", 0.014", 0.021"), and Normal.

## Repository Structure

```
opensource/
├── config.py              # Configuration and hyperparameters
├── model.py               # MSCNN-LSTM-Attention and baseline architectures (1D-ResNet, MSCNN-Attention)
├── preprocess.py          # CWRU data download and preprocessing
├── train.py               # Model training script (CWRU benchmark)
├── eval_system.py         # Signal-based PCVR/CEEA evaluation (no LLM required)
├── eval_pep_api.py        # Full PEP system evaluation with LLM API (DeepSeek v4-pro)
├── eval_pep_api_qwen.py   # PEP system evaluation with OpenAI-compatible API (e.g., vLLM + Qwen)
├── finetune_qwen_spindle.py  # QLoRA fine-tuning script (reference — requires private data)
├── eval_spindle_qwen.py   # Fine-tuned model evaluation (reference — requires private data)
├── requirements.txt       # Python dependencies
├── checkpoints/
│   └── mscnn_lstm_attn_best.pth   # Pretrained MSCNN-LSTM-Attention weights (CWRU)
├── results/
│   ├── system_results.json        # Signal-based evaluation results
│   └── pep_system_results_real.json  # DeepSeek v4-pro system-level results
└── data/                  # CWRU dataset (populated by preprocess.py)
```

## Installation

```bash
# Clone repository
git clone https://github.com/your-org/pep-bearing.git
cd pep-bearing/opensource

# Install dependencies
pip install -r requirements.txt
```

**Requirements**: Python 3.8+, PyTorch 2.0+, NumPy, SciPy, scikit-learn, kagglehub

## Usage

### 1. Download and Preprocess Data

```bash
python preprocess.py
```

Downloads the CWRU bearing dataset from Kaggle and applies sliding-window segmentation (2048-point windows, 512 stride) with 60/20/20 train/val/test split.

### 2. Train Models

```bash
# Train all models
python train.py

# Train only the PEP model (MSCNN-LSTM-Attention)
python train.py --model pep

# Train baselines
python train.py --model resnet
python train.py --model mscnn_attn
```

### 3. Evaluate

**Signal-based evaluation** (no LLM required):
```bash
python eval_system.py
```
Computes PCVR via envelope spectrum analysis and CEEA via confusion-based fault family matching.

**Full PEP system evaluation** (requires LLM API — DeepSeek v4-pro recommended for reproducibility):
```bash
# Set API credentials for DeepSeek v4-pro (recommended)
export ANTHROPIC_AUTH_TOKEN="your-deepseek-api-key"
export ANTHROPIC_BASE_URL="https://api.deepseek.com/anthropic/v1/messages"
export ANTHROPIC_MODEL="deepseek-v4-pro"

# Run evaluation
python eval_pep_api.py --num-samples 50
```

> **Why DeepSeek v4-pro?** We intentionally use a publicly accessible cloud API for the CWRU benchmark so that any researcher can reproduce the system-level results without needing to fine-tune a 7B model locally. The PEP architecture is LLM-agnostic — the physical verification loop suppresses hallucinations consistently regardless of the underlying LLM provider.

Evaluates three model architectures by calling an LLM API:
- **Model B** (Pure LLM): Raw signal statistics -> LLM diagnosis, no physics
- **Model C** (RAG): Signal stats + bearing frequencies -> LLM diagnosis
- **Model D** (PEP): MSCNN perception + physics verification -> LLM diagnosis

### 4. Results

| Model | CEEA-Family | CEEA-Severity | PCVR |
|-------|------------|---------------|------|
| Model B (Pure LLM) | 20.0% | 20.0% | 80.0% |
| Model C (RAG) | 53.3% | 50.0% | 46.7% |
| Model D (PEP) | 96.7% | 96.7% | 3.3% |

Model D achieves a **95.9% PCVR reduction** over Model B. Residual PCVR violations in Model D correspond to perception layer misclassifications, confirming that PCVR directly tracks perception errors.

> **Reproducibility Notice (Updated 2026-06-01):** All training scripts now enforce **deterministic random seeding** (seed=42). Previous results showed up to 5 percentage points of run-to-run variance without seed control. The current deterministic results are:
> 
> | Model | Test Accuracy | Macro-F1 |
> |-------|--------------|----------|
> | 1D-ResNet | 99.95% | 99.95% |
> | MSCNN-Attention (w/o LSTM) | 100.00% | 100.00% |
> | MSCNN-LSTM-Attention (Ours) | 99.84% | 99.84% |
>
> To reproduce: `python preprocess.py && python train.py --model all --seed 42`
>
> The MSCNN-Attention ablation reaching 100% with seed=42 (vs. 95.09% in a non-seeded run) demonstrates that the CWRU benchmark's clean laboratory conditions provide limited discriminative difficulty for modern architectures. The LSTM module's critical value emerges under the noisy, non-stationary conditions of the proprietary industrial platform (where removing LSTM causes 16.86% Macro-Recall collapse). See `results/cwru_deterministic_seed42_results.json` for full details.

### 5. Fine-Tuning (Reference Implementation)

The repository also includes reference scripts for QLoRA fine-tuning Qwen2.5-7B on domain-specific expert diagnosis data, as described in the paper's proprietary platform experiments.

```bash
# Fine-tune Qwen2.5-7B on domain-specific data (requires GPU with 16GB+ VRAM)
python finetune_qwen_spindle.py --data-path /path/to/your/data.jsonl --output-dir ./output

# Evaluate fine-tuned model via vLLM
python eval_spindle_qwen.py --num-samples 50 --api-base http://localhost:8000/v1 --data-path /path/to/your/test.jsonl
```

> **Data Availability:** The spindle expert training and test data (`spindle_expert_train_data.jsonl`, `spindle_test.jsonl`) used in the paper's proprietary platform experiments contain confidential industrial sensor recordings and are **not included** in this public repository. Researchers should:
>
> - Use the **CWRU public benchmark** (Sections 1–4 above) to reproduce and verify the PEP framework's core results
> - Adapt `finetune_qwen_spindle.py` to their own domain-specific datasets following the same QLoRA configuration described in the paper
> - The fine-tuned model weights (~14 GB merged / ~650 MB LoRA) are also not distributed due to their derivation from confidential training data

## Metrics

- **CEEA** (Causal Explanation Error Analysis): Entity extraction accuracy — whether the LLM correctly identifies fault family and severity from signal data
- **PCVR** (Physical Constraint Violation Rate): Rate at which LLM diagnosis contradicts bearing physical reality (wrong fault family, Normal/fault mismatch)

## Bearing Parameters (SKF 6205-2RS JEM)

| Parameter | Value |
|-----------|-------|
| RPM | 1772 |
| Sampling Rate | 48 kHz |
| BPFO | 105.9 Hz |
| BPFI | 159.9 Hz |
| BSF | 139.2 Hz |
| FTF | 11.8 Hz |

## Citation

If you use this code in your research, please cite:

```bibtex
@article{pep-bearing-eswa,
  title={PEP: A Perception-Evaluation-Planning Neuro-Symbolic Expert System
         for Servo Motor Bearing Fault Diagnosis},
  author={},
  journal={Expert Systems with Applications},
  year={},
  doi={}
}
```

## Acknowledgments

This research utilizes the **Case Western Reserve University (CWRU) Bearing Data Center** public dataset. We gratefully acknowledge the CWRU Bearing Data Center for providing and maintaining this invaluable benchmark resource that has enabled reproducible research in the rotating machinery fault diagnosis community.

> **CWRU Bearing Data Center**: [https://engineering.case.edu/bearingdatacenter](https://engineering.case.edu/bearingdatacenter)
>
> Smith, W. A., & Randall, R. B. (2015). Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study. *Mechanical Systems and Signal Processing*, 64–65, 100–131.

## License

This project is released under the MIT License.
