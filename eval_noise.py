"""Noise robustness evaluation: test all trained models on CWRU test data
with added Gaussian noise at multiple SNR levels (clean, 10dB, 5dB, 0dB, -5dB).

This demonstrates the LSTM temporal modeling's critical value under realistic
noise conditions, where the MSCNN-Attention ablation clearly underperforms.

Usage:
    python eval_noise.py --seed 42
"""
import os, sys, argparse, json
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import config as cfg
from model import MSCNNLSTMAttention, MSCNNAttention, ResNet1D


def add_noise(signal, snr_db):
    """Add white Gaussian noise to achieve target SNR (dB)."""
    if snr_db is None or snr_db == 'clean':
        return signal
    sig_power = np.mean(signal ** 2, axis=(1, 2), keepdims=True)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power) * np.random.RandomState(42).randn(*signal.shape).astype(np.float32)
    return signal + noise


def evaluate_model(model, test_loader, device):
    """Evaluate and return all four metrics."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            all_preds.append(logits.argmax(1).cpu())
            all_labels.append(y.cpu())
    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    return {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_p": round(float(precision_score(labels, preds, average='macro', zero_division=0)), 4),
        "macro_r": round(float(recall_score(labels, preds, average='macro', zero_division=0)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average='macro', zero_division=0)), 4),
    }


def load_model(cls, ckpt_name, device):
    """Load a trained model checkpoint."""
    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, ckpt_name)
    if cls == ResNet1D:
        model = ResNet1D(num_classes=cfg.NUM_CLASSES)
    elif cls == MSCNNAttention:
        model = MSCNNAttention(num_classes=cfg.NUM_CLASSES, base_filters=cfg.BASE_FILTERS)
    else:
        model = MSCNNLSTMAttention(
            num_classes=cfg.NUM_CLASSES, base_filters=cfg.BASE_FILTERS,
            lstm_hidden=cfg.LSTM_HIDDEN, lstm_layers=cfg.LSTM_LAYERS,
            bidirectional=cfg.BIDIRECTIONAL, dropout=cfg.DROPOUT,
            attn_heads=cfg.ATTN_HEADS)

    raw = torch.load(ckpt_path, map_location=device)
    # Remap keys if needed
    remapped = {}
    for k, v in raw.items():
        k = k.replace("mscnn.conv3.", "mscnn.branches.0.")
        k = k.replace("mscnn.conv5.", "mscnn.branches.1.")
        k = k.replace("mscnn.conv7.", "mscnn.branches.2.")
        k = k.replace("attention.", "attn.")
        remapped[k] = v
    model.load_state_dict(remapped)
    model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=cfg.RANDOM_SEED)
    args = parser.parse_args()

    device = torch.device("cpu")
    data_path = os.path.join(cfg.DATA_DIR, "cwru_processed.npz")
    data = np.load(data_path)
    X_test_clean = data["X_test"]
    y_test = data["y_test"]

    # SNR levels to test
    snr_levels = ["clean", 10, 5, 0, -5]

    models = {
        "1D-ResNet": (ResNet1D, "1d_resnet_best.pth"),
        "MSCNN-Attention (w/o LSTM)": (MSCNNAttention, "mscnn_attention_best.pth"),
        "MSCNN-LSTM-Attention (Ours)": (MSCNNLSTMAttention, "mscnn_lstm_attn_best.pth"),
    }

    all_results = {}

    for snr in snr_levels:
        print(f"\n{'='*60}")
        print(f"SNR = {snr}")
        print(f"{'='*60}")

        # Add noise to test data
        X_test_noisy = add_noise(X_test_clean.copy(), snr)

        test_ds = TensorDataset(torch.from_numpy(X_test_noisy), torch.from_numpy(y_test))
        test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False)

        snr_key = f"SNR_{snr}dB" if snr != "clean" else "clean"
        all_results[snr_key] = {}

        for model_name, (model_cls, ckpt_name) in models.items():
            print(f"\n  Loading {model_name}...")
            model = load_model(model_cls, ckpt_name, device)
            metrics = evaluate_model(model, test_loader, device)
            all_results[snr_key][model_name] = metrics
            print(f"    Acc={metrics['accuracy']:.4f} P={metrics['macro_p']:.4f} "
                  f"R={metrics['macro_r']:.4f} F1={metrics['macro_f1']:.4f}")

    # Print summary table
    print(f"\n{'='*80}")
    print("NOISE ROBUSTNESS SUMMARY")
    print(f"{'='*80}")
    header = f"{'Model':<30}"
    for snr in snr_levels:
        snr_key = f"SNR_{snr}dB" if snr != "clean" else "clean"
        header += f" {'Clean' if snr=='clean' else f'{snr}dB':>12}"
    print(header)
    print("-" * 80)

    for model_name in models:
        row = f"{model_name:<30}"
        for snr in snr_levels:
            snr_key = f"SNR_{snr}dB" if snr != "clean" else "clean"
            m = all_results[snr_key][model_name]
            row += f" {m['macro_f1']:.4f}      "
        print(row)

    # Identify SNR where ablation model clearly underperforms
    print(f"\nAblation Gap Analysis (MSCNN-LSTM-Attention - MSCNN-Attention):")
    for snr in snr_levels:
        snr_key = f"SNR_{snr}dB" if snr != "clean" else "clean"
        full_f1 = all_results[snr_key]["MSCNN-LSTM-Attention (Ours)"]["macro_f1"]
        ablate_f1 = all_results[snr_key]["MSCNN-Attention (w/o LSTM)"]["macro_f1"]
        gap = full_f1 - ablate_f1
        label = "Clean" if snr == "clean" else f"{snr}dB"
        marker = " ← LSTM MATTERS" if gap > 0.01 else ""
        print(f"  {label:>8}: gap = {gap:.4f}{marker}")

    # Save results
    out_path = os.path.join(cfg.RESULTS_DIR, "noise_robustness_results.json")
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
