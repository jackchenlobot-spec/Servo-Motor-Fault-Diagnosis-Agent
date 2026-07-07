"""Signal-based PCVR and CEEA evaluation (no LLM API required).

Computes:
  - PCVR: Physical Constraint Violation Rate via envelope spectrum analysis
  - CEEA: Causal Explanation Error Analysis via confusion-based family matching

Usage:
    python eval_system.py
"""

import os, json
import numpy as np
import scipy.signal as signal
import torch
from sklearn.metrics import accuracy_score, f1_score

import config as cfg
from model import MSCNNLSTMAttention
from preprocess import segment_signal, FILE_MAP


def bearing_freqs(rpm):
    """Compute bearing characteristic frequencies."""
    fr = rpm / 60.0
    bpfo = (cfg.n / 2) * fr * (1 - (cfg.d / cfg.D) * np.cos(np.deg2rad(cfg.phi)))
    bpfi = (cfg.n / 2) * fr * (1 + (cfg.d / cfg.D) * np.cos(np.deg2rad(cfg.phi)))
    bsf = (cfg.D / cfg.d) * fr * (1 - ((cfg.d / cfg.D) ** 2))
    ftf = 0.5 * fr * (1 - (cfg.d / cfg.D) * np.cos(np.deg2rad(cfg.phi)))
    return {"BPFO": bpfo, "BPFI": bpfi, "BSF": bsf, "FTF": ftf, "fr": fr}


def envelope_spectrum(sig, fs=cfg.FS):
    """Hilbert envelope spectrum."""
    analytic = signal.hilbert(sig)
    env = np.abs(analytic)
    env -= env.mean()
    mag = np.abs(np.fft.rfft(env))
    freqs = np.fft.rfftfreq(len(env), 1 / fs)
    return freqs, mag


def compute_pcvr(segments, y_pred):
    """Compute PCVR by checking if predicted fault frequency has envelope peak."""
    freqs_info = bearing_freqs(cfg.RPM)
    fault_to_expected = {
        "Inner": freqs_info["BPFI"],
        "Outer": freqs_info["BPFO"],
        "Ball": freqs_info["BSF"],
    }
    class_to_fault = {
        0: "Ball", 1: "Ball", 2: "Ball",
        3: "Inner", 4: "Inner", 5: "Inner",
        6: "Outer", 7: "Outer", 8: "Outer",
        9: None,
    }

    violations = []
    evaluated = 0

    for i, pred in enumerate(y_pred):
        fault_type = class_to_fault.get(int(pred))
        if fault_type is None:
            continue
        evaluated += 1

        raw_sig = segments[i].flatten()
        f, mag = envelope_spectrum(raw_sig)
        expected_f = fault_to_expected[fault_type]

        mask = (f >= 10) & (f <= 500)
        max_mag = mag[mask].max() if mask.any() else 1.0
        near_expected = (f >= expected_f * 0.90) & (f <= expected_f * 1.10)
        local_max = mag[near_expected].max() if near_expected.any() else 0.0

        if local_max < 0.30 * max_mag:
            peak_idx = mag[mask].argmax()
            dominant_f = f[mask][peak_idx]
            violations.append({
                "sample": i, "pred": int(pred), "pred_fault": fault_type,
                "expected_freq": round(float(expected_f), 1),
                "dominant_freq": round(float(dominant_f), 1),
            })

    pcvr = len(violations) / evaluated if evaluated > 0 else 0.0
    return pcvr, violations


def compute_ceea(y_pred, y_true):
    """CEEA: causal error analysis via confusion-based fault family matching."""
    correct = (y_pred == y_true)
    accuracy = correct.mean()

    family = {
        0: "Ball", 1: "Ball", 2: "Ball",
        3: "Inner", 4: "Inner", 5: "Inner",
        6: "Outer", 7: "Outer", 8: "Outer",
        9: "Normal",
    }

    causal_errors = 0
    plausible_errors = 0

    for i in np.where(~correct)[0]:
        tf = family.get(int(y_true[i]), "?")
        pf = family.get(int(y_pred[i]), "?")
        if "Normal" in (tf, pf):
            causal_errors += 1
        elif tf != pf:
            causal_errors += 1
        else:
            plausible_errors += 1

    return {
        "ceea": causal_errors / len(y_pred),
        "accuracy": float(accuracy),
        "total_errors": int((~correct).sum()),
        "causal_errors": int(causal_errors),
        "plausible_errors": int(plausible_errors),
    }


def main():
    # Load data
    data = np.load(os.path.join(cfg.DATA_DIR, "cwru_processed.npz"))
    X_test = data["X_test"]
    y_test = data["y_test"]

    # Load trained model
    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, "mscnn_lstm_attn_best.pth")
    model = MSCNNLSTMAttention(
        num_classes=cfg.NUM_CLASSES, base_filters=cfg.BASE_FILTERS,
        lstm_hidden=cfg.LSTM_HIDDEN, lstm_layers=cfg.LSTM_LAYERS,
        bidirectional=cfg.BIDIRECTIONAL)
    raw_state = torch.load(ckpt_path, map_location="cpu")
    remapped = {}
    for k, v in raw_state.items():
        k = k.replace("mscnn.conv3.", "mscnn.branches.0.")
        k = k.replace("mscnn.conv5.", "mscnn.branches.1.")
        k = k.replace("mscnn.conv7.", "mscnn.branches.2.")
        k = k.replace("attention.", "attn.")
        remapped[k] = v
    model.load_state_dict(remapped)
    model.eval()

    with torch.no_grad():
        logits = model(torch.from_numpy(X_test))
        y_pred = logits.argmax(1).numpy()

    # Perception metrics
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Perception Layer: Acc={acc:.4f}, Macro-F1={f1:.4f}")

    # Load raw segments for envelope analysis
    raw_dir = os.path.join(cfg.DATA_DIR, "raw")
    import scipy.io as sio
    all_raw, all_labels_raw = [], []
    for fname, (label_idx, _) in FILE_MAP.items():
        mat = sio.loadmat(os.path.join(raw_dir, fname))
        de_key = [k for k in mat.keys() if k.endswith("_DE_time")][0]
        sig = mat[de_key].flatten()
        segs = segment_signal(sig, cfg.WINDOW_SIZE, cfg.STRIDE)
        all_raw.append(segs)
        all_labels_raw.append(np.full(len(segs), label_idx))

    X_raw_all = np.concatenate(all_raw)
    y_raw_all = np.concatenate(all_labels_raw)
    from sklearn.model_selection import train_test_split
    _, X_raw_temp, _, y_raw_temp = train_test_split(
        X_raw_all, y_raw_all, test_size=0.4, stratify=y_raw_all,
        random_state=cfg.RANDOM_SEED)
    _, X_raw_test, _, _ = train_test_split(
        X_raw_temp, y_raw_temp, test_size=0.5, stratify=y_raw_temp,
        random_state=cfg.RANDOM_SEED)

    # PCVR (signal-based)
    pcvr, violations = compute_pcvr(X_raw_test, y_pred)
    print(f"PCVR (signal-based): {pcvr:.4f} ({pcvr*100:.1f}%) -- {len(violations)} violations")

    # CEEA (confusion-based)
    ceea_info = compute_ceea(y_pred, y_test)
    print(f"CEEA (confusion-based): {ceea_info['ceea']:.4f}")
    print(f"  Accuracy: {ceea_info['accuracy']:.4f}")
    print(f"  Causal errors: {ceea_info['causal_errors']}")
    print(f"  Plausible errors: {ceea_info['plausible_errors']}")

    # Save
    results = {
        "perception": {"accuracy": round(float(acc), 4), "macro_f1": round(float(f1), 4)},
        "pcvr_signal_based": round(float(pcvr), 4),
        "ceea": ceea_info,
    }
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(cfg.RESULTS_DIR, "system_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
