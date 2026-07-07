"""CWRU bearing dataset preprocessing.

Downloads the CWRU dataset from Kaggle, applies sliding-window segmentation,
and saves train/val/test splits as a .npz file.

Usage:
    python preprocess.py
"""

import os
import numpy as np
import scipy.io as sio
from sklearn.model_selection import train_test_split

import config as cfg

# Kaggle CWRU dataset identifier
KAGGLE_DATASET = "brjapon/cwru-bearing-datasets"

# File mapping: filename -> (class_index, class_name)
FILE_MAP = {
    "B007_1_123.mat": (0, "Ball_007"),
    "B014_1_125.mat": (1, "Ball_014"),
    "B021_1_127.mat": (2, "Ball_021"),
    "IR007_1_110.mat": (3, "IR_007"),
    "IR014_1_112.mat": (4, "IR_014"),
    "IR021_1_114.mat": (5, "IR_021"),
    "OR007_6_0_135.mat": (6, "OR_007"),
    "OR014_6_0_200.mat": (7, "OR_014"),
    "OR021_6_0_215.mat": (8, "OR_021"),
    "Time_Normal_1_098.mat": (9, "Normal"),
}


def download_cwru(raw_dir):
    """Download CWRU dataset from Kaggle."""
    import kagglehub
    download_dir = kagglehub.dataset_download(KAGGLE_DATASET)
    os.makedirs(raw_dir, exist_ok=True)

    # Copy .mat files to local raw directory
    for fname in FILE_MAP:
        src = os.path.join(download_dir, fname)
        dst = os.path.join(raw_dir, fname)
        if not os.path.exists(dst) and os.path.exists(src):
            import shutil
            shutil.copy2(src, dst)

    print(f"Downloaded {len(FILE_MAP)} .mat files to {raw_dir}")
    return raw_dir


def segment_signal(signal, window_size, stride):
    """Segment a 1D signal into overlapping windows."""
    n_samples = (len(signal) - window_size) // stride + 1
    segments = np.zeros((n_samples, 1, window_size), dtype=np.float32)
    for i in range(n_samples):
        start = i * stride
        segments[i, 0, :] = signal[start:start + window_size]
    return segments


def main():
    os.makedirs(cfg.DATA_DIR, exist_ok=True)
    raw_dir = os.path.join(cfg.DATA_DIR, "raw")

    # Download
    if not os.path.exists(raw_dir) or len(os.listdir(raw_dir)) < len(FILE_MAP):
        download_cwru(raw_dir)

    # Segment all files
    all_segments, all_labels = [], []
    for fname, (label_idx, _) in FILE_MAP.items():
        path = os.path.join(raw_dir, fname)
        mat = sio.loadmat(path)
        de_key = [k for k in mat.keys() if k.endswith("_DE_time")][0]
        sig = mat[de_key].flatten()
        segs = segment_signal(sig, cfg.WINDOW_SIZE, cfg.STRIDE)
        all_segments.append(segs)
        all_labels.append(np.full(len(segs), label_idx))
        print(f"  {fname}: {len(segs)} segments")

    X = np.concatenate(all_segments).astype(np.float32)
    y = np.concatenate(all_labels).astype(np.int64)
    print(f"\nTotal: {len(X)} segments, shape {X.shape}")

    # Train/val/test split (60/20/20, stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=cfg.RANDOM_SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp,
        random_state=cfg.RANDOM_SEED)

    # Per-segment z-score normalization (fit on train)
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Save
    out_path = os.path.join(cfg.DATA_DIR, "cwru_processed.npz")
    np.savez(out_path,
             X_train=X_train, y_train=y_train,
             X_val=X_val, y_val=y_val,
             X_test=X_test, y_test=y_test,
             class_names=np.array(cfg.CLASS_NAMES))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
