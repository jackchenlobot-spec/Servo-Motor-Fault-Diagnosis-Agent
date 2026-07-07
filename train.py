"""Train MSCNN-LSTM-Attention and baseline models on CWRU dataset.

Usage:
    python train.py                  # train all 3 models
    python train.py --model pep      # train only PEP model
    python train.py --help
"""

import os, sys, argparse, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config as cfg
from model import MSCNNLSTMAttention, MSCNNAttention, ResNet1D


def set_seed(seed):
    """Fix all random seeds for full reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_dataloaders(data_path):
    """Load preprocessed data and create DataLoaders."""
    data = np.load(data_path)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

    g = torch.Generator()
    g.manual_seed(cfg.RANDOM_SEED)
    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
        all_preds.append(logits.argmax(1).cpu())
        all_labels.append(y.cpu())
    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    # Compute all four macro-average metrics independently
    from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
    acc = accuracy_score(labels, preds)
    p = precision_score(labels, preds, average="macro", zero_division=0)
    r = recall_score(labels, preds, average="macro", zero_division=0)
    f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return total_loss / total, acc, p, r, f1


def train_model(model, train_loader, val_loader, test_loader,
                model_name, device):
    """Train one model, return best test metrics."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE,
                                  weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_test_metrics = None
    best_state = None

    print(f"\n{'='*50}")
    print(f"Training: {model_name}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*50}")

    for epoch in range(cfg.EPOCHS):
        t0 = time.time()
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_p, val_r, val_f1 = evaluate(
            model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            test_loss, test_acc, test_p, test_r, test_f1 = evaluate(
                model, test_loader, criterion, device)
            best_test_metrics = (test_acc, test_p, test_r, test_f1)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch+1:2d}/{cfg.EPOCHS} | "
              f"Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
              f"Val Loss={val_loss:.4f} Acc={val_acc:.4f} F1={val_f1:.4f} | "
              f"Time={elapsed:.1f}s")

    test_acc, test_p, test_r, test_f1 = best_test_metrics
    print(f"Best: Test Acc={test_acc:.4f} P={test_p:.4f} R={test_r:.4f} F1={test_f1:.4f}")

    # Save checkpoint
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR,
                             f"{model_name.lower().replace(' ', '_')}_best.pth")
    torch.save(best_state, ckpt_path)
    print(f"Checkpoint saved to {ckpt_path}")

    return test_acc, test_p, test_r, test_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all",
                        choices=["all", "pep", "resnet", "mscnn_attn"])
    parser.add_argument("--seed", default=cfg.RANDOM_SEED, type=int,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    # ── Fix all random seeds for deterministic reproducibility ──
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Random seed: {args.seed}  (deterministic mode ON)")

    data_path = os.path.join(cfg.DATA_DIR, "cwru_processed.npz")
    if not os.path.exists(data_path):
        print("Preprocessed data not found. Run preprocess.py first.")
        sys.exit(1)

    train_loader, val_loader, test_loader = create_dataloaders(data_path)

    results = {}

    if args.model in ("all", "resnet"):
        m = ResNet1D(num_classes=cfg.NUM_CLASSES)
        acc, p, r, f1 = train_model(m, train_loader, val_loader, test_loader,
                                     "1d_resnet", device)
        results["1D-ResNet"] = {"acc": round(acc, 4), "macro_p": round(p, 4),
                                "macro_r": round(r, 4), "macro_f1": round(f1, 4)}

    if args.model in ("all", "mscnn_attn"):
        m = MSCNNAttention(num_classes=cfg.NUM_CLASSES,
                           base_filters=cfg.BASE_FILTERS)
        acc, p, r, f1 = train_model(m, train_loader, val_loader, test_loader,
                                     "mscnn_attention", device)
        results["MSCNN-Attention"] = {"acc": round(acc, 4), "macro_p": round(p, 4),
                                      "macro_r": round(r, 4), "macro_f1": round(f1, 4)}

    if args.model in ("all", "pep"):
        m = MSCNNLSTMAttention(
            num_classes=cfg.NUM_CLASSES, base_filters=cfg.BASE_FILTERS,
            lstm_hidden=cfg.LSTM_HIDDEN, lstm_layers=cfg.LSTM_LAYERS,
            bidirectional=cfg.BIDIRECTIONAL, dropout=cfg.DROPOUT,
            attn_heads=cfg.ATTN_HEADS)
        acc, p, r, f1 = train_model(m, train_loader, val_loader, test_loader,
                                     "mscnn_lstm_attn", device)
        results["MSCNN-LSTM-Attention"] = {"acc": round(acc, 4), "macro_p": round(p, 4),
                                           "macro_r": round(r, 4), "macro_f1": round(f1, 4)}

    print(f"\n{'='*50}")
    print("Final Results:")
    for name, m in results.items():
        print(f"  {name}: Acc={m['acc']:.4f} P={m['macro_p']:.4f} R={m['macro_r']:.4f} F1={m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
