"""MSCNN-LSTM-Attention: Multi-Scale CNN with LSTM and Multi-Head Attention.

Proposed architecture for bearing fault diagnosis in the PEP neuro-symbolic
expert system. Also includes baseline models: 1D-ResNet and MSCNN-Attention.

Reference:
  PEP: A Perception-Evaluation-Planning Neuro-Symbolic Expert System
  for Servo Motor Bearing Fault Diagnosis. Submitted to ESWA.
"""

import torch
import torch.nn as nn


class MSCNNBlock(nn.Module):
    """Multi-scale CNN: parallel Conv1d branches with kernel sizes 3,5,7."""

    def __init__(self, in_channels, out_channels, kernels=None):
        super().__init__()
        if kernels is None:
            kernels = [3, 5, 7]
        self.branches = nn.ModuleList()
        for k in kernels:
            self.branches.append(nn.Sequential(
                nn.Conv1d(in_channels, out_channels, k, padding=k // 2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
            ))

    def forward(self, x):
        return torch.cat([branch(x) for branch in self.branches], dim=1)


class MSCNNLSTMAttention(nn.Module):
    """MSCNN-LSTM-Attention for 1D vibration signal classification.

    Architecture:
      MSCNN(k=3,5,7) -> Conv reduce -> AdaptiveAvgPool1d(64) ->
      LSTM -> MultiheadAttention -> FC -> output

    The AdaptiveAvgPool1d reduces LSTM timesteps for efficient training.
    """

    def __init__(self, num_classes=10, base_filters=32, lstm_hidden=48,
                 lstm_layers=1, bidirectional=False, dropout=0.3, attn_heads=4):
        super().__init__()
        self.mscnn = MSCNNBlock(1, base_filters, kernels=[3, 5, 7])
        in_after_mscnn = base_filters * 3  # 3 branches concatenated

        self.conv_reduce = nn.Sequential(
            nn.Conv1d(in_after_mscnn, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )

        self.seq_pool = nn.AdaptiveAvgPool1d(64)
        lstn_out = lstm_hidden * 2 if bidirectional else lstm_hidden
        self.lstm = nn.LSTM(128, lstm_hidden, num_layers=lstm_layers,
                            batch_first=True, bidirectional=bidirectional,
                            dropout=dropout if lstm_layers > 1 else 0)
        self.attn = nn.MultiheadAttention(lstn_out, attn_heads,
                                          batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(lstn_out, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.mscnn(x)           # (B, 3*base_filters, L/2)
        x = self.conv_reduce(x)     # (B, 128, L/8)
        x = self.seq_pool(x)        # (B, 128, 64)
        x = x.transpose(1, 2)       # (B, 64, 128)
        x, _ = self.lstm(x)         # (B, 64, H)
        x, _ = self.attn(x, x, x)   # (B, 64, H)
        x = x.mean(dim=1)           # (B, H)
        return self.fc(x)


class MSCNNAttention(nn.Module):
    """Ablation: MSCNN + Attention, without LSTM."""

    def __init__(self, num_classes=10, base_filters=32):
        super().__init__()
        self.mscnn = MSCNNBlock(1, base_filters, kernels=[3, 5, 7])
        in_after = base_filters * 3
        self.conv_reduce = nn.Sequential(
            nn.Conv1d(in_after, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )
        self.attn = nn.MultiheadAttention(128, 4, batch_first=True)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.mscnn(x)
        x = self.conv_reduce(x)
        x = x.transpose(1, 2)
        x, _ = self.attn(x, x, x)
        return self.fc(x.transpose(1, 2))


class ResNet1DBlock(nn.Module):
    """1D residual block with skip connection."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride, 1)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, 1, 1)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return torch.relu(out)


class ResNet1D(nn.Module):
    """Baseline: 1D ResNet for vibration signal classification."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 64, 7, 2, 3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3, 2, 1),
        )
        self.layer1 = self._make_layer(64, 64, 2, 1)
        self.layer2 = self._make_layer(64, 128, 2, 2)
        self.layer3 = self._make_layer(128, 256, 2, 2)
        self.layer4 = self._make_layer(256, 512, 2, 2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, in_ch, out_ch, blocks, stride):
        layers = [ResNet1DBlock(in_ch, out_ch, stride)]
        for _ in range(1, blocks):
            layers.append(ResNet1DBlock(out_ch, out_ch, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        return self.fc(x.flatten(1))
