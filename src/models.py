"""
PyTorch Neural Network Architectures for CESNET-TLS22 project.
Defines MLP (ANN-1) for flow statistics and 1D-CNN (ANN-2) for packet sequences (PPI).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowMLP(nn.Module):
    """
    ANN-1: Multi-Layer Perceptron on continuous and binary flow statistics.
    Architecture: Input -> [256 -> 128 -> 64] -> Output(K)
    """

    def __init__(self, in_features: int, num_classes: int, dropout_rate: float = 0.3):
        super(FlowMLP, self).__init__()
        self.block1 = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        self.block2 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        self.block3 = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)


class PacketCNN1D(nn.Module):
    """
    ANN-2: 1D Convolutional Neural Network on packet metadata sequence (PPI).
    Architecture: Input(3, L) -> Conv1(64) -> Conv2(128)+Pool -> Conv3(128) -> GlobalAvgPool -> Dense(128) -> Output(K)
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 183, dropout_rate: float = 0.3):
        super(PacketCNN1D, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (N, 3, L)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        # Global Average Pooling over temporal/sequence dimension
        x = torch.mean(x, dim=2)
        x = self.fc(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Returns the total number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)