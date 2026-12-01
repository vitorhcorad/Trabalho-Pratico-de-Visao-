"""
CNN configurável para os experimentos arquiteturais.

A config padrão (CNNConfig()) reproduz exatamente o BaselineCNN.
Cada experimento é o baseline com UMA única alteração (dataclasses.replace).
"""
from dataclasses import dataclass, replace

import torch.nn as nn

from src.utils import count_parameters


@dataclass(frozen=True)
class CNNConfig:
    channels: tuple = (32, 64, 128)  # um bloco por entrada (define profundidade e largura)
    convs_per_block: int = 2
    kernel_size: int = 3
    use_bn: bool = True
    dropout: float = 0.5  # 0.0 remove a camada de Dropout
    fc_hidden: int = 256
    residual: bool = False
    num_classes: int = 10


def _conv_bn_relu(in_ch, out_ch, k, use_bn, relu=True):
    layers = [nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=not use_bn)]
    if use_bn:
        layers.append(nn.BatchNorm2d(out_ch))
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return layers


class PlainBlock(nn.Module):
    """[Conv -> (BN) -> ReLU] x n -> MaxPool2x2"""

    def __init__(self, in_ch, out_ch, k, n_convs, use_bn):
        super().__init__()
        layers = []
        for i in range(n_convs):
            layers += _conv_bn_relu(in_ch if i == 0 else out_ch, out_ch, k, use_bn)
        layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    """
    Corpo: [Conv -> BN -> ReLU] x (n-1) -> Conv -> BN
    Saída: MaxPool(ReLU(corpo(x) + atalho(x))), com atalho = Conv1x1 -> BN
    (o atalho é sempre uma projeção 1x1, pois o número de canais muda a cada bloco).
    """

    def __init__(self, in_ch, out_ch, k, n_convs, use_bn):
        super().__init__()
        layers = []
        for i in range(n_convs):
            last = i == n_convs - 1
            layers += _conv_bn_relu(in_ch if i == 0 else out_ch, out_ch, k, use_bn, relu=not last)
        self.body = nn.Sequential(*layers)
        self.shortcut = nn.Sequential(*_conv_bn_relu(in_ch, out_ch, 1, use_bn, relu=False))
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(self.act(self.body(x) + self.shortcut(x)))


class CustomCNN(nn.Module):
    def __init__(self, cfg: CNNConfig):
        super().__init__()
        block_cls = ResidualBlock if cfg.residual else PlainBlock
        blocks, in_ch = [], 3
        for out_ch in cfg.channels:
            blocks.append(block_cls(in_ch, out_ch, cfg.kernel_size, cfg.convs_per_block, cfg.use_bn))
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)

        head = [
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, cfg.fc_hidden),
            nn.ReLU(inplace=True),
        ]
        if cfg.dropout > 0:
            head.append(nn.Dropout(cfg.dropout))
        head.append(nn.Linear(cfg.fc_hidden, cfg.num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(cfg: CNNConfig) -> CustomCNN:
    return CustomCNN(cfg)


BASELINE = CNNConfig()

# Cada entrada altera UMA característica em relação ao baseline.
EXPERIMENTS = {
    "baseline": BASELINE,
    # Profundidade
    "depth_shallow": replace(BASELINE, channels=(32, 64)),
    "depth_deep": replace(BASELINE, channels=(32, 64, 128, 256)),
    # Largura (número de filtros)
    "width_narrow": replace(BASELINE, channels=(16, 32, 64)),
    "width_wide": replace(BASELINE, channels=(64, 128, 256)),
    # Tamanho do kernel
    "kernel_5x5": replace(BASELINE, kernel_size=5),
    # Regularização / normalização
    "no_bn": replace(BASELINE, use_bn=False),
    "no_dropout": replace(BASELINE, dropout=0.0),
    # Conexões residuais
    "residual": replace(BASELINE, residual=True),
}


if __name__ == "__main__":
    import torch
    from src.baseline_model import BaselineCNN

    ref = count_parameters(BaselineCNN())
    mine = count_parameters(build_model(BASELINE))
    print(f"BaselineCNN original: {ref:,} | CustomCNN(baseline): {mine:,} | iguais: {ref == mine}")

    x = torch.randn(2, 3, 32, 32)
    for name, cfg in EXPERIMENTS.items():
        m = build_model(cfg)
        print(f"{name:15s} params={count_parameters(m):>10,}  saída={tuple(m(x).shape)}")
