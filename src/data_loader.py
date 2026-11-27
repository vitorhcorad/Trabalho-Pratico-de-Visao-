import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

TRAIN_IDX_PATH = "results/train_idx.npy"
VAL_IDX_PATH = "results/val_idx.npy"


def get_transforms(augment: bool = False):
    """Retorna (transform_treino, transform_avaliacao)."""
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    if augment:
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    else:
        train_tf = eval_tf

    return train_tf, eval_tf


def _get_or_create_split(targets: np.ndarray, seed: int = 42):
    """
    Carrega os índices de treino/validação salvos em disco.
    Se não existirem, cria o split estratificado 45k/5k e salva.
    """
    if os.path.exists(TRAIN_IDX_PATH) and os.path.exists(VAL_IDX_PATH):
        train_idx = np.load(TRAIN_IDX_PATH)
        val_idx = np.load(VAL_IDX_PATH)
        return train_idx, val_idx

    idx = np.arange(len(targets))
    train_idx, val_idx = train_test_split(
        idx,
        test_size=5000,
        stratify=targets,
        random_state=seed,
        shuffle=True,
    )

    os.makedirs("results", exist_ok=True)
    np.save(TRAIN_IDX_PATH, train_idx)
    np.save(VAL_IDX_PATH, val_idx)
    print(f"[data_loader] Split criado e salvo em {TRAIN_IDX_PATH} e {VAL_IDX_PATH}")
    return train_idx, val_idx


def get_loaders(
    data_root: str = "./data",
    batch_size: int = 128,
    num_workers: int = 2,
    augment: bool = True,
    seed: int = 42,
):
    """
    Retorna (train_loader, val_loader, test_loader).
    - Split fixo 45k/5k estratificado (salvo em results/).
    - Augmentation apenas no treino.
    - Teste (10k) separado e sem augmentation.
    """
    train_tf, eval_tf = get_transforms(augment=augment)

    # Dataset de treino "cheio" com augmentation (para o subset de treino)
    train_full_aug = datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=train_tf
    )

    # Dataset de treino "cheio" sem augmentation (para o subset de validação)
    train_full_eval = datasets.CIFAR10(
        root=data_root, train=True, download=False, transform=eval_tf
    )

    # Dataset de teste (nunca tocar até o final)
    test_set = datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=eval_tf
    )

    targets = np.array(train_full_aug.targets)
    train_idx, val_idx = _get_or_create_split(targets, seed=seed)

    train_subset = Subset(train_full_aug, train_idx)
    val_subset = Subset(train_full_eval, val_idx)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_subset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Teste rápido: gera o split e imprime tamanhos
    train_loader, val_loader, test_loader = get_loaders(num_workers=0)
    print(f"Treino:    {len(train_loader.dataset)} amostras")
    print(f"Validação: {len(val_loader.dataset)} amostras")
    print(f"Teste:     {len(test_loader.dataset)} amostras")
