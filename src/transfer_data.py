from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_IDX_PATH = PROJECT_ROOT / "results" / "train_idx.npy"
VAL_IDX_PATH = PROJECT_ROOT / "results" / "val_idx.npy"

# os pesos foram aprendidos no ImageNet e esperam imagens normalizadas assim
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _get_or_create_split(targets, seed=42):
    # usa os índices já salvos - só cria o split se eles não existirem
    if TRAIN_IDX_PATH.exists() and VAL_IDX_PATH.exists():
        train_idx = np.load(TRAIN_IDX_PATH)
        val_idx = np.load(VAL_IDX_PATH)
        return train_idx, val_idx

    indices = np.arange(len(targets))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=5000,
        stratify=targets,
        random_state=seed,
        shuffle=True,
    )
    TRAIN_IDX_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(TRAIN_IDX_PATH, train_idx)
    np.save(VAL_IDX_PATH, val_idx)
    return train_idx, val_idx


def _transforms(input_size=128, augment=True):
    # redimensiona para o modelo e usa a normalização do ImageNet
    eval_transform = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    if augment:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    else:
        train_transform = eval_transform

    return train_transform, eval_transform


def get_transfer_loaders(
    data_root="./data",
    batch_size=64,
    num_workers=2,
    input_size=128,
    seed=42,
):
    # retorna treino, validação e teste com as mesmas divisões do baseline
    data_root = Path(data_root)
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root

    train_transform, eval_transform = _transforms(input_size=input_size)
    train_full = datasets.CIFAR10(
        root=str(data_root), train=True, download=True, transform=train_transform
    )
    eval_full = datasets.CIFAR10(
        root=str(data_root), train=True, download=True, transform=eval_transform
    )
    test_set = datasets.CIFAR10(
        root=str(data_root), train=False, download=True, transform=eval_transform
    )

    train_idx, val_idx = _get_or_create_split(np.asarray(train_full.targets), seed)
    pin_memory = torch.cuda.is_available()
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }

    train_loader = DataLoader(
        Subset(train_full, train_idx), shuffle=True, **common
    )
    val_loader = DataLoader(
        Subset(eval_full, val_idx), shuffle=False, **common
    )
    test_loader = DataLoader(test_set, shuffle=False, **common)
    return train_loader, val_loader, test_loader
