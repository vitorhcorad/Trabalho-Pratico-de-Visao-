"""
Verificações de sanidade, apenas treino e validação sem alteração no teste.

Comando para utilização: python -m src.sanity_check
"""
import json
import math

import numpy as np
import torch
from torchvision import datasets

from src.cnn_variants import EXPERIMENTS, build_model
from src.data_loader import TRAIN_IDX_PATH, VAL_IDX_PATH, get_loaders
from src.train import CKPT_DIR, RUNS_DIR, get_device, run_epoch
from src.utils import count_parameters

TOL_ACC = 2e-3  # ~10 imagens em 5000


def check(ok: bool, msg: str) -> bool:
    print(f"  [{'OK' if ok else 'FALHA'}] {msg}")
    return ok


def check_split():
    print("\n1) Divisão treino/validação")
    train_idx, val_idx = np.load(TRAIN_IDX_PATH), np.load(VAL_IDX_PATH)
    targets = np.array(datasets.CIFAR10(root="./data", train=True, download=False).targets)

    check(len(train_idx) == 45000, f"treino com 45.000 imagens (tem {len(train_idx)})")
    check(len(val_idx) == 5000, f"validação com 5.000 imagens (tem {len(val_idx)})")
    check(len(set(train_idx) & set(val_idx)) == 0, "treino e validação sem interseção")
    check(len(set(train_idx) | set(val_idx)) == 50000, "união cobre as 50.000 imagens originais")

    per_class = np.bincount(targets[val_idx], minlength=10)
    check(bool((per_class == 500).all()), f"validação estratificada (imagens por classe: {per_class.tolist()})")


def check_runs():
    print("\n2) Consistência dos JSONs dos runs")
    runs = [json.loads(p.read_text()) for p in sorted(RUNS_DIR.glob("*.json"))]
    if not runs:
        print("  Nenhum run encontrado.")
        return []

    hp_sets = {json.dumps(r["hyperparams"], sort_keys=True) for r in runs}
    check(len(hp_sets) == 1, f"hiperparâmetros idênticos em todos os runs ({len(hp_sets)} conjunto(s) distinto(s))")
    if len(hp_sets) > 1:
        for hp in hp_sets:
            print("     ", hp)

    for r in runs:
        tag = f"{r['name']}_s{r['seed']}"
        h = r["history"]
        n_ep = r["hyperparams"]["epochs"]
        ok_len = all(len(v) == n_ep for v in h.values())
        ok_nan = not any(math.isnan(x) or math.isinf(x) for k in ("train_loss", "val_loss") for x in h[k])
        ok_best = abs(max(h["val_acc"]) - r["best_val_acc"]) < 1e-9 and h["val_acc"][r["best_epoch"] - 1] == max(h["val_acc"])
        ok_params = count_parameters(build_model(EXPERIMENTS[r["name"]])) == r["n_params"]
        check(ok_len and ok_nan and ok_best and ok_params,
              f"{tag}: {n_ep} épocas, sem NaN, melhor época coerente, parâmetros={r['n_params']:,}"
              f" | val acc={r['best_val_acc'] * 100:.2f}%")
    return runs


def check_checkpoints(runs):
    print("\n3) Checkpoint reavaliado na validação == acurácia registrada")
    device = get_device()
    _, val_loader, _ = get_loaders(augment=False, num_workers=0)
    criterion = torch.nn.CrossEntropyLoss()
    for r in runs:
        tag = f"{r['name']}_s{r['seed']}"
        path = CKPT_DIR / f"{tag}.pt"
        if not path.exists():
            print(f"  [PULADO] {tag}: checkpoint não encontrado")
            continue
        model = build_model(EXPERIMENTS[r["name"]]).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        _, acc = run_epoch(model, val_loader, criterion, device)
        check(abs(acc - r["best_val_acc"]) < TOL_ACC,
              f"{tag}: reavaliado {acc * 100:.2f}% vs registrado {r['best_val_acc'] * 100:.2f}%")


def main():
    check_split()
    runs = check_runs()
    check_checkpoints(runs)


if __name__ == "__main__":
    main()
