"""
Treina e valida os experimentos arquiteturais, apenas treino e validação sem alteração no teste.

Comando para utilização (a partir da raiz do projeto):
    python -m src.train                                   # todos os experimentos, seed 42
    python -m src.train --only baseline no_bn residual   # apenas alguns
    python -m src.train --seeds 42 43 44                  # várias seeds (média ± desvio)
    python -m src.train --epochs 2 --only baseline        # teste rápido (salva em results/*_debug)
"""
import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn

from src.cnn_variants import EXPERIMENTS, build_model
from src.data_loader import get_loaders
from src.utils import count_parameters, set_seed

RUNS_DIR = Path("results/runs")
CKPT_DIR = Path("results/checkpoints")

# Hiperparâmetros FIXOS para todos os experimentos (definidos antes de comparar).
HYPERPARAMS = {
    "loss": "CrossEntropyLoss",
    "optimizer": "AdamW",
    "lr": 1e-3,
    "weight_decay": 5e-4,
    "scheduler": "CosineAnnealingLR",
    "batch_size": 128,
    "epochs": 40,
    "augment": True,
}

# Ajustes por experimento, se (e somente se) forem necessários. Documentar no relatório!
# Exemplo: {"no_bn": {"lr": 3e-4}}
HP_OVERRIDES = {}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Uma época. Com optimizer -> treino; sem optimizer -> avaliação. Retorna (loss, acc)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def measure_inference_ms(model, loader, device, n_repeats: int = 50) -> float:
    """Tempo médio de inferência por imagem (ms), usando um batch fixo já na GPU."""
    model.eval()
    x, _ = next(iter(loader))
    x = x.to(device)
    for _ in range(5):  # warm-up
        model(x)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(n_repeats):
        model(x)
    _sync(device)
    return 1000 * (time.perf_counter() - t0) / (n_repeats * x.size(0))


def run_experiment(name, cfg, hp, seed, device, runs_dir, ckpt_dir, num_workers):
    tag = f"{name}_s{seed}"
    set_seed(seed)

    train_loader, val_loader, _ = get_loaders(
        batch_size=hp["batch_size"], augment=hp["augment"], num_workers=num_workers
    )

    model = build_model(cfg).to(device)
    n_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=hp["epochs"])

    history = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "epoch_time_s"]}
    best_val, best_epoch = 0.0, 0
    ckpt_path = ckpt_dir / f"{tag}.pt"

    print(f"\n=== {tag} | {n_params:,} parâmetros ===")
    for epoch in range(1, hp["epochs"] + 1):
        _sync(device)
        t0 = time.perf_counter()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        _sync(device)
        dt = time.perf_counter() - t0

        for k, v in zip(history, [tr_loss, tr_acc, va_loss, va_acc, dt]):
            history[k].append(v)

        if va_acc > best_val:
            best_val, best_epoch = va_acc, epoch
            torch.save(model.state_dict(), ckpt_path)

        print(f"[{tag}] ep {epoch:02d}/{hp['epochs']} "
              f"train {tr_loss:.3f}/{tr_acc:.4f} | val {va_loss:.3f}/{va_acc:.4f} | {dt:.1f}s")

    record = {
        "name": name,
        "seed": seed,
        "config": asdict(cfg),
        "hyperparams": hp,
        "n_params": n_params,
        "best_val_acc": best_val,
        "best_epoch": best_epoch,
        "train_time_s": sum(history["epoch_time_s"]),
        "inference_ms_per_image": measure_inference_ms(model, val_loader, device),
        "history": history,
    }
    (runs_dir / f"{tag}.json").write_text(json.dumps(record, indent=2))
    print(f"[{tag}] melhor val acc = {best_val:.4f} (época {best_epoch})")
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=None, help="sobrescreve épocas (teste rápido)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--force", action="store_true", help="refaz runs já existentes")
    args = parser.parse_args()

    runs_dir, ckpt_dir = RUNS_DIR, CKPT_DIR
    base_hp = dict(HYPERPARAMS)
    if args.epochs is not None:
        base_hp["epochs"] = args.epochs
        runs_dir, ckpt_dir = Path("results/runs_debug"), Path("results/checkpoints_debug")
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Dispositivo: {device}")

    for name in args.only:
        hp = {**base_hp, **HP_OVERRIDES.get(name, {})}
        for seed in args.seeds:
            if (runs_dir / f"{name}_s{seed}.json").exists() and not args.force:
                print(f"[skip] {name}_s{seed} já existe (use --force para refazer)")
                continue
            run_experiment(name, EXPERIMENTS[name], hp, seed, device, runs_dir, ckpt_dir, args.workers)


if __name__ == "__main__":
    main()
