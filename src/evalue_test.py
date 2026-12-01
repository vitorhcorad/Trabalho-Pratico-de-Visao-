"""
Avaliação final no conjunto de teste que roda somente depois de escolher a configuração
com base na validação (python -m src.analyze).

Comando para utilização: python -m src.evaluate_test --name residual --seed 42
Saídas em results/test/: <tag>_test.json e <tag>_confusion.pdf
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.cnn_variants import EXPERIMENTS, build_model
from src.data_loader import get_loaders
from src.train import CKPT_DIR, get_device

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
OUT_DIR = Path("results/test")


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def plot_confusion(cm, path, title):
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set(xlabel="Classe prevista", ylabel="Classe real", title=title)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, choices=list(EXPERIMENTS))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = get_device()
    tag = f"{args.name}_s{args.seed}"

    model = build_model(EXPERIMENTS[args.name]).to(device)
    model.load_state_dict(torch.load(CKPT_DIR / f"{tag}.pt", map_location=device))

    _, _, test_loader = get_loaders(augment=False)
    y_true, y_pred = predict(model, test_loader, device)

    acc = float((y_true == y_pred).mean())
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, digits=4)
    print(f"\n[{tag}] Acurácia no TESTE: {acc * 100:.2f}%\n")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))

    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(-off, axis=None)[:5], off.shape))[0]
    confusions = [{"real": CLASSES[i], "prevista": CLASSES[j], "n": int(off[i, j])} for i, j in top]
    print("Pares mais confundidos (real -> previsto):")
    for c in confusions:
        print(f"  {c['real']} -> {c['prevista']}: {c['n']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{tag}_test.json").write_text(json.dumps(
        {"name": args.name, "seed": args.seed, "test_acc": acc, "report": report,
         "confusion_matrix": cm.tolist(), "top_confusions": confusions}, indent=2))
    plot_confusion(cm, OUT_DIR / f"{tag}_confusion.pdf", f"{args.name} (teste) - acc {acc * 100:.2f}%")


if __name__ == "__main__":
    main()
