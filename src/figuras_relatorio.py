"""
Figuras compactas do relatório (PDF vetorial), geradas a partir dos resultados.

Não treina nada. Lê results/runs/*.json, results/test/*_test.json e
results/transfer_learning/*.csv e grava em results/comparacao/figuras_relatorio/:

- curvas_cnn.pdf ... acurácia e perda (treino tracejado, validação contínua) da
                     melhor seed de cada experimento da CNN própria
- curvas_tl.pdf .... o mesmo para as quatro configurações de transfer learning
- confusao.pdf ..... matrizes de confusão no teste (CNN, ResNet-18, MobileNetV2) lado a lado

Uso:
    python -m src.figuras_relatorio
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
TEST = ROOT / "results" / "test"
TL = ROOT / "results" / "transfer_learning"
OUT = ROOT / "results" / "comparacao" / "figuras_relatorio"

CLASSES_PT = ["avião", "automóvel", "pássaro", "gato", "cervo",
              "cachorro", "sapo", "cavalo", "navio", "caminhão"]
CNN_ORDER = ["baseline", "depth_shallow", "depth_deep", "no_bn", "no_dropout", "residual"]
TL_ORDER = [("resnet18", "frozen", "ResNet-18 congelado"), ("resnet18", "partial", "ResNet-18 parcial"),
            ("mobilenet_v2", "frozen", "MobileNetV2 congelado"), ("mobilenet_v2", "partial", "MobileNetV2 parcial")]
LEGEND_NOTE = "linha contínua: validação; tracejada: treinamento"

plt.rcParams.update({"font.family": "serif", "font.size": 8})


def _curves(series, ylim_acc, path, ncol_legend=2, ylim_loss=None):
    """series: lista de (rótulo, treino_acc, val_acc, treino_perda, val_perda), valores em 0-1."""
    fig, (ax_a, ax_l) = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for k, (label, tr_acc, va_acc, tr_loss, va_loss) in enumerate(series):
        color = f"C{k}"
        x = np.arange(1, len(va_acc) + 1)
        ax_a.plot(x, 100 * np.array(va_acc), color=color, lw=1.2, marker="o" if len(x) < 10 else None, ms=3, label=label)
        ax_a.plot(x, 100 * np.array(tr_acc), color=color, lw=0.9, ls="--")
        ax_l.plot(x, va_loss, color=color, lw=1.2, marker="o" if len(x) < 10 else None, ms=3, label=label)
        ax_l.plot(x, tr_loss, color=color, lw=0.9, ls="--")
    ax_a.set_title("(a) acurácia")
    ax_l.set_title("(b) perda")
    ax_a.set_ylabel("acurácia (%)")
    ax_l.set_ylabel("perda")
    if ylim_acc:
        ax_a.set_ylim(*ylim_acc)
    if ylim_loss:
        ax_l.set_ylim(*ylim_loss)
    for ax in (ax_a, ax_l):
        ax.set_xlabel("época")
        ax.grid(alpha=0.3)
    ax_l.legend(fontsize=6.5, ncol=ncol_legend, loc="upper right")
    fig.text(0.5, 0.0, LEGEND_NOTE, ha="center", va="bottom", fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def curvas_cnn():
    best = {}
    for p in sorted(RUNS.glob("*.json")):
        run = json.loads(p.read_text(encoding="utf-8"))
        if run["name"] not in best or run["best_val_acc"] > best[run["name"]]["best_val_acc"]:
            best[run["name"]] = run
    series = []
    for name in CNN_ORDER:
        if name in best:
            h = best[name]["history"]
            series.append((name, h["train_acc"], h["val_acc"], h["train_loss"], h["val_loss"]))
    _curves(series, (60, 100), OUT / "curvas_cnn.pdf", ylim_loss=(0, 1.2))


def curvas_tl():
    rows = list(csv.DictReader((TL / "training_history.csv").open(encoding="utf-8")))
    series = []
    for arch, strat, label in TL_ORDER:
        d = [r for r in rows if r["architecture"] == arch and r["strategy"] == strat]
        if d:
            series.append((label, [float(r["train_accuracy"]) for r in d], [float(r["val_accuracy"]) for r in d],
                           [float(r["train_loss"]) for r in d], [float(r["val_loss"]) for r in d]))
    _curves(series, None, OUT / "curvas_tl.pdf", ncol_legend=1)


def _read_matrix(path):
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    names = [r["classe_real"] for r in rows]
    return np.array([[int(r[c]) for c in names] for r in rows])


def confusao():
    cnn_test = sorted(TEST.glob("*_test.json"))[0]
    t = json.loads(cnn_test.read_text(encoding="utf-8"))
    models = [(f"(a) CNN própria ({t['name']})", np.array(t["confusion_matrix"])),
              ("(b) ResNet-18 parcial", _read_matrix(TL / "resnet18_confusion_matrix.csv")),
              ("(c) MobileNetV2 parcial", _read_matrix(TL / "mobilenet_v2_confusion_matrix.csv"))]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.75))
    for i, (ax, (title, m)) in enumerate(zip(axes, models)):
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1000)
        for a in range(10):
            for b in range(10):
                ax.text(b, a, str(m[a, b]), ha="center", va="center", fontsize=3.6,
                        color="white" if m[a, b] > 500 else "black")
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks(range(10), CLASSES_PT, rotation=90, fontsize=5.5)
        ax.set_yticks(range(10), CLASSES_PT if i == 0 else [], fontsize=5.5)
        ax.set_xlabel("predita", fontsize=7)
        if i == 0:
            ax.set_ylabel("real", fontsize=7)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(OUT / "confusao.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    curvas_cnn()
    curvas_tl()
    confusao()
    print(f"Figuras gravadas em {OUT}")
