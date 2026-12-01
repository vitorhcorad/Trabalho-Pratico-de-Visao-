"""
Consolida os experimentos da validação em tabela e gráficos vetoriais (PDF).

Comando para utilização: python -m src.analyze
Saídas em results/: summary.csv, summary.tex, val_curves.pdf, train_val_grid.pdf, params_vs_acc.pdf
"""
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.cnn_variants import EXPERIMENTS

RUNS_DIR = Path("results/runs")
OUT_DIR = Path("results")


def load_groups():
    groups = defaultdict(list)
    for p in sorted(RUNS_DIR.glob("*.json")):
        r = json.loads(p.read_text())
        groups[r["name"]].append(r)
    return {n: groups[n] for n in EXPERIMENTS if n in groups}  # ordem do dicionário de experimentos arquiteturais


def mean_std(values):
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def build_rows(groups):
    rows = []
    for name, runs in groups.items():
        acc_m, acc_s = mean_std([r["best_val_acc"] * 100 for r in runs])
        gap = [(r["history"]["train_acc"][-1] - r["history"]["val_acc"][-1]) * 100 for r in runs]
        rows.append({
            "experimento": name,
            "params": runs[0]["n_params"],
            "val_acc_mean": acc_m,
            "val_acc_std": acc_s,
            "n_seeds": len(runs),
            "melhor_epoca": round(st.mean(r["best_epoch"] for r in runs)),
            "gap_treino_val_pp": st.mean(gap),
            "tempo_treino_s": st.mean(r["train_time_s"] for r in runs),
            "inferencia_ms_img": st.mean(r["inference_ms_per_image"] for r in runs),
        })
    return rows


def write_outputs(rows):
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    header = "| Experimento | Params | Val acc (%) | Gap treino-val (pp) | Tempo treino (s) | Inferência (ms/img) |"
    print(header)
    print("|" + "---|" * 6)
    tex = [r"\begin{tabular}{lrrrrr}", r"\hline",
           r"Experimento & Params & Val acc (\%) & Gap (pp) & Treino (s) & Inf. (ms/img) \\", r"\hline"]
    for r in rows:
        acc = f"{r['val_acc_mean']:.2f} ± {r['val_acc_std']:.2f}"
        print(f"| {r['experimento']} | {r['params']:,} | {acc} | {r['gap_treino_val_pp']:+.2f} | "
              f"{r['tempo_treino_s']:.0f} | {r['inferencia_ms_img']:.4f} |")
        name = r["experimento"].replace("_", r"\_")
        tex.append(f"{name} & {r['params']:,} & {r['val_acc_mean']:.2f} $\\pm$ {r['val_acc_std']:.2f} & "
                   f"{r['gap_treino_val_pp']:+.2f} & {r['tempo_treino_s']:.0f} & {r['inferencia_ms_img']:.4f} \\\\")
    tex += [r"\hline", r"\end{tabular}"]
    (OUT_DIR / "summary.tex").write_text("\n".join(tex))

    best = max(rows, key=lambda r: r["val_acc_mean"])
    print(f"\nMelhor configuração na VALIDAÇÃO: {best['experimento']} ({best['val_acc_mean']:.2f}%)")


def plot_val_curves(groups):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, runs in groups.items():
        h = runs[0]["history"]
        ep = range(1, len(h["val_acc"]) + 1)
        axes[0].plot(ep, [a * 100 for a in h["val_acc"]], label=name)
        axes[1].plot(ep, h["val_loss"], label=name)
    axes[0].set(xlabel="Época", ylabel="Acurácia de validação (%)")
    axes[1].set(xlabel="Época", ylabel="Loss de validação")
    axes[0].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "val_curves.pdf")
    plt.close(fig)


def plot_train_val_grid(groups):
    n = len(groups)
    cols = 3
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    for ax, (name, runs) in zip(axes.flat, groups.items()):
        h = runs[0]["history"]
        ep = range(1, len(h["val_acc"]) + 1)
        ax.plot(ep, [a * 100 for a in h["train_acc"]], label="treino")
        ax.plot(ep, [a * 100 for a in h["val_acc"]], label="validação")
        ax.set_title(name, fontsize=9)
        ax.set(xlabel="Época", ylabel="Acurácia (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "train_val_grid.pdf")
    plt.close(fig)


def plot_params_vs_acc(rows):
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in rows:
        ax.errorbar(r["params"], r["val_acc_mean"], yerr=r["val_acc_std"], fmt="o", capsize=3)
        ax.annotate(r["experimento"], (r["params"], r["val_acc_mean"]), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set(xlabel="Parâmetros treináveis (escala log)", ylabel="Acurácia de validação (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "params_vs_acc.pdf")
    plt.close(fig)


def main():
    groups = load_groups()
    if not groups:
        raise SystemExit("Nenhum run encontrado em results/runs. Rode python -m src.train primeiro.")
    rows = build_rows(groups)
    write_outputs(rows)
    plot_val_curves(groups)
    plot_train_val_grid(groups)
    plot_params_vs_acc(rows)
    print("Gráficos salvos em results/*.pdf")


if __name__ == "__main__":
    main()
