"""
Análise comparativa final: CNN própria x transfer learning.

Não treina nada. Lê os resultados de src/train.py e src/evalue_test.py
(results/runs/ e results/test/) e de src/train_transfer.py (results/transfer_learning/) e gera, em results/comparacao/:

- tabela_final.csv/.tex ............ teste, parâmetros, tempo de treino e de inferência
- tabela_cnn_experimentos.csv/.tex . baseline x modificações (validação, overfitting)
- tabela_tl_experimentos.csv/.tex .. estratégias de transfer learning (validação)
- metricas_por_classe.csv/.tex ..... precision, recall e F1 por classe (teste)
- pares_mais_confundidos.csv ....... pares de classes com mais erros (teste)
- curvas_cnn.png, curvas_tl.png .... loss e acurácia de treino/validação por época
- validacao_cnn_barras.png ......... acurácia de validação de cada modificação
- acuracia_vs_parametros.png ....... complexidade x desempenho
- confusao_<modelo>.png ............ matrizes de confusão normalizadas

Tempo de inferência: medido na máquina em que o script roda, com pesos
aleatórios (o tempo não depende do valor dos pesos), na resolução de entrada
de cada modelo (32x32 para a CNN própria, 128x128 para os pré-treinados).

Uso:
    python -m src.compare
    python -m src.compare --skip-inference
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TL_DIR = PROJECT_ROOT / "results" / "transfer_learning"
OUT_DIR = PROJECT_ROOT / "results" / "comparacao"

CLASS_PT = {
    "airplane": "avião", "automobile": "automóvel", "bird": "pássaro", "cat": "gato",
    "deer": "cervo", "dog": "cachorro", "frog": "sapo", "horse": "cavalo",
    "ship": "navio", "truck": "caminhão",
}
ARCH_PT = {"resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2"}
STRATEGY_PT = {"frozen": "backbone congelado", "partial": "descongelamento parcial"}


# ----------------------------------------------------------------------------
# leitura
# ----------------------------------------------------------------------------
def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_confusion(path):
    rows = read_csv(path)
    classes = [r["classe_real"] for r in rows]
    matrix = np.array([[int(r[c]) for c in classes] for r in rows])
    return classes, matrix


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_tex(path, header, rows, align):
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\hline", " & ".join(header) + " \\\\", "\\hline"]
    for row in rows:
        lines.append(" & ".join(str(v) for v in row) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pct(value):
    return f"{100 * float(value):.2f}".replace(".", ",")


def fmt_int(value):
    return f"{int(float(value)):,}".replace(",", ".")


def fmt_num(value, digits=1):
    return f"{float(value):.{digits}f}".replace(".", ",")


def tex_escape(text):
    return str(text).replace("_", "\\_").replace("%", "\\%")



# ----------------------------------------------------------------------------
# resultados da CNN própria (src/train.py e src/evalue_test.py)
# ----------------------------------------------------------------------------
RUNS_DIR = PROJECT_ROOT / "results" / "runs"
TEST_DIR = PROJECT_ROOT / "results" / "test"


def load_cnn_results():
    """Converte results/runs/*.json e results/test/*_test.json para o formato das tabelas.

    Retorna (resumo por experimento, histórico por época, resultado de teste).
    Com várias seeds, a acurácia de validação é a média (e o desvio) entre as seeds;
    as curvas usam a seed com melhor validação.
    """
    import json
    import statistics as st

    groups = {}
    for path in sorted(RUNS_DIR.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        groups.setdefault(run["name"], []).append(run)
    try:
        from src.cnn_variants import EXPERIMENTS
        order = [n for n in EXPERIMENTS if n in groups]
    except ImportError:
        order = sorted(groups)

    summary, history = [], []
    for name in order:
        runs = groups[name]
        best = max(runs, key=lambda r: r["best_val_acc"])
        vals = [r["best_val_acc"] for r in runs]
        h = best["history"]
        summary.append({
            "experiment": name,
            "n_seeds": len(runs),
            "best_val_accuracy": st.mean(vals),
            "val_std": st.stdev(vals) if len(vals) > 1 else 0.0,
            "best_epoch": best["best_epoch"],
            "final_train_accuracy": st.mean(r["history"]["train_acc"][-1] for r in runs),
            "final_val_accuracy": st.mean(r["history"]["val_acc"][-1] for r in runs),
            "total_parameters": runs[0]["n_params"],
            "training_seconds": st.mean(r["train_time_s"] for r in runs),
            "best_seed": best["seed"],
        })
        for i in range(len(h["val_acc"])):
            history.append({
                "experiment": name, "epoch": i + 1,
                "train_loss": h["train_loss"][i], "train_accuracy": h["train_acc"][i],
                "val_loss": h["val_loss"][i], "val_accuracy": h["val_acc"][i],
            })

    final = []
    for path in sorted(TEST_DIR.glob("*_test.json")):
        test = json.loads(path.read_text(encoding="utf-8"))
        run = next(r for r in groups.get(test["name"], []) if r["seed"] == test["seed"])
        matrix = np.array(test["confusion_matrix"])
        classes = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]
        matrix_path = OUT_DIR / f"cnn_{test['name']}_s{test['seed']}_confusion_matrix.csv"
        write_csv(matrix_path,
                  [{"classe_real": c, **dict(zip(classes, row.tolist()))} for c, row in zip(classes, matrix)],
                  ["classe_real", *classes])
        final.append({
            "experiment": test["name"], "seed": test["seed"],
            "best_val_accuracy": run["best_val_acc"], "test_accuracy": test["test_acc"],
            "confusion_matrix": matrix_path.relative_to(PROJECT_ROOT).as_posix(),
        })
    return summary, history, final

# ----------------------------------------------------------------------------
# tempo de inferência
# ----------------------------------------------------------------------------
def build_model_for_timing(key):
    if key.startswith("cnn:"):
        from src.cnn_variants import EXPERIMENTS, build_model as build_cnn
        return build_cnn(EXPERIMENTS[key.split(":", 1)[1]]), 32
    from src.transfer_learning import build_model
    _, arch, strategy = key.split(":")
    return build_model(arch, strategy, pretrained=False), 128


def measure_inference(model, input_size, device, batch_size=256, n_images=5000, latency_runs=100):
    model = model.to(device).eval()
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    with torch.no_grad():
        batch = torch.randn(batch_size, 3, input_size, input_size, device=device)
        for _ in range(3):  # aquecimento
            model(batch)
        sync()
        n_batches = max(1, n_images // batch_size)
        start = time.perf_counter()
        for _ in range(n_batches):
            model(batch)
        sync()
        throughput = n_batches * batch_size / (time.perf_counter() - start)

        single = torch.randn(1, 3, input_size, input_size, device=device)
        for _ in range(10):
            model(single)
        sync()
        start = time.perf_counter()
        for _ in range(latency_runs):
            model(single)
        sync()
        latency_ms = 1000 * (time.perf_counter() - start) / latency_runs
    return throughput, latency_ms


# ----------------------------------------------------------------------------
# métricas por classe
# ----------------------------------------------------------------------------
def per_class_metrics(matrix):
    tp = np.diag(matrix).astype(float)
    recall = tp / np.maximum(matrix.sum(1), 1)
    precision = tp / np.maximum(matrix.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return precision, recall, f1


def confused_pairs(matrix, classes, top=5):
    pairs = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            pairs.append((int(matrix[i, j] + matrix[j, i]), int(matrix[i, j]), int(matrix[j, i]),
                          classes[i], classes[j]))
    return sorted(pairs, reverse=True)[:top]


# ----------------------------------------------------------------------------
# gráficos
# ----------------------------------------------------------------------------
def plot_curves(history, group_key, label_fn, path, title):
    groups = []
    for row in history:
        key = group_key(row)
        if key not in groups:
            groups.append(key)
    if not groups:
        return
    n = len(groups)
    cols = 2 if n == 4 else min(3, n)
    rows_n = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_n * 2, cols, figsize=(4.2 * cols, 3.0 * rows_n * 2), squeeze=False)
    for k, key in enumerate(groups):
        data = [r for r in history if group_key(r) == key]
        epochs = [int(r["epoch"]) for r in data]
        r_i, c_i = divmod(k, cols)
        ax_loss, ax_acc = axes[2 * r_i][c_i], axes[2 * r_i + 1][c_i]
        ax_loss.plot(epochs, [float(r["train_loss"]) for r in data], label="treino")
        ax_loss.plot(epochs, [float(r["val_loss"]) for r in data], label="validação")
        ax_acc.plot(epochs, [100 * float(r["train_accuracy"]) for r in data], label="treino")
        ax_acc.plot(epochs, [100 * float(r["val_accuracy"]) for r in data], label="validação")
        ax_loss.set_title(label_fn(key), fontsize=10)
        ax_loss.set_ylabel("perda")
        ax_acc.set_ylabel("acurácia (%)")
        ax_acc.set_xlabel("época")
        for ax in (ax_loss, ax_acc):
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    for k in range(n, rows_n * cols):
        r_i, c_i = divmod(k, cols)
        axes[2 * r_i][c_i].axis("off")
        axes[2 * r_i + 1][c_i].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(matrix, classes, path, title):
    norm = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    labels = [CLASS_PT.get(c, c) for c in classes]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("classe predita")
    ax.set_ylabel("classe real")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Análise comparativa dos modelos.")
    parser.add_argument("--skip-inference", action="store_true", help="Não mede tempo de inferência.")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cnn_summary, cnn_history, cnn_final = load_cnn_results()
    tl_summary = read_csv(TL_DIR / "experiment_summary.csv")
    tl_history = read_csv(TL_DIR / "training_history.csv")
    tl_final = read_csv(TL_DIR / "final_test_results.csv")
    if not cnn_final:
        print("AVISO: teste da CNN própria ainda não existe "
              "(rode python -m src.evalue_test --name <melhor> --seed <seed>).")

    # ---------------- tabela dos experimentos da CNN ----------------
    if cnn_summary:
        rows_csv, rows_tex = [], []
        for r in cnn_summary:
            gap = float(r["final_train_accuracy"]) - float(r["final_val_accuracy"])
            rows_csv.append({**r, "train_val_gap": gap})
            rows_tex.append([
                tex_escape(r["experiment"]), fmt_int(r["total_parameters"]),
                f"{pct(r['best_val_accuracy'])} $\\pm$ {pct(r['val_std'])} ({r['n_seeds']})",
                r["best_epoch"],
                pct(r["final_train_accuracy"]), pct(gap),
                fmt_num(float(r["training_seconds"]) / 60),
            ])
        write_csv(OUT_DIR / "tabela_cnn_experimentos.csv", rows_csv, list(rows_csv[0].keys()))
        write_tex(OUT_DIR / "tabela_cnn_experimentos.tex",
                  ["Experimento", "Parâmetros", "Val. (\\%) (seeds)", "Melhor época",
                   "Treino final (\\%)", "Treino $-$ val. (p.p.)", "Tempo (min)"],
                  rows_tex, "lrrrrrr")

        baseline = next((float(r["best_val_accuracy"]) for r in cnn_summary
                         if r["experiment"] == "baseline"), None)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        names = [r["experiment"] for r in cnn_summary]
        vals = [100 * float(r["best_val_accuracy"]) for r in cnn_summary]
        bars = ax.bar(range(len(names)), vals, color=["#555" if n == "baseline" else "#3b7dd8" for n in names])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.1, fmt_num(v, 2), ha="center", fontsize=8)
        if baseline is not None:
            ax.axhline(100 * baseline, color="#555", ls="--", lw=1)
        ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
        ax.set_ylabel("acurácia de validação (%)")
        ax.set_ylim(min(vals) - 3, max(vals) + 1.5)
        ax.set_title("CNN própria: baseline x modificações")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "validacao_cnn_barras.png", dpi=200)
        plt.close(fig)

    # ---------------- tabela dos experimentos de TL ----------------
    if tl_summary:
        write_csv(OUT_DIR / "tabela_tl_experimentos.csv", tl_summary, list(tl_summary[0].keys()))
        write_tex(OUT_DIR / "tabela_tl_experimentos.tex",
                  ["Arquitetura", "Estratégia", "Parâm. treináveis", "Val. (\\%)", "Tempo (min)"],
                  [[ARCH_PT[r["architecture"]], STRATEGY_PT[r["strategy"]],
                    fmt_int(r["trainable_parameters"]), pct(r["best_val_accuracy"]),
                    fmt_num(float(r["training_seconds"]) / 60)] for r in tl_summary],
                  "llrrr")

    # ---------------- modelos finais ----------------
    finals = []  # (nome, chave de timing, val, teste, params totais, treináveis, segundos, matriz)
    for r in cnn_final:
        s = next(x for x in cnn_summary if x["experiment"] == r["experiment"])
        finals.append({
            "modelo": f"CNN própria ({r['experiment']}, seed {r['seed']})",
            "key": f"cnn:{r['experiment']}",
            "val": r["best_val_accuracy"], "teste": r["test_accuracy"],
            "params": s["total_parameters"], "treinaveis": s["total_parameters"],
            "segundos": s["training_seconds"],
            "matriz": PROJECT_ROOT / r["confusion_matrix"],
        })
    for r in tl_final:
        s = next(x for x in tl_summary
                 if x["architecture"] == r["architecture"] and x["strategy"] == r["strategy"])
        finals.append({
            "modelo": f"{ARCH_PT[r['architecture']]} ({STRATEGY_PT[r['strategy']]})",
            "key": f"tl:{r['architecture']}:{r['strategy']}",
            "val": r["best_val_accuracy"], "teste": r["test_accuracy"],
            "params": s["total_parameters"], "treinaveis": s["trainable_parameters"],
            "segundos": s["training_seconds"],
            "matriz": PROJECT_ROOT / r["confusion_matrix"],
        })

    if not args.skip_inference:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Medindo inferência em: {device}")
        for f in finals:
            model, size = build_model_for_timing(f["key"])
            throughput, latency = measure_inference(model, size, device)
            f["imgs_por_s"], f["latencia_ms"] = throughput, latency
            print(f"  {f['modelo']}: {throughput:,.0f} img/s (lote 256) | {latency:.2f} ms (lote 1)")

    final_rows = []
    for f in finals:
        final_rows.append({
            "modelo": f["modelo"], "val_accuracy": f["val"], "test_accuracy": f["teste"],
            "total_parameters": f["params"], "trainable_parameters": f["treinaveis"],
            "training_minutes": float(f["segundos"]) / 60,
            "inference_imgs_per_s": f.get("imgs_por_s", ""),
            "inference_latency_ms": f.get("latencia_ms", ""),
        })
    if final_rows:
        write_csv(OUT_DIR / "tabela_final.csv", final_rows, list(final_rows[0].keys()))
        header = ["Modelo", "Val. (\\%)", "Teste (\\%)", "Parâmetros", "Treináveis", "Treino (min)"]
        if not args.skip_inference:
            header += ["Inferência (img/s)", "Latência (ms)"]
        tex_rows = []
        for f in final_rows:
            row = [tex_escape(f["modelo"]), pct(f["val_accuracy"]), pct(f["test_accuracy"]),
                   fmt_int(f["total_parameters"]), fmt_int(f["trainable_parameters"]),
                   fmt_num(f["training_minutes"])]
            if not args.skip_inference:
                row += [fmt_int(f["inference_imgs_per_s"]), fmt_num(f["inference_latency_ms"], 2)]
            tex_rows.append(row)
        write_tex(OUT_DIR / "tabela_final.tex", header, tex_rows, "l" + "r" * (len(header) - 1))

    # ---------------- por classe e confusões ----------------
    per_class_rows, pair_rows = [], []
    classes = None
    f1_table = {}
    for f in finals:
        classes, matrix = read_confusion(f["matriz"])
        precision, recall, f1 = per_class_metrics(matrix)
        f1_table[f["modelo"]] = (precision, recall, f1)
        for c, p, r_, f1_ in zip(classes, precision, recall, f1):
            per_class_rows.append({"modelo": f["modelo"], "classe": CLASS_PT.get(c, c),
                                   "precision": p, "recall": r_, "f1": f1_})
        for total, a_b, b_a, a, b in confused_pairs(matrix, classes):
            pair_rows.append({"modelo": f["modelo"], "classe_a": CLASS_PT[a], "classe_b": CLASS_PT[b],
                              "erros_total": total, "a_predito_como_b": a_b, "b_predito_como_a": b_a})
        slug = f["key"].replace(":", "_")
        plot_confusion(matrix, classes, OUT_DIR / f"confusao_{slug}.png", f["modelo"])

    if per_class_rows:
        write_csv(OUT_DIR / "metricas_por_classe.csv", per_class_rows, list(per_class_rows[0].keys()))
        write_csv(OUT_DIR / "pares_mais_confundidos.csv", pair_rows, list(pair_rows[0].keys()))
        # tabela .tex: recall e F1 por classe, um par de colunas por modelo
        models = list(f1_table)
        header = ["Classe"] + [f"F1 {tex_escape(m)}" for m in models]
        rows = []
        for i, c in enumerate(classes):
            rows.append([CLASS_PT.get(c, c)] + [fmt_num(f1_table[m][2][i], 3) for m in models])
        write_tex(OUT_DIR / "metricas_por_classe.tex", header, rows, "l" + "r" * len(models))

    # ---------------- curvas ----------------
    plot_curves(cnn_history, lambda r: r["experiment"], lambda k: k,
                OUT_DIR / "curvas_cnn.png", "CNN própria: treino x validação")
    plot_curves(tl_history, lambda r: (r["architecture"], r["strategy"]),
                lambda k: f"{ARCH_PT[k[0]]} – {STRATEGY_PT[k[1]]}",
                OUT_DIR / "curvas_tl.png", "Transfer learning: treino x validação")

    # ---------------- complexidade x desempenho (validação) ----------------
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    if cnn_summary:
        ax.scatter([int(r["total_parameters"]) for r in cnn_summary],
                   [100 * float(r["best_val_accuracy"]) for r in cnn_summary],
                   marker="o", color="#3b7dd8", label="CNN própria (variações)")
        for r in cnn_summary:
            ax.annotate(r["experiment"], (int(r["total_parameters"]), 100 * float(r["best_val_accuracy"])),
                        fontsize=7, xytext=(4, 3), textcoords="offset points")
    if tl_summary:
        ax.scatter([int(r["trainable_parameters"]) for r in tl_summary],
                   [100 * float(r["best_val_accuracy"]) for r in tl_summary],
                   marker="s", color="#d8613b", label="Transfer learning (parâm. treináveis)")
        for r in tl_summary:
            ax.annotate(f"{ARCH_PT[r['architecture']]} {r['strategy']}",
                        (int(r["trainable_parameters"]), 100 * float(r["best_val_accuracy"])),
                        fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("número de parâmetros (escala log)")
    ax.set_ylabel("acurácia de validação (%)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title("Complexidade x desempenho")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "acuracia_vs_parametros.png", dpi=200)
    plt.close(fig)

    print(f"Arquivos gerados em {OUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
