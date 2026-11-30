import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.transfer_data import PROJECT_ROOT, get_transfer_loaders
from src.transfer_learning import (
    ARCHITECTURES,
    STRATEGIES,
    build_model,
    count_total_parameters,
    count_trainable_parameters,
    set_training_mode,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None, max_batches=None):
    training = optimizer is not None
    if training:
        set_training_mode(model)
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for batch_index, (images, labels) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_seen += batch_size
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()

    if total_seen == 0:
        raise RuntimeError("Nenhum lote foi processado; confira o limite de lotes.")
    return total_loss / total_seen, total_correct / total_seen


def _write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _merge_csv(path, new_rows, fieldnames, key_fields, replace_group_fields=()):
    # atualiza os registros desta execução sem apagar os experimentos anteriores
    saved = {}
    replacement_groups = {
        tuple(str(row[field]) for field in replace_group_fields)
        for row in new_rows
    }
    if path.exists():
        with path.open(newline="", encoding="utf-8") as csv_file:
            for row in csv.DictReader(csv_file):
                group = tuple(row[field] for field in replace_group_fields)
                if replace_group_fields and group in replacement_groups:
                    continue
                key = tuple(row[field] for field in key_fields)
                saved[key] = row
    for row in new_rows:
        key = tuple(str(row[field]) for field in key_fields)
        saved[key] = row
    merged = list(saved.values())
    _write_csv(path, merged, fieldnames)
    return merged


def _evaluate_test(model, loader, device, max_batches=None):
    model.eval()
    all_labels = []
    all_predictions = []
    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            logits = model(images.to(device, non_blocking=True))
            all_labels.extend(labels.numpy().tolist())
            all_predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())

    matrix = np.zeros((10, 10), dtype=np.int64)
    for actual, predicted in zip(all_labels, all_predictions):
        matrix[actual, predicted] += 1
    accuracy = float(np.trace(matrix) / max(1, matrix.sum()))
    return accuracy, matrix


def train_experiment(
    architecture,
    strategy,
    config,
    loaders,
    device,
    output_dir,
    max_train_batches=None,
    max_val_batches=None,
):
    seed = config["seed"]
    set_seed(seed)
    train_loader, val_loader, _ = loaders
    model = build_model(
        architecture,
        strategy,
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"],
    ).to(device)

    training_cfg = config["training"]
    groups = []
    backbone_params = [p for p in model.parameters() if p.requires_grad]
    head_params = []
    if architecture == "resnet18":
        head_params = list(model.fc.parameters())
    else:
        head_params = list(model.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in backbone_params if id(p) not in head_ids]

    if backbone_params:
        groups.append(
            {"params": backbone_params, "lr": training_cfg["backbone_lr"]}
        )
    groups.append({"params": head_params, "lr": training_cfg["head_lr"]})
    optimizer = torch.optim.AdamW(
        groups, weight_decay=training_cfg["weight_decay"]
    )
    loss_fn = nn.CrossEntropyLoss()

    experiment_name = f"{architecture}_{strategy}"
    checkpoint_path = output_dir / f"{experiment_name}_best.pth"
    history = []
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    patience = training_cfg["early_stopping_patience"]
    epochs_without_improvement = 0
    start_time = time.perf_counter()

    for epoch in range(1, training_cfg["epochs"] + 1):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            loss_fn,
            device,
            optimizer=optimizer,
            max_batches=max_train_batches,
        )
        val_loss, val_accuracy = run_epoch(
            model,
            val_loader,
            loss_fn,
            device,
            max_batches=max_val_batches,
        )
        row = {
            "architecture": architecture,
            "strategy": strategy,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }
        history.append(row)
        print(
            f"{experiment_name} | época {epoch}/{training_cfg['epochs']} | "
            f"treino acc={train_accuracy:.4f} | val acc={val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "architecture": architecture,
                    "strategy": strategy,
                    "epoch": epoch,
                    "val_accuracy": val_accuracy,
                    "model_state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Parada antecipada em {experiment_name}.")
                break

    elapsed_seconds = time.perf_counter() - start_time
    return {
        "architecture": architecture,
        "strategy": strategy,
        "best_val_accuracy": best_val_accuracy,
        "best_val_loss": best_val_loss,
        "total_parameters": count_total_parameters(model),
        "trainable_parameters": count_trainable_parameters(model),
        "training_seconds": elapsed_seconds,
        "checkpoint": checkpoint_path.relative_to(PROJECT_ROOT).as_posix(),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/transfer_learning.yaml", help="Arquivo YAML de configuração."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Roda 1 época e poucos lotes de um experimento; não avalia no teste.",
    )
    parser.add_argument(
        "--architecture", choices=ARCHITECTURES,
        help="Roda só a arquitetura indicada (use junto com --strategy para um único experimento).",
    )
    parser.add_argument(
        "--strategy", choices=STRATEGIES,
        help="Roda só a estratégia indicada (use junto com --architecture para um único experimento).",
    )
    args = parser.parse_args()
    if (args.architecture is None) != (args.strategy is None):
        parser.error("Para rodar um único experimento, informe --architecture e --strategy juntos.")
    if args.smoke_test and args.architecture is not None:
        parser.error("O modo --smoke-test já escolhe sozinho uma configuração curta.")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")
    data_cfg = config["data"]
    if args.smoke_test:
        # Dados inventados e pesos aleatórios: valida o código sem downloads.
        config["model"]["pretrained"] = False
        config["training"]["epochs"] = 1
        data_cfg["batch_size"] = 2
        fake_images = torch.rand(4, 3, data_cfg["input_size"], data_cfg["input_size"])
        fake_labels = torch.tensor([0, 1, 2, 3])
        tiny_dataset = TensorDataset(fake_images, fake_labels)
        tiny_loader = DataLoader(tiny_dataset, batch_size=2, shuffle=False)
        loaders = (tiny_loader, tiny_loader, tiny_loader)
        output_dir = PROJECT_ROOT / config["output_dir"] / "smoke_test"
    else:
        loaders = get_transfer_loaders(
            data_root=data_cfg["root"],
            batch_size=data_cfg["batch_size"],
            num_workers=data_cfg["num_workers"],
            input_size=data_cfg["input_size"],
            seed=config["seed"],
        )
        output_dir = PROJECT_ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    architectures = [args.architecture] if args.architecture else list(ARCHITECTURES)
    strategies = [args.strategy] if args.strategy else list(STRATEGIES)
    if args.smoke_test:
        architectures = ["resnet18"]
        strategies = ["frozen"]
        max_train_batches = 2
        max_val_batches = 1
    else:
        max_train_batches = None
        max_val_batches = None

    summaries = []
    histories = []
    for architecture in architectures:
        for strategy in strategies:
            result = train_experiment(
                architecture,
                strategy,
                config,
                loaders,
                device,
                output_dir,
                max_train_batches=max_train_batches,
                max_val_batches=max_val_batches,
            )
            histories.extend(result.pop("history"))
            summaries.append(result)

    summary_fields = [
            "architecture",
            "strategy",
            "best_val_accuracy",
            "best_val_loss",
            "total_parameters",
            "trainable_parameters",
            "training_seconds",
            "checkpoint",
        ]
    history_fields = [
            "architecture",
            "strategy",
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
        ]
    merged_summaries = _merge_csv(
        output_dir / "experiment_summary.csv",
        summaries,
        summary_fields,
        ("architecture", "strategy"),
    )
    merged_histories = _merge_csv(
        output_dir / "training_history.csv",
        histories,
        history_fields,
        ("architecture", "strategy", "epoch"),
        replace_group_fields=("architecture", "strategy"),
    )
    for row in merged_summaries:
        for field in ("best_val_accuracy", "best_val_loss", "training_seconds"):
            row[field] = float(row[field])
        for field in ("total_parameters", "trainable_parameters"):
            row[field] = int(row[field])
    with (output_dir / "experiment_summary.json").open(
        "w", encoding="utf-8"
    ) as json_file:
        json.dump(merged_summaries, json_file, indent=2, ensure_ascii=False)

    if args.smoke_test:
        print("Teste rápido concluído com dados artificiais. Nenhum teste real foi avaliado.")
        return

    required_runs = {
        (architecture, strategy)
        for architecture in ARCHITECTURES
        for strategy in STRATEGIES
    }
    completed_runs = {
        (row["architecture"], row["strategy"]) for row in merged_summaries
    }
    if not required_runs.issubset(completed_runs):
        print(
            "Esta execução foi salva. O teste final fica para depois dos quatro "
            "experimentos, para escolher pela validação sem consultar o teste."
        )
        return

    # a melhor configuração de cada arquitetura é escolhida pela validação
    best_by_architecture = {}
    for result in merged_summaries:
        current = best_by_architecture.get(result["architecture"])
        if current is None or result["best_val_accuracy"] > current["best_val_accuracy"]:
            best_by_architecture[result["architecture"]] = result

    test_rows = []
    class_names = loaders[2].dataset.classes
    for architecture, result in best_by_architecture.items():
        model = build_model(
            architecture,
            result["strategy"],
            num_classes=config["model"]["num_classes"],
            pretrained=False,
        ).to(device)
        checkpoint = torch.load(PROJECT_ROOT / result["checkpoint"], map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_accuracy, matrix = _evaluate_test(model, loaders[2], device)
        matrix_path = output_dir / f"{architecture}_confusion_matrix.csv"
        _write_csv(
            matrix_path,
            [
                {"classe_real": class_names[index], **dict(zip(class_names, row.tolist()))}
                for index, row in enumerate(matrix)
            ],
            ["classe_real", *class_names],
        )
        test_rows.append(
            {
                "architecture": architecture,
                "strategy": result["strategy"],
                "best_val_accuracy": result["best_val_accuracy"],
                "test_accuracy": test_accuracy,
                "checkpoint": result["checkpoint"],
                "confusion_matrix": matrix_path.relative_to(PROJECT_ROOT).as_posix(),
            }
        )

    _write_csv(
        output_dir / "final_test_results.csv",
        test_rows,
        [
            "architecture",
            "strategy",
            "best_val_accuracy",
            "test_accuracy",
            "checkpoint",
            "confusion_matrix",
        ],
    )
    print("Resultados finais no teste:")
    for row in test_rows:
        print(
            f"{row['architecture']} ({row['strategy']}): "
            f"acurácia={row['test_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
