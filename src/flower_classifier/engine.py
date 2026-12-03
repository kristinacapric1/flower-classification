import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import mlflow
import psutil

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

from flower_classifier.configs import get_experiment
from flower_classifier.models import (
    build_model,
    count_parameters,
    get_model_size_mb
)
from flower_classifier.data import (
    load_manifest,
    create_dataloader,
    CLASS_NAMES
)
from flower_classifier.utils import (
    set_seed,
    get_environment_info
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEVICE = torch.device("cpu")




def freeze_batchnorm_statistics(model):
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not any(
                parameter.requires_grad
                for parameter in module.parameters()
            ):
                module.eval()


def calculate_metrics(targets, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets,
        predictions,
        labels=list(range(len(CLASS_NAMES))),
        average="macro",
        zero_division=0
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            targets,
            predictions,
            labels=list(range(len(CLASS_NAMES))),
            average="weighted",
            zero_division=0
        )
    )

    return {
        "accuracy": accuracy_score(targets, predictions),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1
    }


def evaluate_model(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    all_targets = []
    all_predictions = []
    all_probabilities = []

    inference_batches = []
    batches_for_inference = 7

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(loader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)

            all_targets.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

            if batch_index < batches_for_inference:
                inference_batches.append(images)

    total_images = len(loader.dataset)

    if len(inference_batches) < 3:
        raise ValueError(
            "Validacioni skup nema dovoljno batch-eva za merenje inferencije."
        )

    # Prva dva batch-a sluze za zagrevanje modela.
    with torch.no_grad():
        for images in inference_batches[:2]:
            _ = model(images)

        measured_batches = inference_batches[2:]
        measured_images = sum(images.size(0) for images in measured_batches)

        inference_start = time.perf_counter()

        for images in measured_batches:
            _ = model(images)

        inference_time = time.perf_counter() - inference_start

    average_loss = total_loss / total_images
    metrics = calculate_metrics(all_targets, all_predictions)

    inference_time_per_image = inference_time / measured_images
    images_per_second = measured_images / inference_time

    return {
        "loss": average_loss,
        "metrics": metrics,
        "targets": np.array(all_targets),
        "predictions": np.array(all_predictions),
        "probabilities": np.array(all_probabilities),
        "inference_time_seconds": inference_time,
        "inference_time_per_image_ms": inference_time_per_image * 1000,
        "inference_images_per_second": images_per_second,
        "inference_measured_images": measured_images
    }


def train_one_fold(
    config_name,
    fold,
    epochs_override=None,
    batch_size_override=None,
    early_stopping_patience=4,
    early_stopping_min_delta=0.001,
    output_folder="final_runs"
):
    set_seed(42 + fold)

    config = get_experiment(config_name)

    epochs = epochs_override or config.epochs
    batch_size = batch_size_override or config.batch_size

    development_path = (
        PROJECT_ROOT
        / "artifacts"
        / "experiment_data"
        / "development_folds.csv"
    )

    development = load_manifest(development_path)
    development["fold"] = development["fold"].astype(int)

    train_df = development[
        development["fold"] != fold
    ].copy()

    validation_df = development[
        development["fold"] == fold
    ].copy()

    if train_df.empty or validation_df.empty:
        raise ValueError("Trening ili validacioni skup je prazan.")

    train_loader = create_dataloader(
        train_df,
        batch_size=batch_size,
        image_size=config.image_size,
        training=True,
        strong_augmentation=config.strong_augmentation,
        num_workers=0
    )

    validation_loader = create_dataloader(
        validation_df,
        batch_size=batch_size,
        image_size=config.image_size,
        training=False,
        num_workers=0
    )

    model = build_model(config).to(DEVICE)

    optimizer = torch.optim.AdamW(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters()
        ),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    criterion = nn.CrossEntropyLoss()

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    output_dir = (
        PROJECT_ROOT
        / "artifacts"
        / output_folder
        / config_name
        / f"fold_{fold}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    best_macro_f1 = -1.0
    best_accuracy = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    parameter_info = count_parameters(model)
    model_size = get_model_size_mb(model)

    run_name = f"{config_name}_fold_{fold}"

    mlflow.set_tracking_uri(
        (PROJECT_ROOT / "mlruns").as_uri()
    )
    mlflow.set_experiment("Flower_Classification")

    print("\n" + "=" * 65)
    print(f"EKSPERIMENT: {run_name}")
    print("=" * 65)
    print("Uređaj:", DEVICE)
    print("Trening fotografija:", len(train_df))
    print("Validacione fotografije:", len(validation_df))
    print("Broj epoha:", epochs)
    print("Veličina modela (MB):", round(model_size, 3))

    # Pracenje upotrebljenih resursa procesa (RAM i CPU).
    process = psutil.Process()
    process.cpu_percent(None)
    peak_ram_mb = 0.0
    cpu_samples = []

    training_start = time.perf_counter()

    with mlflow.start_run(run_name=run_name):

        mlflow.log_params({
            "configuration": config_name,
            "architecture": config.architecture,
            "fold": fold,
            "epochs": epochs,
            "early_stopping_patience": early_stopping_patience,
            "early_stopping_min_delta": early_stopping_min_delta,
            "batch_size": batch_size,
            "image_size": config.image_size,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "optimizer": config.optimizer,
            "pretrained": config.pretrained,
            "freeze_backbone": config.freeze_backbone,
            "strong_augmentation": config.strong_augmentation,
            "train_samples": len(train_df),
            "validation_samples": len(validation_df),
            "seed": 42 + fold,
            "device": str(DEVICE)
        })

        # Evidentiranje okruzenja: verzije biblioteka, OS, hardver i Git commit.
        environment = get_environment_info()
        mlflow.log_dict(environment, "environment.json")
        mlflow.set_tags({
            "python_version": environment["python_version"],
            "platform": environment["platform"],
            "git_commit": environment["git_commit"] or "unknown",
            **{
                f"version.{name}": version
                for name, version in environment["packages"].items()
                if version
            }
        })

        mlflow.log_metrics({
            "total_parameters": parameter_info["total_parameters"],
            "trainable_parameters": parameter_info["trainable_parameters"],
            "model_size_mb": model_size
        })

        for epoch in range(1, epochs + 1):

            epoch_start = time.perf_counter()

            model.train()
            freeze_batchnorm_statistics(model)

            running_loss = 0.0
            correct = 0
            total = 0

            for images, labels in train_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad(set_to_none=True)

                outputs = model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                running_loss += loss.item() * labels.size(0)

                predictions = outputs.argmax(dim=1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)

            train_loss = running_loss / total
            train_accuracy = correct / total

            validation = evaluate_model(
                model,
                validation_loader,
                criterion
            )

            scheduler.step(validation["loss"])

            epoch_time = time.perf_counter() - epoch_start

            memory = process.memory_info()
            # Na Windows-u peak_wset je najveca zauzeta RAM memorija procesa.
            ram_mb = getattr(memory, "peak_wset", memory.rss) / (1024 ** 2)
            peak_ram_mb = max(peak_ram_mb, ram_mb)
            cpu_percent = process.cpu_percent(None)
            cpu_samples.append(cpu_percent)

            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": validation["loss"],
                "validation_accuracy": validation["metrics"]["accuracy"],
                "validation_macro_f1": validation["metrics"]["macro_f1"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_time_seconds": epoch_time,
                "process_ram_mb": ram_mb,
                "process_cpu_percent": cpu_percent
            }

            history.append(record)

            mlflow.log_metrics(
                {
                    key: value
                    for key, value in record.items()
                    if key != "epoch"
                },
                step=epoch
            )

            print(
                f"Epoh {epoch:02d}/{epochs} | "
                f"Train loss: {train_loss:.4f} | "
                f"Train acc: {train_accuracy:.4f} | "
                f"Val loss: {validation['loss']:.4f} | "
                f"Val acc: {validation['metrics']['accuracy']:.4f} | "
                f"Val F1: {validation['metrics']['macro_f1']:.4f}"
            )

            current_accuracy = validation["metrics"]["accuracy"]
            current_macro_f1 = validation["metrics"]["macro_f1"]

            # Macro F1 je primarni kriterijum, a Accuracy sekundarni.
            significant_improvement = (
                best_epoch == 0
                or current_macro_f1 > best_macro_f1 + early_stopping_min_delta
            )
            checkpoint_improvement = (
                best_epoch == 0
                or current_macro_f1 > best_macro_f1
                or (
                    current_macro_f1 == best_macro_f1
                    and current_accuracy > best_accuracy
                )
            )

            if checkpoint_improvement:
                best_macro_f1 = current_macro_f1
                best_accuracy = current_accuracy
                best_epoch = epoch

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "configuration": config_name,
                        "fold": fold,
                        "epoch": epoch,
                        "class_names": CLASS_NAMES,
                        "validation_metrics": validation["metrics"]
                    },
                    output_dir / "best_model.pth"
                )

            if significant_improvement:
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= early_stopping_patience:
                print(
                    f"Early stopping: Macro F1 nije poboljsan za najmanje "
                    f"{early_stopping_min_delta:.4f} tokom "
                    f"{early_stopping_patience} uzastopnih epoha."
                )
                break

        total_training_time = time.perf_counter() - training_start

        history_df = pd.DataFrame(history)
        history_df.to_csv(
            output_dir / "training_history.csv",
            index=False
        )

        model.load_state_dict(
            torch.load(
                output_dir / "best_model.pth",
                map_location=DEVICE,
                weights_only=False
            )["model_state_dict"]
        )

        best_validation = evaluate_model(
            model,
            validation_loader,
            criterion
        )

        cm = confusion_matrix(
            best_validation["targets"],
            best_validation["predictions"],
            labels=list(range(len(CLASS_NAMES)))
        )

        cm_df = pd.DataFrame(
            cm,
            index=CLASS_NAMES,
            columns=CLASS_NAMES
        )

        cm_df.index.name = "actual_class"
        cm_df.to_csv(output_dir / "confusion_matrix.csv")

        report = classification_report(
            best_validation["targets"],
            best_validation["predictions"],
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0
        )

        with open(
            output_dir / "classification_report.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(report, file, indent=4, ensure_ascii=False)

        np.save(
            output_dir / "validation_probabilities.npy",
            best_validation["probabilities"]
        )

        np.save(
            output_dir / "validation_targets.npy",
            best_validation["targets"]
        )

        summary = {
            "configuration": config_name,
            "fold": fold,
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "early_stopping_patience": early_stopping_patience,
            "early_stopping_min_delta": early_stopping_min_delta,
            "best_validation_accuracy": best_validation["metrics"]["accuracy"],
            "best_validation_macro_f1": best_validation["metrics"]["macro_f1"],
            "training_time_seconds": total_training_time,
            "inference_time_seconds": best_validation["inference_time_seconds"],
            "inference_time_per_image_ms": best_validation["inference_time_per_image_ms"],
            "inference_images_per_second": best_validation["inference_images_per_second"],
            "inference_measured_images": best_validation["inference_measured_images"],
            "model_size_mb": model_size,
            "peak_ram_mb": peak_ram_mb,
            "mean_cpu_percent": float(np.mean(cpu_samples)),
            "cpu_logical_cores": psutil.cpu_count(),
            "total_parameters": parameter_info["total_parameters"],
            "trainable_parameters": parameter_info["trainable_parameters"],
            "validation_metrics": best_validation["metrics"]
        }

        with open(
            output_dir / "summary.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(summary, file, indent=4, ensure_ascii=False)

        mlflow.log_metrics({
            f"best_{key}": value
            for key, value in best_validation["metrics"].items()
        })

        mlflow.log_metrics({
            "best_epoch": best_epoch,
            "training_time_seconds": total_training_time,
            "inference_time_seconds": best_validation["inference_time_seconds"],
            "inference_time_per_image_ms": best_validation["inference_time_per_image_ms"],
            "inference_images_per_second": best_validation["inference_images_per_second"],
            "inference_measured_images": best_validation["inference_measured_images"],
            "peak_ram_mb": peak_ram_mb,
            "mean_cpu_percent": float(np.mean(cpu_samples))
        })

        mlflow.log_artifacts(str(output_dir))

    print("\nEKSPERIMENT ZAVRSEN.")
    print("Najbolja epoha:", best_epoch)
    print("Najbolji validation Macro F1:", round(best_macro_f1, 4))
    print("Validaciona tačnost:", round(best_accuracy, 4))
    print("Vreme treniranja:", round(total_training_time, 2), "sekundi")
    print("Rezultati:", output_dir)

    return summary

