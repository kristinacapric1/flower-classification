"""Analiza rezultata unakrsne validacije i nezavisnog testa.

Funkcije ucitavaju sacuvane izlaze iz artifacts/final_runs (i artifacts/test_evaluation),
racunaju zbirne tabele i crtaju grafikone. Ne zahtevaju ponovno obucavanje modela.
Koriste ih scripts/analyze_results.py i sveska notebooks/02_results_analysis.ipynb.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "artifacts" / "final_runs"
TEST_DIR = PROJECT_ROOT / "artifacts" / "test_evaluation"

CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
CLASS_LABELS = ["Bela rada", "Maslačak", "Ruža", "Suncokret", "Lala"]

CONFIGS = [
    "cnn_3blocks_baseline",
    "cnn_4blocks_strong_aug",
    "resnet18_frozen",
    "resnet18_finetune",
    "mobilenetv2_frozen",
    "mobilenetv2_finetune",
]
CONFIG_IDS = {name: f"CFG-{index}" for index, name in enumerate(CONFIGS, start=1)}
FOLDS = [1, 2, 3, 4, 5]
COLORS = dict(zip(CONFIGS, sns.color_palette("tab10", len(CONFIGS))))


# ------------------------------------------------------------------ ucitavanje

def load_fold_results(runs_dir=RUNS_DIR):
    """Rezultati svih 30 pokretanja (jedan red po konfiguraciji i foldu)."""
    detail = pd.read_csv(Path(runs_dir) / "all_folds_results.csv")
    detail.insert(0, "id", detail["configuration"].map(CONFIG_IDS))
    return detail


def load_histories(runs_dir=RUNS_DIR):
    """Istorija obucavanja po epohama za sve konfiguracije i foldove."""
    frames = []
    for config in CONFIGS:
        for fold in FOLDS:
            history = pd.read_csv(Path(runs_dir) / config / f"fold_{fold}" / "training_history.csv")
            history.insert(0, "fold", fold)
            history.insert(0, "configuration", config)
            frames.append(history)
    return pd.concat(frames, ignore_index=True)


def load_out_of_fold(config, runs_dir=RUNS_DIR):
    """Spojene validacione verovatnoce i oznake pet foldova (out-of-fold)."""
    probabilities, targets = [], []
    for fold in FOLDS:
        fold_dir = Path(runs_dir) / config / f"fold_{fold}"
        probabilities.append(np.load(fold_dir / "validation_probabilities.npy"))
        targets.append(np.load(fold_dir / "validation_targets.npy"))
    return np.concatenate(probabilities), np.concatenate(targets).astype(int)


# ------------------------------------------------------------------ tabele

def summarize_configurations(detail):
    """Srednja vrednost i uzoracka standardna devijacija po konfiguraciji."""
    metrics = [
        "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
        "training_time_seconds", "inference_time_per_image_ms",
        "inference_images_per_second", "model_size_mb",
    ]
    grouped = detail.groupby("configuration", sort=False)[metrics]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    summary = summary.reindex(CONFIGS)
    summary.insert(0, "id", [CONFIG_IDS[c] for c in summary.index])
    summary["total_parameters"] = detail.groupby("configuration")["total_parameters"].first()
    summary["trainable_parameters"] = detail.groupby("configuration")["trainable_parameters"].first()
    summary["rank_macro_f1"] = summary["macro_f1_mean"].rank(ascending=False).astype(int)
    return summary


def training_dynamics(histories, detail):
    """Broj epoha, najbolja epoha, rano zaustavljanje i jaz obucavanje/validacija."""
    rows = []
    for config in CONFIGS:
        part = detail[detail["configuration"] == config]
        gaps_train, gaps_val = [], []
        for fold in FOLDS:
            history = histories[(histories["configuration"] == config) & (histories["fold"] == fold)]
            best_epoch = int(part.loc[part["fold"] == fold, "best_epoch"].iloc[0])
            best = history[history["epoch"] == best_epoch].iloc[0]
            gaps_train.append(best["train_accuracy"])
            gaps_val.append(best["validation_accuracy"])
        rows.append({
            "configuration": config,
            "id": CONFIG_IDS[config],
            "epochs_completed_mean": part["epochs_completed"].mean(),
            "best_epoch_mean": part["best_epoch"].mean(),
            "stopped_early": int((part["epochs_completed"] < 15).sum()),
            "train_accuracy_at_best": np.mean(gaps_train),
            "validation_accuracy_at_best": np.mean(gaps_val),
        })
    table = pd.DataFrame(rows).set_index("configuration")
    table["gap"] = table["train_accuracy_at_best"] - table["validation_accuracy_at_best"]
    return table


def per_class_metrics(targets, predictions):
    """Precision, Recall, F1 i broj primera po klasi, uz makro prosek."""
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=range(len(CLASS_NAMES)), zero_division=0
    )
    table = pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support},
        index=CLASS_NAMES,
    )
    table.loc["macro"] = [precision.mean(), recall.mean(), f1.mean(), support.sum()]
    return table


def per_class_f1_table(runs_dir=RUNS_DIR):
    """F1 po klasama za svaku konfiguraciju (spojene out-of-fold predikcije)."""
    rows = {}
    for config in CONFIGS:
        probabilities, targets = load_out_of_fold(config, runs_dir)
        rows[config] = per_class_metrics(targets, probabilities.argmax(1))["f1"].iloc[:5]
    return pd.DataFrame(rows).T


def roc_pr_table(runs_dir=RUNS_DIR):
    """Makro ROC-AUC, makro AP i AUC po klasama (jedan-protiv-ostalih)."""
    rows = []
    for config in CONFIGS:
        probabilities, targets = load_out_of_fold(config, runs_dir)
        onehot = np.eye(len(CLASS_NAMES))[targets]
        row = {
            "configuration": config,
            "id": CONFIG_IDS[config],
            "macro_auc": roc_auc_score(onehot, probabilities, average="macro"),
            "macro_ap": average_precision_score(onehot, probabilities, average="macro"),
        }
        for index, name in enumerate(CLASS_NAMES):
            row[f"auc_{name}"] = roc_auc_score(onehot[:, index], probabilities[:, index])
            row[f"ap_{name}"] = average_precision_score(onehot[:, index], probabilities[:, index])
        rows.append(row)
    return pd.DataFrame(rows).set_index("configuration")


def paired_test(detail, first, second, metric="macro_f1"):
    """Upareni t-test i Wilcoxon test nad vrednostima po foldovima."""
    a = detail[detail["configuration"] == first].sort_values("fold")[metric].to_numpy()
    b = detail[detail["configuration"] == second].sort_values("fold")[metric].to_numpy()
    t_result = stats.ttest_rel(a, b)
    w_result = stats.wilcoxon(a, b)
    return {
        "first": first,
        "second": second,
        "mean_difference": float((a - b).mean()),
        "std_difference": float((a - b).std(ddof=1)),
        "first_better_folds": int((a > b).sum()),
        "t_statistic": float(t_result.statistic),
        "t_p_value": float(t_result.pvalue),
        "wilcoxon_p_value": float(w_result.pvalue),
    }


# ------------------------------------------------------------------ grafikoni

def _labels(configs):
    return [f"{CONFIG_IDS[c]}\n{c}" for c in configs]


def plot_f1_by_fold(detail):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.boxplot(data=detail, x="configuration", y="macro_f1", order=CONFIGS,
                hue="configuration", palette=COLORS, legend=False, width=0.5, ax=ax)
    sns.stripplot(data=detail, x="configuration", y="macro_f1", order=CONFIGS,
                  color="black", size=5, jitter=0.08, ax=ax)
    ax.set_xticks(range(len(CONFIGS)), _labels(CONFIGS), fontsize=8)
    ax.set_xlabel("")
    ax.set_ylabel("Validacioni Macro-F1")
    ax.set_title("Macro-F1 po foldovima (tačke = pojedinačni foldovi)")
    fig.tight_layout()
    return fig


def plot_learning_curves(histories, metric_pairs=(("train_loss", "validation_loss"),)):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    train_key, val_key = metric_pairs[0]
    for ax, config in zip(axes.flat, CONFIGS):
        part = histories[histories["configuration"] == config]
        for fold in FOLDS:
            fold_part = part[part["fold"] == fold]
            ax.plot(fold_part["epoch"], fold_part[train_key], color="#1f77b4", alpha=0.25, linewidth=1)
            ax.plot(fold_part["epoch"], fold_part[val_key], color="#d62728", alpha=0.25, linewidth=1)
        mean = part.groupby("epoch")[[train_key, val_key]].mean()
        ax.plot(mean.index, mean[train_key], color="#1f77b4", linewidth=2.2, label="obučavanje (prosek)")
        ax.plot(mean.index, mean[val_key], color="#d62728", linewidth=2.2, label="validacija (prosek)")
        ax.set_title(f"{CONFIG_IDS[config]} {config}", fontsize=10)
        ax.set_xlabel("Epoha")
        ax.set_ylabel("Gubitak (cross-entropy)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Krive učenja: gubitak po epohama (tanke linije = foldovi)", y=1.0)
    fig.tight_layout()
    return fig


def plot_validation_f1_curves(histories):
    fig, ax = plt.subplots(figsize=(9, 5))
    for config in CONFIGS:
        mean = histories[histories["configuration"] == config].groupby("epoch")["validation_macro_f1"].mean()
        ax.plot(mean.index, mean.values, marker="o", markersize=3, color=COLORS[config],
                label=f"{CONFIG_IDS[config]} {config}")
    ax.set_xlabel("Epoha")
    ax.set_ylabel("Validacioni Macro-F1 (prosek foldova)")
    ax.set_title("Validacioni Macro-F1 po epohama")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_confusion_grid(runs_dir=RUNS_DIR):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, config in zip(axes.flat, CONFIGS):
        probabilities, targets = load_out_of_fold(config, runs_dir)
        _draw_confusion(ax, targets, probabilities.argmax(1), f"{CONFIG_IDS[config]} {config}")
    fig.suptitle("Matrice konfuzije (zbir 5 validacionih foldova, n = 3.116)", y=1.0)
    fig.tight_layout()
    return fig


def _draw_confusion(ax, targets, predictions, title):
    matrix = confusion_matrix(targets, predictions, labels=range(len(CLASS_NAMES)))
    percent = 100 * matrix / matrix.sum(axis=1, keepdims=True)
    annotations = np.array([[f"{matrix[i, j]}\n{percent[i, j]:.1f}%" for j in range(5)] for i in range(5)])
    sns.heatmap(percent, annot=annotations, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False,
                xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS, ax=ax, annot_kws={"fontsize": 8})
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Predviđena klasa")
    ax.set_ylabel("Stvarna klasa")


def plot_confusion_single(targets, predictions, title):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _draw_confusion(ax, targets, predictions, title)
    fig.tight_layout()
    return fig


def plot_per_class_f1(f1_table):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(CLASS_NAMES))
    width = 0.13
    for index, config in enumerate(CONFIGS):
        ax.bar(x + (index - 2.5) * width, f1_table.loc[config], width=width,
               color=COLORS[config], label=f"{CONFIG_IDS[config]} {config}")
    ax.set_xticks(x, CLASS_LABELS)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("F1-score")
    ax.set_title("F1-score po klasama i konfiguracijama (out-of-fold)")
    ax.legend(fontsize=7, ncol=3, loc="lower right")
    fig.tight_layout()
    return fig


def plot_roc_pr_all(runs_dir=RUNS_DIR):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    grid = np.linspace(0, 1, 501)
    for config in CONFIGS:
        probabilities, targets = load_out_of_fold(config, runs_dir)
        onehot = np.eye(len(CLASS_NAMES))[targets]
        tprs = []
        for index in range(len(CLASS_NAMES)):
            fpr, tpr, _ = roc_curve(onehot[:, index], probabilities[:, index])
            tprs.append(np.interp(grid, fpr, tpr))
        mean_tpr = np.mean(tprs, axis=0)
        axes[0].plot(grid, mean_tpr, color=COLORS[config],
                     label=f"{CONFIG_IDS[config]} (AUC {auc(grid, mean_tpr):.3f})")
        precision, recall, _ = precision_recall_curve(onehot.ravel(), probabilities.ravel())
        ap = average_precision_score(onehot, probabilities, average="micro")
        axes[1].plot(recall, precision, color=COLORS[config], label=f"{CONFIG_IDS[config]} (AP {ap:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC kriva (makro prosek, jedan-protiv-ostalih)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision–Recall kriva (mikro prosek)")
    for ax in axes:
        ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "lower left")
    fig.tight_layout()
    return fig


def plot_roc_pr_per_class(probabilities, targets, title):
    onehot = np.eye(len(CLASS_NAMES))[targets]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for index, label in enumerate(CLASS_LABELS):
        fpr, tpr, _ = roc_curve(onehot[:, index], probabilities[:, index])
        axes[0].plot(fpr, tpr, label=f"{label} (AUC {auc(fpr, tpr):.3f})")
        precision, recall, _ = precision_recall_curve(onehot[:, index], probabilities[:, index])
        ap = average_precision_score(onehot[:, index], probabilities[:, index])
        axes[1].plot(recall, precision, label=f"{label} (AP {ap:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC po klasama")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision–Recall po klasama")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return fig


def plot_resources(summary):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    items = [
        ("training_time_seconds", "Vreme obučavanja po foldu (s)"),
        ("inference_time_per_image_ms", "Inferencija po fotografiji (ms, CPU)"),
        ("model_size_mb", "Veličina modela (MB)"),
    ]
    labels = [CONFIG_IDS[c] for c in CONFIGS]
    for ax, (key, title) in zip(axes, items):
        error = summary[f"{key}_std"] if key != "model_size_mb" else None
        ax.bar(labels, summary[f"{key}_mean"], yerr=error, capsize=4,
               color=[COLORS[c] for c in CONFIGS])
        ax.set_title(title)
        top = summary[f"{key}_mean"] + (error.fillna(0) if error is not None else 0)
        for i, (value, y) in enumerate(zip(summary[f"{key}_mean"], top)):
            ax.text(i, y * 1.02, f"{value:.1f}" if value < 100 else f"{value:.0f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, top.max() * 1.15)
    fig.tight_layout()
    return fig


def plot_tradeoff(summary):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for config in CONFIGS:
        row = summary.loc[config]
        ax.scatter(row["inference_time_per_image_ms_mean"], row["macro_f1_mean"],
                   s=80 + 25 * row["model_size_mb_mean"], color=COLORS[config], alpha=0.7,
                   edgecolor="black")
        ax.annotate(f"{CONFIG_IDS[config]}\n{row['model_size_mb_mean']:.1f} MB",
                    (row["inference_time_per_image_ms_mean"], row["macro_f1_mean"]),
                    textcoords="offset points", xytext=(12, -4), fontsize=8)
    x_values = summary["inference_time_per_image_ms_mean"]
    ax.set_xlim(x_values.min() - 0.4, x_values.max() + 0.9)
    ax.set_xlabel("Vreme inferencije po fotografiji (ms, CPU)")
    ax.set_ylabel("Prosečan Macro-F1 (5 foldova)")
    ax.set_title("Uspešnost i brzina (površina kruga ~ veličina modela)")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ test skup

def load_test_results(test_dir=TEST_DIR):
    """Rezultati scripts/evaluate_test.py (ako je pokrenuta), inace None."""
    path = Path(test_dir) / "test_results_by_fold.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_test_probabilities(config, fold, test_dir=TEST_DIR):
    run_dir = Path(test_dir) / config / f"fold_{fold}"
    return np.load(run_dir / "test_probabilities.npy"), np.load(run_dir / "test_targets.npy").astype(int)


def load_test_ensemble(config, test_dir=TEST_DIR):
    """Usrednjene verovatnoce pet fold-modela (soft voting) na test skupu."""
    probabilities = []
    for fold in FOLDS:
        fold_probabilities, targets = load_test_probabilities(config, fold, test_dir)
        probabilities.append(fold_probabilities)
    return np.mean(probabilities, axis=0), targets


# ------------------------------------------------------------------ pretraga hiperparametara

HPARAM_DIR = PROJECT_ROOT / "artifacts" / "hparam_search"
HPARAM_BASE = "resnet18_finetune"
HPARAM_RUNS = {
    "resnet18_finetune_lr3e-5": (3e-5, HPARAM_DIR),
    HPARAM_BASE: (1e-4, RUNS_DIR),
    "resnet18_finetune_lr3e-4": (3e-4, HPARAM_DIR),
}


def hparam_search_available():
    return all(
        (directory / name / f"fold_{fold}" / "summary.json").exists()
        for name, (_, directory) in HPARAM_RUNS.items()
        for fold in FOLDS
    )


def hparam_search_results():
    """Rezultati pretrage stope ucenja: po foldu, zbirno i upareni testovi."""
    import json

    rows = []
    for name, (learning_rate, directory) in HPARAM_RUNS.items():
        for fold in FOLDS:
            path = directory / name / f"fold_{fold}" / "summary.json"
            summary = json.loads(path.read_text(encoding="utf-8"))
            rows.append({
                "configuration": name,
                "learning_rate": learning_rate,
                "fold": fold,
                "best_epoch": summary["best_epoch"],
                "epochs_completed": summary["epochs_completed"],
                "accuracy": summary["validation_metrics"]["accuracy"],
                "macro_f1": summary["validation_metrics"]["macro_f1"],
                "training_time_seconds": summary["training_time_seconds"],
                "peak_ram_mb": summary.get("peak_ram_mb"),
                "mean_cpu_percent": summary.get("mean_cpu_percent"),
            })
    by_fold = pd.DataFrame(rows)

    grouped = by_fold.groupby("configuration", sort=False)
    summary = grouped[["learning_rate"]].first().join(
        grouped[["accuracy", "macro_f1", "best_epoch", "epochs_completed",
                 "training_time_seconds", "peak_ram_mb", "mean_cpu_percent"]].mean().add_suffix("_mean")
    ).join(grouped[["accuracy", "macro_f1"]].std(ddof=1).add_suffix("_std"))
    summary = summary.reindex(list(HPARAM_RUNS))

    tests = []
    base = by_fold[by_fold["configuration"] == HPARAM_BASE].sort_values("fold")["macro_f1"].to_numpy()
    for name in HPARAM_RUNS:
        if name == HPARAM_BASE:
            continue
        other = by_fold[by_fold["configuration"] == name].sort_values("fold")["macro_f1"].to_numpy()
        result = stats.ttest_rel(other, base)
        tests.append({
            "configuration": name,
            "compared_to": HPARAM_BASE,
            "mean_difference": float((other - base).mean()),
            "better_folds": int((other > base).sum()),
            "t_statistic": float(result.statistic),
            "p_value": float(result.pvalue),
        })

    return by_fold, summary, pd.DataFrame(tests)


def plot_hparam_search(by_fold):
    histories = []
    for name, (learning_rate, directory) in HPARAM_RUNS.items():
        for fold in FOLDS:
            history = pd.read_csv(directory / name / f"fold_{fold}" / "training_history.csv")
            history["learning_rate"] = learning_rate
            history["fold"] = fold
            histories.append(history)
    histories = pd.concat(histories, ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    rates = sorted(by_fold["learning_rate"].unique())
    labels = [f"{rate:.0e}" for rate in rates]
    means = [by_fold.loc[by_fold["learning_rate"] == rate, "macro_f1"].mean() for rate in rates]
    stds = [by_fold.loc[by_fold["learning_rate"] == rate, "macro_f1"].std(ddof=1) for rate in rates]

    for fold in FOLDS:
        values = [by_fold.loc[(by_fold["learning_rate"] == rate) & (by_fold["fold"] == fold), "macro_f1"].iloc[0]
                  for rate in rates]
        axes[0].plot(range(len(rates)), values, color="gray", alpha=0.4, marker="o", markersize=4)
    axes[0].errorbar(range(len(rates)), means, yerr=stds, color="#d62728", marker="s",
                     markersize=8, linewidth=2.5, capsize=6, label="prosek ± std")
    axes[0].set_xticks(range(len(rates)), labels)
    axes[0].set_xlabel("Početna stopa učenja (AdamW)")
    axes[0].set_ylabel("Validacioni Macro-F1")
    axes[0].set_title("Pretraga stope učenja — ResNet18 fine-tune (sive linije = foldovi)")
    axes[0].legend()

    palette = sns.color_palette("viridis", len(rates))
    for color, rate, label in zip(palette, rates, labels):
        mean = histories[histories["learning_rate"] == rate].groupby("epoch")["validation_macro_f1"].mean()
        axes[1].plot(mean.index, mean.values, marker="o", markersize=3, color=color, label=f"lr = {label}")
    axes[1].set_xlabel("Epoha")
    axes[1].set_ylabel("Validacioni Macro-F1 (prosek foldova)")
    axes[1].set_title("Tok obučavanja za različite stope učenja")
    axes[1].legend()

    fig.tight_layout()
    return fig
