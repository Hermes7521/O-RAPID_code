#!/usr/bin/env python3
"""
Draw the spectra-based paper figures, one pair per model group (B and C):

- outputs/spectra_auc_distribution_stats_<G>.png
    from sheet all_spectra_aucs_<G> of source_data/source_data.xlsx
    (per-trial spectra-level AUCs; one row per trial, one column per model)
- outputs/spectra_median_roc_curves_with_highlighted_<G>.png
    from sheet roc_<model> of source_data/source_data.xlsx (trial_id, fpr,
    tpr of every trial; drawn as thin light lines) and sheet spec_<model> of
    source_data/predictions.xlsx (the median trial's predictions; drawn as a
    thick line)
"""

import logging
import math
import pathlib
import statistics

import click
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
SOURCE_DATA_DIR = SCRIPT_DIR / "source_data"
OUTPUT_DIR = SCRIPT_DIR / "outputs"
SPECTRA_PREFIX = "spec_"
SOURCE_DATA_XLSX = SOURCE_DATA_DIR / "source_data.xlsx"
PREDICTIONS_XLSX = SOURCE_DATA_DIR / "predictions.xlsx"
GROUPS = ("B", "C")
ROC_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


class MedianConfidenceIntervalCalculator:
    """Calculates the median and its confidence interval for a series."""

    def __init__(self, confidence: float = 0.95):
        if not 0 < confidence < 1:
            raise ValueError("Confidence level must be between 0 and 1.")
        self.confidence = confidence
        self.factor = statistics.NormalDist().inv_cdf((1 + confidence) / 2)

    def get_factor(self, data: pd.Series) -> float:
        """Calculates the factor for confidence interval width."""
        n = len(data)
        if n == 0:
            return 0.0
        return 0.5 * self.factor / math.sqrt(n)

    def lower_bound(self, data: pd.Series) -> float:
        """Calculates the lower bound of the median confidence interval."""
        data = pd.Series(data)
        if data.empty:
            return float("nan")
        return data.quantile(q=max(0.0, 0.5 - self.get_factor(data)))

    def upper_bound(self, data: pd.Series) -> float:
        """Calculates the upper bound of the median confidence interval."""
        data = pd.Series(data)
        if data.empty:
            return float("nan")
        return data.quantile(q=min(1.0, 0.5 + self.get_factor(data)))


def save_spectra_auc_distribution(
    aucs: pd.DataFrame,
    calculator: MedianConfidenceIntervalCalculator,
    output_path: pathlib.Path,
):
    """Plots the median spectra-level AUC with its confidence interval per model."""
    stats_df = pd.DataFrame(
        {
            "Lower": aucs.apply(calculator.lower_bound),
            "Median": aucs.median(),
            "Upper": aucs.apply(calculator.upper_bound),
        }
    ).T
    logger.info("Spectra AUC Distribution Statistics:\n%s", stats_df.to_string())

    plt.figure(figsize=(10, 6))
    ax = sns.pointplot(
        data=aucs,
        errorbar=lambda x: (
            calculator.lower_bound(x),
            calculator.upper_bound(x),
        ),
        estimator=statistics.median,
        color="red",
        linestyle="none",
        capsize=0.2,
    )
    sns.stripplot(data=aucs, alpha=0.5, color="grey", size=3, ax=ax)
    ax.set_title(
        "Spectra-based AUC Distribution per Experiment (Median with Confidence Interval)"
    )
    ax.set_ylabel("AUC")
    ax.set_xlabel("Experiment")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info(f"AUC distribution plot saved to {output_path}")


def plot_roc_curves_with_median(
    models: list[str],
    predictions: dict[str, pd.DataFrame],
    roc_sheets: dict[str, pd.DataFrame],
    output_path: pathlib.Path,
):
    """Plots the spectra-level ROC curves of all trials per model, with the
    median trial highlighted.

    Every trial in sheet roc_<model> of source_data.xlsx is drawn as a thin light line,
    except the median trial (the one whose curve equals the ROC curve of
    sheet spec_<model> of predictions.xlsx), which is drawn as a thick line.
    """
    plt.figure(figsize=(10, 10))
    ax = plt.gca()

    for i, model in enumerate(models):
        color = ROC_COLORS[i % len(ROC_COLORS)]
        sheet = f"{SPECTRA_PREFIX}{model}"
        if sheet not in predictions:
            logger.warning(f"Median trial sheet not found, skipping: {sheet}")
            continue
        df = predictions[sheet]
        auc = roc_auc_score(y_true=df["label"], y_score=df["pred"])
        fpr, tpr, _ = roc_curve(df["label"], df["pred"])

        curves_sheet = f"roc_{model}"
        if curves_sheet in roc_sheets:
            curves = roc_sheets[curves_sheet]
            n_other = 0
            for trial_id, trial in curves.groupby("trial_id"):
                is_median = (
                    len(trial) == len(fpr)
                    and np.allclose(trial["fpr"], fpr)
                    and np.allclose(trial["tpr"], tpr)
                )
                if is_median:
                    continue
                ax.plot(trial["fpr"], trial["tpr"], color=color, alpha=0.2, linewidth=1)
                n_other += 1
            logger.info(f"Plotted {n_other} other trials for '{model}' from sheet {curves_sheet}")
        else:
            logger.warning(f"All-trials ROC sheet not found, median only: {curves_sheet}")

        ax.plot(
            fpr,
            tpr,
            color=color,
            alpha=1.0,
            linewidth=2.5,
            label=f"{model} (Median AUC={auc:.3f})",
        )
        logger.info(f"Plotted median ROC for '{model}' (AUC: {auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Chance")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(
        "ROC Curves (all trials, median highlighted)", fontsize=14, fontweight="bold"
    )
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"ROC curves plot saved to {output_path}")


@click.command()
@click.option(
    "--confidence",
    type=click.FloatRange(0, 1, clamp=False),
    default=0.95,
    show_default=True,
    help="Confidence level for median confidence intervals.",
)
def main(confidence: float):
    """Draws the spectra AUC distribution and median ROC plots for groups B and C."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    calculator = MedianConfidenceIntervalCalculator(confidence=confidence)

    sheets = pd.read_excel(SOURCE_DATA_XLSX, sheet_name=None)
    roc_sheets = {name: df for name, df in sheets.items() if name.startswith("roc_")}
    predictions = pd.read_excel(PREDICTIONS_XLSX, sheet_name=None)

    for group in GROUPS:
        aucs_sheet = f"all_spectra_aucs_{group}"
        aucs = sheets[aucs_sheet].set_index("trial")
        logger.info(
            f"Group {group}: {len(aucs)} trials x {len(aucs.columns)} models "
            f"from {SOURCE_DATA_XLSX.name} [{aucs_sheet}]"
        )
        save_spectra_auc_distribution(
            aucs,
            calculator,
            OUTPUT_DIR / f"spectra_auc_distribution_stats_{group}.png",
        )
        plot_roc_curves_with_median(
            list(aucs.columns),
            predictions,
            roc_sheets,
            OUTPUT_DIR / f"spectra_median_roc_curves_with_highlighted_{group}.png",
        )


if __name__ == "__main__":
    main()
