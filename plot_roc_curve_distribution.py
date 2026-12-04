#!/usr/bin/env python3
"""
Draw the ID-based paper figures:

- outputs/id_auc_distribution.png   from sheet all_id_aucs of
  source_data/source_data.xlsx
  (per-trial ID-level AUCs; one row per trial, one column per model)
- outputs/id_median_roc_curves.png  from sheet id_<model> of
  source_data/predictions.xlsx
  (the median trial's predictions of each model, averaged per ID)
"""

import logging
import math
import pathlib
import statistics

import click
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import RocCurveDisplay, roc_auc_score, roc_curve

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
SOURCE_DATA_DIR = SCRIPT_DIR / "source_data"
OUTPUT_DIR = SCRIPT_DIR / "outputs"
SOURCE_DATA_XLSX = SOURCE_DATA_DIR / "source_data.xlsx"
ID_AUCS_SHEET = "all_id_aucs"
PREDICTIONS_XLSX = SOURCE_DATA_DIR / "predictions.xlsx"
ID_PREFIX = "id_"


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


def compute_group_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Computes the mean prediction and label per ID ('ID' or 'metadata' column)."""
    group_col = "ID" if "ID" in df.columns else "metadata"
    if group_col not in df.columns:
        raise ValueError("Cannot find grouping column ('ID' or 'metadata').")
    return df.groupby(group_col)[["label", "pred"]].mean()


def save_id_auc_distribution(
    aucs: pd.DataFrame,
    calculator: MedianConfidenceIntervalCalculator,
    output_dir: pathlib.Path,
):
    """Plots the median ID-level AUC with its confidence interval per model."""
    stats_df = pd.DataFrame(
        {
            "Lower": aucs.apply(calculator.lower_bound),
            "Median": aucs.median(),
            "Upper": aucs.apply(calculator.upper_bound),
        }
    ).T
    logger.info("ID AUC Distribution Statistics:\n%s", stats_df.to_string())

    plt.figure(figsize=(10, 6))
    ax = sns.pointplot(
        data=aucs,
        errorbar=lambda x: (
            calculator.lower_bound(x),
            calculator.upper_bound(x),
        ),
        estimator=statistics.median,
        color="black",
        linestyle="none",
        capsize=0.2,
    )
    sns.stripplot(data=aucs, alpha=0.5, color="grey", size=3, ax=ax)
    ax.set_title(
        "ID-based AUC Distribution per Experiment (Median with Confidence Interval)"
    )
    ax.set_ylabel("AUC")
    ax.set_xlabel("Experiment")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    output_path = output_dir / "id_auc_distribution.png"
    plt.savefig(output_path)
    plt.close()
    logger.info(f"AUC distribution plot saved to {output_path}")


def save_median_roc_curve(
    models: list[str], predictions: dict[str, pd.DataFrame], output_dir: pathlib.Path
):
    """Plots the ROC curve of each model's median trial (ID-level)."""
    plt.figure(figsize=(8, 8))
    ax = plt.subplot()

    for model in models:
        sheet = f"{ID_PREFIX}{model}"
        if sheet not in predictions:
            logger.warning(f"Median trial sheet not found, skipping: {sheet}")
            continue
        df = compute_group_mean(predictions[sheet])
        auc = roc_auc_score(y_true=df["label"], y_score=df["pred"])
        fpr, tpr, _ = roc_curve(df["label"], df["pred"])
        # No roc_auc passed: sklearn would otherwise append its own 2-decimal AUC.
        RocCurveDisplay(fpr=fpr, tpr=tpr).plot(
            ax=ax, name=f"{model} (AUC = {auc:.3f})"
        )
        logger.info(f"Plotted median ROC for {model} (AUC: {auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_title("Median ROC Curves per Experiment")
    ax.legend()
    plt.tight_layout()
    output_path = output_dir / "id_median_roc_curves.png"
    plt.savefig(output_path)
    plt.close()
    logger.info(f"Median ROC curves plot saved to {output_path}")


@click.command()
@click.option(
    "--confidence",
    type=click.FloatRange(0, 1, clamp=False),
    default=0.95,
    show_default=True,
    help="Confidence level for median confidence intervals.",
)
def main(confidence: float):
    """Draws id_auc_distribution.png and id_median_roc_curves.png into outputs/."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    aucs = pd.read_excel(SOURCE_DATA_XLSX, sheet_name=ID_AUCS_SHEET, index_col=0)
    logger.info(
        f"Loaded {len(aucs)} trials x {len(aucs.columns)} models from {SOURCE_DATA_XLSX.name} [{ID_AUCS_SHEET}]"
    )

    calculator = MedianConfidenceIntervalCalculator(confidence=confidence)
    save_id_auc_distribution(aucs, calculator, OUTPUT_DIR)
    predictions = pd.read_excel(PREDICTIONS_XLSX, sheet_name=None)
    save_median_roc_curve(list(aucs.columns), predictions, OUTPUT_DIR)


if __name__ == "__main__":
    main()
