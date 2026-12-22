"""Train every feature-set / split combination and write a comparison table.

Shows how much of the headline score depends on (a) post-transaction balances
and (b) mixing past and future in the train/test split.

Run (uses data/paysim.csv; on the full 6.3M rows expect a few minutes per run):
    python scripts/compare_feature_sets.py

Writes reports/feature_set_comparison.csv and .md. The last run uses the
configured defaults (pre_auth + time), so that is the model left on disk.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fraud_platform.config import CONFIG
from fraud_platform.training.train import train

DEFAULT = (
    CONFIG.get_path("features.feature_set", "pre_auth"),
    CONFIG.get_path("data.split", "time"),
)
RUNS = [("full", "random"), ("full", "time"), ("pre_auth", "random"), DEFAULT]
RUNS = [r for r in RUNS if r != DEFAULT] + [DEFAULT]


def main() -> None:
    rows = []
    for feature_set, split in RUNS:
        meta = train(feature_set=feature_set, split=split)
        m = meta["metrics"]
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        rows.append(
            {
                "feature_set": feature_set,
                "split": split,
                "pr_auc": round(m["pr_auc"], 4),
                "roc_auc": round(m["roc_auc"], 4),
                "precision": round(m["precision_fraud"], 4),
                "recall": round(m["recall_fraud"], 4),
                "frauds_caught": f"{tp} of {tp + fn}",
                "false_positives": fp,
            }
        )
    table = pd.DataFrame(rows)
    out = Path("reports")
    out.mkdir(exist_ok=True)
    table.to_csv(out / "feature_set_comparison.csv", index=False)
    header = "| " + " | ".join(table.columns) + " |"
    rule = "|" + "---|" * len(table.columns)
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in table.values]
    (out / "feature_set_comparison.md").write_text(
        "\n".join([header, rule, *body]) + "\n", encoding="utf-8"
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
