"""Blind-file mode: the professor grades exported predictions against the answer key they kept.

    python scripts/score_predictions.py fraudlens_predictions.csv answer_key_seed42.csv

Needs only pandas + scikit-learn; it never talks to the FraudLens server.
"""
import sys

import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

pred = pd.read_csv(sys.argv[1])
key = pd.read_csv(sys.argv[2])
df = key.merge(pred, on="TransactionID", how="left", validate="one_to_one")
missing = df["prob"].isna().sum()
if missing:
    print(f"warning: {missing} rows of the key have no prediction; they are scored as 0")
df["prob"] = df["prob"].fillna(0)
y, p = df["isFraud"], df["prob"]
print(f"rows {len(df):,}  fraud {int(y.sum()):,}  prevalence {y.mean():.4f}")
print(f"PR-AUC  {average_precision_score(y, p):.4f}   (random = prevalence)")
print(f"ROC-AUC {roc_auc_score(y, p):.4f}   (random = 0.5)")
if "decision" in df:
    tn, fp, fn, tp = confusion_matrix(y, df["decision"].eq("flag")).ravel()
    print(f"at the model's threshold: TP {tp}  FP {fp}  FN {fn}  TN {tn}  "
          f"precision {tp / max(tp + fp, 1):.3f}  recall {tp / max(tp + fn, 1):.3f}")
