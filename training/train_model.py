import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "wdbc.csv"
MODEL_DIR = Path(__file__).resolve().parents[1] / "scoring" / "artifacts"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(DATA_PATH)

    y = (df["diagnosis"] == "M").astype(int)
    X = df.drop(columns=["diagnosis"])

    ids = X["id"].copy()
    X = X.drop(columns=["id"])
    feature_cols = list(X.columns)

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, ids, test_size=0.2, random_state=42, stratify=y
    )

    pre = ColumnTransformer([("num", StandardScaler(), feature_cols)])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print(f"Test ROC-AUC: {auc:.4f}")
    print(classification_report(y_test, (proba >= 0.5).astype(int)))

    model_path = MODEL_DIR / "logreg_v1.joblib"
    joblib.dump(pipe, model_path)

    meta = {
        "model_version": "logreg_v1",
        "feature_cols": feature_cols,
        "threshold": 0.5,
        "roc_auc_test": float(auc),
    }
    (MODEL_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved model to: {model_path}")

if __name__ == "__main__":
    main()
