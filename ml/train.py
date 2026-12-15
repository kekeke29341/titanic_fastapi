"""Fit the survival model and write model.pkl plus preprocessor.pkl."""

from __future__ import annotations

import argparse
import logging
import os
import sys

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings
from app.utils.preprocessing import create_preprocessing_pipeline, feature_engineering

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_data(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.columns = [column.lower() for column in frame.columns]
    logger.info("loaded %s rows from %s", len(frame), path)
    return frame


def evaluate(model, features, target) -> dict[str, float]:
    predicted = model.predict(features)
    probability = model.predict_proba(features)[:, 1]
    scores = {
        "accuracy": accuracy_score(target, predicted),
        "precision": precision_score(target, predicted, zero_division=0),
        "recall": recall_score(target, predicted, zero_division=0),
        "f1": f1_score(target, predicted, zero_division=0),
        "roc_auc": roc_auc_score(target, probability),
    }
    for name, value in scores.items():
        logger.info("%s %.4f", name, value)
    return scores


def train_model(features, target) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective="binary",
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        n_estimators=50,
        verbosity=-1,
    )
    model.fit(features, target)
    return model


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.path.join(root, "data", "sample_titanic.csv"))
    parser.add_argument("--model-dir", default=settings.MODEL_DIR)
    args = parser.parse_args()

    frame = feature_engineering(load_data(args.data))
    if "survived" not in frame.columns:
        raise SystemExit("the CSV needs a survived column")
    target = frame["survived"].astype(int)
    train_frame, test_frame, train_target, test_target = train_test_split(
        frame, target, test_size=0.25, random_state=0, stratify=target
    )

    preprocessor, _names = create_preprocessing_pipeline()
    train_x = preprocessor.fit_transform(train_frame)
    test_x = preprocessor.transform(test_frame)
    model = train_model(train_x, train_target)
    evaluate(model, test_x, test_target)

    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(args.model_dir, "model.pkl"))
    joblib.dump(preprocessor, os.path.join(args.model_dir, "preprocessor.pkl"))
    logger.info("wrote artifacts to %s", args.model_dir)


if __name__ == "__main__":
    main()
