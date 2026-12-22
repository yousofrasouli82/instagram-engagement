"""Check how much the regression depends on contemporaneous activity."""

import argparse

import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from synthetic import COLUMNS
from xgboost import XGBRegressor


def compare(frame):
    target = "user_engagement_score"
    lifestyle = ["age", "sleep_hours_per_night", "exercise_hours_per_week"]
    activity = [c for c in COLUMNS if c not in lifestyle + [target]]
    train, test = train_test_split(frame, test_size=0.2, random_state=42)
    for label, cols in [
        ("All", list(frame.drop(columns=target))),
        ("Activity", activity),
        ("Lifestyle", lifestyle),
    ]:
        model = XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            tree_method="hist",
            random_state=42,
            n_jobs=3,
        )
        model.fit(train[cols], train[target])
        pred = model.predict(test[cols])
        print(
            f"{label:<12} RMSE {root_mean_squared_error(test[target], pred):.4f}  R2 {r2_score(test[target], pred):.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/clean.csv.gz")
    args = parser.parse_args()
    compare(pd.read_csv(args.input, usecols=COLUMNS, dtype="float32"))
