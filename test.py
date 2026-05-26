from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error, r2_score


MODEL_PATH = "xgboost_plant_model.pkl"
DATA_PATH =  "experiments\data_collection_20260515_172633\data.csv"

N_SAMPLES = 5000


def make_features(df, input_columns, state_outputs, n_lags):
    frames = []

    source_columns = input_columns + state_outputs

    for col in source_columns:
        frames.append(pd.DataFrame({col: df[col]}))

        for lag in range(1, n_lags + 1):
            frames.append(
                pd.DataFrame({
                    f"{col}_lag_{lag}": df[col].shift(lag)
                })
            )

    return pd.concat(frames, axis=1)


def make_targets(df, target_columns, prediction_horizon):
    frames = []

    for col in target_columns:
        frames.append(
            pd.DataFrame({
                f"{col}_t_plus_{prediction_horizon}":
                    df[col].shift(-prediction_horizon)
            })
        )

    return pd.concat(frames, axis=1)


def main():
    saved = joblib.load(MODEL_PATH)

    model = saved["model"]
    feature_columns = saved["feature_columns"]
    target_columns = saved["target_columns"]
    input_columns = saved["input_columns"]
    state_outputs = saved["state_outputs"]
    n_lags = saved["n_lags"]
    prediction_horizon = saved["prediction_horizon"]

    df = pd.read_csv(DATA_PATH)
    df = df.sort_values("date").reset_index(drop=True)

    input_columns = [
        "input-HP header pressure",
        "input-LP header consumption valve",
    ]

    X = make_features(
        df=df,
        input_columns=input_columns,
        state_outputs=state_outputs,
        n_lags=n_lags,
    )

    original_target_columns = [
        col.replace(f"_t_plus_{prediction_horizon}", "")
        for col in target_columns
    ]

    y = make_targets(
        df=df,
        target_columns=original_target_columns,
        prediction_horizon=prediction_horizon,
    )

    dataset = pd.concat([df[["date"]], X, y], axis=1)
    dataset = dataset.dropna().reset_index(drop=True)

    dataset = dataset.iloc[:N_SAMPLES].copy()

    X_test = dataset[feature_columns]
    y_test = dataset[target_columns]
    date = dataset["date"]

    y_pred = model.predict(X_test)

    print("\nEvaluation on 5000 samples:")

    for i, target in enumerate(target_columns):
        actual = y_test.iloc[:, i].to_numpy()
        actual = np.diff(actual)
        pred = y_pred[1:, i]

        rmse = np.sqrt(mean_squared_error(actual, pred))
        mean_value = np.mean(actual)

        cvrmse = (
            rmse / mean_value * 100.0
            if abs(mean_value) > 1e-9
            else np.nan
        )

        r2 = r2_score(actual, pred)

        print(f"\nTarget: {target}")
        print(f"RMSE:   {rmse:.4f}")
        print(f"CVRMSE: {cvrmse:.2f}%")
        print(f"R2:     {r2:.4f}")

        plt.figure(figsize=(14, 5))
        plt.plot(actual, label="Actual")
        plt.plot(pred, label="Predicted")

        plt.title(
            f"{target}\n"
            f"RMSE={rmse:.4f}, CVRMSE={cvrmse:.2f}%, R2={r2:.4f}"
        )
        plt.xlabel("date [s]")
        plt.ylabel(target)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()