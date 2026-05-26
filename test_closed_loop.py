import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

MODEL_PATH = "xgboost_plant_model.pkl"
DATA_PATH  = "experiments/data_collection_20260515_172633/data.csv"
N_SAMPLES  = 800


def build_feature_row(df_sim, t, input_columns, state_outputs, n_lags, feature_columns):
    """
    Build a single-row feature dict at timestep t using df_sim.
    Inputs: taken from df_sim at t  (real or agent-controlled in RL mode).
    State outputs: taken from df_sim at t  (real at t=rollout_start, simulated after).
    All lag columns: taken from df_sim at t-lag  (mix of real warm-start + simulated).
    """
    row = {}
    for col in input_columns + state_outputs:
        row[col] = df_sim.loc[t, col]
        for lag in range(1, n_lags + 1):
            row[f"{col}_lag_{lag}"] = df_sim.loc[t - lag, col]
    return pd.DataFrame([row])[feature_columns]


def run_rollout(model, df_real, feature_columns, target_columns,
                input_columns, state_outputs, n_lags):

    target_real_columns = [col.replace("_t_plus_1", "") for col in target_columns]
    

    # df_sim starts as a copy of real data.
    # Inputs stay real throughout (swap these for agent actions in RL mode).
    # State output columns will be overwritten step-by-step.
    df_sim = df_real.copy()

    rollout_start = n_lags
    rollout_end   = min(N_SAMPLES + n_lags, len(df_real) - 1)

    for t in range(rollout_start, rollout_end):
        difference = 0
        X    = build_feature_row(df_sim, t, input_columns, state_outputs, n_lags, feature_columns)
        pred = model.predict(X)[0]

        # Write prediction into t+1 so the next iteration reads it as a lagged state
        for i, col in enumerate(target_real_columns):
            current_value = df_sim.loc[t, col]
            df_sim.loc[t + 1, col] = current_value + pred[i]

        if t % 100 == 0:

            print(f"\nRollout step {t}/{rollout_end}")

            total_relative_error = 0.0

            for i, col in enumerate(target_real_columns):

                predicted_value = df_sim.loc[t + 1, col]
                actual_value = df_real.loc[t + 1, col]

                relative_error = (
                    abs(predicted_value - actual_value)
                    / max(abs(predicted_value), 1e-9)
                )

                total_relative_error += relative_error

            

            mean_relative_error = (
                total_relative_error
                / len(target_real_columns)
            )

            print(
                f"Mean relative error: "
                f"{mean_relative_error * 100:.2f}%"
            )

    return df_sim, target_real_columns, rollout_start, rollout_end


def evaluate_and_plot(df_real, df_sim, target_real_columns, rollout_start, rollout_end):
    eval_slice = slice(rollout_start + 1, rollout_end + 1)  # +1 because loc is inclusive

    print("\nClosed-loop rollout evaluation:")
    for col in target_real_columns:
        actual    = df_real.loc[eval_slice, col].to_numpy()
        predicted = df_sim.loc[eval_slice, col].to_numpy()
        date      = df_real.loc[eval_slice, "date"].to_numpy()

        rmse    = np.sqrt(mean_squared_error(actual, predicted))
        mean_v  = np.mean(actual)
        cvrmse  = rmse / mean_v * 100.0 if abs(mean_v) > 1e-9 else np.nan
        r2      = r2_score(actual, predicted)

        print(f"\nTarget: {col}")
        print(f"  RMSE:   {rmse:.4f}")
        print(f"  CVRMSE: {cvrmse:.2f}%")
        print(f"  R2:     {r2:.4f}")

        plt.figure(figsize=(14, 5))
        plt.plot(date, actual,    label="Actual",           linewidth=1.5)
        plt.plot(date, predicted, label="Simulated rollout", linewidth=1.5, linestyle="--")
        plt.title(f"Closed-loop rollout: {col}\nRMSE={rmse:.4f}  CVRMSE={cvrmse:.2f}%  R²={r2:.4f}")
        plt.xlabel("time [s]")
        plt.ylabel(col)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()


def main():
    saved          = joblib.load(MODEL_PATH)
    model          = saved["model"]
    feature_columns = saved["feature_columns"]
    target_columns  = saved["target_columns"]
    input_columns   = saved["input_columns"]
    state_outputs   = saved["state_outputs"]
    n_lags          = saved["n_lags"]
    prediction_horizon = saved["prediction_horizon"]

    if prediction_horizon != 1:
        raise ValueError("Rollout script assumes prediction_horizon = 1")

    df_real = pd.read_csv(DATA_PATH)
    df_real = df_real.sort_values("date").reset_index(drop=True)

    required = N_SAMPLES + n_lags + 1
    if len(df_real) < required:
        raise ValueError(f"Dataset too short: need {required} rows, got {len(df_real)}")
    df_real = df_real.iloc[:required].copy()

    df_sim, target_real_columns, rollout_start, rollout_end = run_rollout(
        model, df_real, feature_columns, target_columns,
        input_columns, state_outputs, n_lags
    )

    evaluate_and_plot(df_real, df_sim, target_real_columns, rollout_start, rollout_end)


if __name__ == "__main__":
    main()