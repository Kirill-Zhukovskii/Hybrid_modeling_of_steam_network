from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, r2_score


class XGBoostModel:
    def __init__(
        self,
        data_csv: str | Path | list[str | Path],
        target_outputs: list[str],
        input_columns: Optional[list[str]] = None,
        state_outputs: Optional[list[str]] = None,
        n_lags: int = 10,
        prediction_horizon: int = 1,
        test_size: float = 0.2,
        # --- Noise augmentation ---
        noise_copies: int = 3,
        noise_scale: float = 0.05,
        noise_inputs: bool = False,
        # --- DAgger ---
        # Number of DAgger rounds AFTER the initial training round.
        # 0 = disabled (plain training with noise augmentation only).
        dagger_rounds: int = 3,
        # How many rollout steps to run per DAgger round for data collection.
        dagger_rollout_steps: int = 500,
        # Fraction of DAgger-collected samples to mix into retraining.
        # 1.0 = keep all; lower values subsample to avoid drowning real data.
        dagger_mix_ratio: float = 1.0,
    ):
        if isinstance(data_csv, (str, Path)):
            self.data_csv = [Path(data_csv)]
        else:
            self.data_csv = [Path(p) for p in data_csv]

        self.target_outputs  = target_outputs
        self.input_columns   = input_columns
        self.state_outputs   = state_outputs

        self.n_lags             = n_lags
        self.prediction_horizon = prediction_horizon
        self.test_size          = test_size

        self.noise_copies = noise_copies
        self.noise_scale  = noise_scale
        self.noise_inputs = noise_inputs

        self.dagger_rounds        = dagger_rounds
        self.dagger_rollout_steps = dagger_rollout_steps
        self.dagger_mix_ratio     = dagger_mix_ratio

        self.model           = None
        self.feature_columns = None
        self.target_columns  = None
        self._col_stds: dict[str, float] = {}

        # Accumulated DAgger data across all rounds.
        self._dagger_X: Optional[pd.DataFrame] = None
        self._dagger_y: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self):
        """
        Full training pipeline:
          1. Prepare dataset from CSV(s).
          2. Train initial model (round 0) with noise augmentation.
          3. Run DAgger rounds: rollout -> collect -> relabel -> retrain.
        """
        X_real, y_real = self.prepare_dataset()

        split_idx = int(len(X_real) * (1.0 - self.test_size))
        X_train, X_test = X_real.iloc[:split_idx].copy(), X_real.iloc[split_idx:]
        y_train, y_test = y_real.iloc[:split_idx].copy(), y_real.iloc[split_idx:]

        self._col_stds = X_train.std(ddof=1).to_dict()

        # Round 0: train on real data only
        print("\n=== DAgger round 0 (initial training on real data) ===")
        self._fit(X_train, y_train)
        self._evaluate(y_test, self.model.predict(X_test), label="Round 0 (open-loop test)")

        if self.dagger_rounds == 0:
            return self.model

        X_real_train = X_train.copy()
        y_real_train = y_train.copy()

        # Load raw CSVs once for the oracle
        df_oracle = self._load_and_concat_csvs()

        for round_idx in range(1, self.dagger_rounds + 1):
            print(f"\n=== DAgger round {round_idx}/{self.dagger_rounds} ===")

            # Step 1: collect states the current model visits during rollout
            X_visited, y_visited = self._dagger_collect(df_oracle)
            print(f"  Collected {len(X_visited)} new samples from rollout.")

            # Step 2: accumulate across rounds
            if self._dagger_X is None:
                self._dagger_X = X_visited
                self._dagger_y = y_visited
            else:
                self._dagger_X = pd.concat([self._dagger_X, X_visited], ignore_index=True)
                self._dagger_y = pd.concat([self._dagger_y, y_visited], ignore_index=True)

            # Step 3: optionally subsample DAgger data
            dagger_X, dagger_y = self._subsample_dagger(self._dagger_X, self._dagger_y)

            # Step 4: mix real + dagger and retrain
            X_combined = pd.concat([X_real_train, dagger_X], ignore_index=True)
            y_combined = pd.concat([y_real_train, dagger_y], ignore_index=True)
            print(f"  Retraining on {len(X_real_train)} real + {len(dagger_X)} DAgger samples.")

            self._col_stds = X_combined.std(ddof=1).to_dict()
            self._fit(X_combined, y_combined)
            self._evaluate(
                y_test,
                self.model.predict(X_test),
                label=f"Round {round_idx} (open-loop test)",
            )

        return self.model

    def prepare_dataset(self):
        X_all, y_all = [], []

        for path in self.data_csv:
            df = pd.read_csv(path)
            df = df.sort_values("date").reset_index(drop=True)

            if self.input_columns is None:
                self.input_columns = [c for c in df.columns if c.startswith("input-")]
            if self.state_outputs is None:
                self.state_outputs = [c for c in df.columns if c.startswith("output-")]

            raw_target_columns = [f"output-{n}" for n in self.target_outputs]
            missing = [c for c in raw_target_columns if c not in df.columns]
            if missing:
                raise ValueError(f"Missing target columns in {path}: {missing}")

            X = self._make_features(df)
            y = self._make_targets(df, raw_target_columns)

            dataset = pd.concat([X, y], axis=1).dropna().reset_index(drop=True)
            X_all.append(dataset[X.columns])
            y_all.append(dataset[y.columns])

        X = pd.concat(X_all, axis=0).reset_index(drop=True)
        y = pd.concat(y_all, axis=0).reset_index(drop=True)
        return X, y

    def save(self, path: str | Path):
        joblib.dump(
            {
                "model":              self.model,
                "feature_columns":    self.feature_columns,
                "target_columns":     self.target_columns,
                "input_columns":      self.input_columns,
                "state_outputs":      self.state_outputs,
                "n_lags":             self.n_lags,
                "prediction_horizon": self.prediction_horizon,
                "noise_copies":       self.noise_copies,
                "noise_scale":        self.noise_scale,
                "noise_inputs":       self.noise_inputs,
                "_col_stds":          self._col_stds,
            },
            path,
        )

    # ------------------------------------------------------------------
    # DAgger helpers
    # ------------------------------------------------------------------

    def _dagger_collect(
        self,
        df_oracle: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run a closed-loop rollout with the CURRENT model on a random window
        of the oracle data.

        For every simulated state visited, the oracle label is the REAL delta
        that should have happened at that timestep given the real inputs.
        This is the core DAgger idea: the model visits its own drifted states,
        but learns what the correct action (delta) would have been.

        Oracle labelling:
            y_oracle[t] = real_output[t + horizon] - real_output[t]

        The feature row uses SIMULATED states (what the model actually sees
        during rollout) so it learns to correct from drifted observations.
        """
        n     = self.n_lags
        steps = self.dagger_rollout_steps
        max_start = len(df_oracle) - steps - n - 2

        if max_start <= 0:
            raise ValueError(
                f"Oracle data too short for a {steps}-step rollout with "
                f"n_lags={n}. Need {steps + n + 2} rows, got {len(df_oracle)}."
            )

        # Random window so each round explores different operating conditions
        rng       = np.random.default_rng()
        start_idx = int(rng.integers(0, max_start))

        df_window = df_oracle.iloc[start_idx : start_idx + steps + n + 2].copy()
        df_window = df_window.reset_index(drop=True)
        df_sim    = df_window.copy()

        raw_target_columns = [f"output-{name}" for name in self.target_outputs]

        X_visited_list, y_visited_list = [], []

        for t in range(n, min(n + steps, len(df_sim) - 1)):

            # Feature row built from SIMULATED states (drifted)
            row = {}
            for col in self.input_columns + self.state_outputs:
                row[col] = df_sim.loc[t, col]
                for lag in range(1, n + 1):
                    row[f"{col}_lag_{lag}"] = df_sim.loc[t - lag, col]

            X_row = pd.DataFrame([row])[self.feature_columns]

            # Step the simulation forward with current model
            pred = self.model.predict(X_row)[0]
            for i, col in enumerate(raw_target_columns):
                df_sim.loc[t + 1, col] = df_sim.loc[t, col] + pred[i]

            # Oracle label: real delta from the real (undrifted) data
            oracle_label = {}
            for col in raw_target_columns:
                target_name = f"{col}_t_plus_{self.prediction_horizon}"
                t_future = t + self.prediction_horizon
                if t_future >= len(df_window):
                    oracle_label[target_name] = np.nan
                else:
                    oracle_label[target_name] = (
                        df_window.loc[t_future, col] - df_window.loc[t, col]
                    )

            X_visited_list.append(X_row)
            y_visited_list.append(pd.DataFrame([oracle_label]))

        X_visited = pd.concat(X_visited_list, ignore_index=True)
        y_visited = pd.concat(y_visited_list, ignore_index=True)

        # Drop rows where oracle label couldn't be computed
        valid = y_visited.notna().all(axis=1)
        return X_visited[valid].reset_index(drop=True), y_visited[valid].reset_index(drop=True)

    def _subsample_dagger(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self.dagger_mix_ratio >= 1.0:
            return X, y
        n   = max(1, int(len(X) * self.dagger_mix_ratio))
        idx = np.sort(np.random.default_rng().choice(len(X), size=n, replace=False))
        return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)

    def _load_and_concat_csvs(self) -> pd.DataFrame:
        frames = []
        for path in self.data_csv:
            df = pd.read_csv(path)
            df = df.sort_values("date").reset_index(drop=True)
            frames.append(df)
        return (
            pd.concat(frames, ignore_index=True)
            .sort_values("date")
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------------
    # Core fit
    # ------------------------------------------------------------------

    def _fit(self, X_train: pd.DataFrame, y_train: pd.DataFrame):
        """Apply noise augmentation then fit the MultiOutputRegressor."""
        if self.noise_copies > 0:
            X_train, y_train = self._augment(X_train, y_train)
            print(f"  After noise augmentation: {len(X_train)} samples.")

        base_model = XGBRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=5,
        )
        self.model = MultiOutputRegressor(base_model)
        self.model.fit(X_train, y_train)

    # ------------------------------------------------------------------
    # Feature / target construction
    # ------------------------------------------------------------------

    def _make_features(self, df: pd.DataFrame) -> pd.DataFrame:
        feature_frames = []
        for col in self.input_columns + self.state_outputs:
            feature_frames.append(pd.DataFrame({col: df[col]}))
            for lag in range(1, self.n_lags + 1):
                feature_frames.append(
                    pd.DataFrame({f"{col}_lag_{lag}": df[col].shift(lag)})
                )
        features = pd.concat(feature_frames, axis=1)
        self.feature_columns = list(features.columns)
        return features

    def _make_targets(
        self,
        df: pd.DataFrame,
        raw_target_columns: list[str],
    ) -> pd.DataFrame:
        targets = pd.DataFrame(index=df.index)
        for col in raw_target_columns:
            future = df[col].shift(-self.prediction_horizon)
            # Delta target: predict change, not absolute value
            targets[f"{col}_t_plus_{self.prediction_horizon}"] = future - df[col]
        self.target_columns = list(targets.columns)
        return targets

    # ------------------------------------------------------------------
    # Noise augmentation
    # ------------------------------------------------------------------

    def _augment(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        noisy_cols    = self._noisy_column_set(X.columns)
        X_copies, y_copies = [X], [y]
        rng = np.random.default_rng(seed=42)

        for _ in range(self.noise_copies):
            X_noisy = X.copy()
            for col in noisy_cols:
                sigma = self._col_stds.get(col, 0.0) * self.noise_scale
                if sigma < 1e-12:
                    continue
                X_noisy[col] = X_noisy[col] + rng.normal(0.0, sigma, size=len(X_noisy))
            X_copies.append(X_noisy)
            y_copies.append(y)

        return (
            pd.concat(X_copies, ignore_index=True),
            pd.concat(y_copies, ignore_index=True),
        )

    def _noisy_column_set(self, columns) -> list[str]:
        state_set = set(self.state_outputs or [])
        input_set = set(self.input_columns or [])
        noisy = []
        for col in columns:
            if "_lag_" not in col:
                continue
            base = col.rsplit("_lag_", 1)[0]
            if base in state_set:
                noisy.append(col)
            elif base in input_set and self.noise_inputs:
                noisy.append(col)
        return noisy

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate(self, y_true: pd.DataFrame, y_pred: np.ndarray, label: str = ""):
        print(f"\nEvaluation results — {label}")
        for i, target in enumerate(self.target_columns):
            actual     = y_true.iloc[:, i]
            pred       = y_pred[:, i]
            rmse       = np.sqrt(mean_squared_error(actual, pred))
            mean_value = actual.mean()
            cvrmse     = rmse / mean_value * 100.0 if abs(mean_value) > 1e-9 else np.nan
            r2         = r2_score(actual, pred)
            print(f"  {target}")
            print(f"    RMSE={rmse:.4f}  CVRMSE={cvrmse:.2f}%  R²={r2:.4f}")