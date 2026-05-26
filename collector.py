from __future__ import annotations

import csv
import json
import time
import random
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

import pandas as pd
from opcua import Client, ua


class DataCollector:
    def __init__(
        self,
        inputs_csv: str | Path,
        outputs_csv: str | Path,
        server_config_json: str | Path,
        output_dir: str | Path,
        number_of_samples: int,
        sample_time_s: float = 1.0,
        stability_error_pct: float = 1.0,
        min_wait_steps_after_stable: int = 5,
        max_wait_steps_after_stable: int = 20,
        max_steps_without_stability: int = 180,
        random_seed: Optional[int] = None,
    ):
        self.inputs = self._load_inputs(inputs_csv)
        self.outputs = self._load_outputs(outputs_csv)

        with open(server_config_json, "r", encoding="utf-8") as f:
            self.server_config = json.load(f)

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.number_of_samples = number_of_samples
        self.sample_time_s = sample_time_s
        self.stability_error_pct = stability_error_pct
        self.min_wait_steps_after_stable = min_wait_steps_after_stable
        self.max_wait_steps_after_stable = max_wait_steps_after_stable
        self.max_steps_without_stability = max_steps_without_stability

        if random_seed is not None:
            random.seed(random_seed)

        self.client = Client(self.server_config["server"]["url"])

        self.current_wait_until_sample = 0
        self.action_usage = {row["name"]: 0 for row in self.inputs}

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.output_dir / f"data_collection_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.data_path = self.run_dir / "data.csv"
        self.description_path = self.run_dir / "description.json"

        self.data_header = self._make_data_header()
        self.action_header = [
            "sample_idx",
            "input_name",
            "node_id",
            "old_value",
            "new_value",
            "change_pct",
            "min",
            "max",
        ]

        self._save_description()

    def _load_inputs(
        self,
        path: str | Path,
    ) -> list[dict]:

        df = pd.read_csv(path)

        required_columns = {
            "name",
            "node_id",
            "value",
            "min",
            "max",
        }

        missing_columns = (
            required_columns - set(df.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Input CSV missing columns: "
                f"{missing_columns}"
            )

        return df.to_dict("records")

    def _load_outputs(
        self,
        path: str | Path,
    ) -> list[dict]:

        df = pd.read_csv(path)

        required_columns = {
            "name",
            "node_id",
        }

        missing_columns = (
            required_columns - set(df.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Output CSV missing columns: "
                f"{missing_columns}"
            )
        
        if "date" not in set(df["name"]):
            raise ValueError(
                f"Output CSV missing row: date"
            )

        return df.to_dict("records")

    def record(self) -> Path:
        self.client.connect()

        sample_idx = 0
        prev_action = None
        prev_sample = 0

        try:
            while sample_idx < self.number_of_samples:
                data = self._read_value()

                self._record_sample(
                    path=self.data_path,
                    header=self.data_header,
                    row=data,
                )

                if self._is_stable(
                    data=data,
                    sample_idx=sample_idx,
                    prev_action=prev_action,
                    prev_sample=prev_sample,
                ):
                    action = self._get_action(data)

                    self._write_value(action)

                    prev_action = action
                    prev_sample = sample_idx

                    extra_wait = random.randint(
                        self.min_wait_steps_after_stable,
                        self.max_wait_steps_after_stable,
                    )

                    self.current_wait_until_sample = sample_idx + extra_wait

                    print(
                        f"[{sample_idx}] action: {action['input_name']} "
                        f"{action['old_value']:.4f} -> {action['new_value']:.4f}"
                    )

                sample_idx += 1
                time.sleep(self.sample_time_s)

        finally:
            self.client.disconnect()

        return self.run_dir

    def _read_value(self) -> Dict[str, Any]:
        row = {}

        for output in self.outputs:
            #print(output["node_id"])
            value = self.client.get_node(output["node_id"]).get_value()

            if str(output["name"]).lower() == "date":
                row["date"] = value
            else:
                row[f"output-{output['name']}"] = float(value)

        for inp in self.inputs:
            value = self.client.get_node(inp["node_id"]).get_value()
            row[f"input-{inp['name']}"] = float(value)

        return row

    def _record_sample(
        self,
        path: Path,
        header: list[str],
        row: Dict[str, Any],
    ) -> None:
        file_exists = path.exists()

        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=header)

            if not file_exists:
                writer.writeheader()

            writer.writerow(row)
            f.flush()

    def _is_stable(
        self,
        data: Dict[str, Any],
        sample_idx: int,
        prev_action: Optional[Dict[str, Any]],
        prev_sample: int,
    ) -> bool:
        if prev_action is None:
            return True

        if sample_idx < self.current_wait_until_sample:
            return False

        input_name = prev_action["input_name"]
        target_sp = prev_action["new_value"]

        pv_key = f"output-{input_name}"

        if pv_key not in data:
            elapsed = sample_idx - prev_sample
            return elapsed >= self.max_steps_without_stability

        pv = float(data[pv_key])

        relative_error = abs(pv - target_sp) / max(abs(target_sp), 1e-9)
        stable_by_error = relative_error <= self.stability_error_pct / 100.0

        elapsed = sample_idx - prev_sample
        stable_by_timeout = elapsed >= self.max_steps_without_stability + self.current_wait_until_sample

        return stable_by_error or stable_by_timeout

    def _get_action(self, data: Dict[str, Any]) -> Dict[str, Any]:
        min_usage = min(self.action_usage.values())

        candidates = [
            row for row in self.inputs
            if self.action_usage[row["name"]] == min_usage
        ]

        selected = random.choice(candidates)

        name = selected["name"]
        node_id = selected["node_id"]

        old_value = float(data[f"input-{name}"])
        new_value = random.uniform(float(selected["min"]), float(selected["max"]))

        self.action_usage[name] += 1

        change_pct = (
            100.0 * (new_value - old_value) / old_value
            if abs(old_value) > 1e-9
            else None
        )

        return {
            "sample_idx": None,
            "input_name": name,
            "node_id": node_id,
            "old_value": old_value,
            "new_value": new_value,
            "change_pct": change_pct,
            "min": float(selected["min"]),
            "max": float(selected["max"]),
        }

    def _write_value(self, action: Dict[str, Any]) -> None:
        node = self.client.get_node(action["node_id"])

        value = float(action["new_value"])

        variant_type = node.get_data_type_as_variant_type()

        variant = ua.Variant(value, variant_type)

        datavalue = ua.DataValue(variant)

        node.set_attribute(
            ua.AttributeIds.Value,
            datavalue
        )

    def _make_data_header(self) -> list[str]:
        header = ["date"]

        for inp in self.inputs:
            header.append(f"input-{inp['name']}")

        for output in self.outputs:
            if str(output["name"]).lower() != "date":
                header.append(f"output-{output['name']}")

        return header

    def _save_description(self) -> None:
        description = {
            "server": self.server_config,
            "number_of_samples": self.number_of_samples,
            "sample_time_s": self.sample_time_s,
            "stability_error_pct": self.stability_error_pct,
            "min_wait_steps_after_stable": self.min_wait_steps_after_stable,
            "max_wait_steps_after_stable": self.max_wait_steps_after_stable,
            "max_steps_without_stability": self.max_steps_without_stability,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "algorithm": [
                "Read full observation from OPC UA.",
                "Immediately append observation to CSV.",
                "Check whether previous action reached stable PV or timeout.",
                "If stable, sample new random action from least-used inputs.",
                "Write action to OPC UA.",
                "Repeat until number_of_samples is reached.",
            ],
            "files": {
                "data": str(self.data_path),
                "description": str(self.description_path),
            },
        }

        with open(self.description_path, "w", encoding="utf-8") as f:
            json.dump(description, f, indent=4)
    
