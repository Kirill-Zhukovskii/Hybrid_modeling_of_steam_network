from collector import DataCollector
from predictor import XGBoostModel


data_colection_needed = False
model_training_needed = True

if __name__ == "__main__":
    
    if data_colection_needed: 

        collector = DataCollector(
            inputs_csv="inputs.csv",
            outputs_csv="outputs.csv",
            server_config_json="server.json",
            output_dir="experiments",
            number_of_samples=100_000,
            sample_time_s=0.2,
            stability_error_pct=1.0,
            min_wait_steps_after_stable=500,
            max_wait_steps_after_stable=1000,
            max_steps_without_stability=1500,
        )

        collector.record()
        
    if model_training_needed: 
        model = XGBoostModel(
            data_csv=["experiments/data_collection_20260518_155402/data.csv",
                      "experiments/data_collection_20260519_165515/data.csv"
            ],
            input_columns = [
                "input-HP header pressure",
                "input-LP header consumption valve",
            ],
            state_outputs = [
                "output-HP header pressure",
                "output-MP steam consumption",
                #"output-MP-LP reduction steam flow",
                #"output-MP steam flow to accumulator",
                #"output-HP-MP reduction steam flow",
                "output-Generator power",
                "output-LP header pressure",
                "output-LP steam consumers total",
                #"output-Steam from turbine to LP header",
                #"output-Steam from accumulator",
                "output-Aux. condenser steam flow",
                "output-Steam flow power boiler",
                "output-MP header pressure",
                #"output-HP turbine steam flow",
                #"output-Steam flow from recovery boiler",
            ],
            target_outputs = [
                "HP header pressure",
                "MP steam consumption",
                #"MP-LP reduction steam flow",
                #"MP steam flow to accumulator",
                #"HP-MP reduction steam flow",
                "Generator power",
                "LP header pressure",
                "LP steam consumers total",
                #"Steam from turbine to LP header",
                #"Steam from accumulator",
                "Aux. condenser steam flow",
                "Steam flow power boiler",
                "MP header pressure",
                #"HP turbine steam flow",
                #"Steam flow from recovery boiler",
            ],
            n_lags=300,
            prediction_horizon=1,
            test_size=0.2,
        )
        model.train()
        model.save("xgboost_plant_model.pkl")
        
