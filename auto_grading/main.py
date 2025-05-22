import json 
import torch
import os
from utils.data_loader import load_data
from utils.data_splitter import split_data
from utils.feature_extractor import StudentScoreCalculator
from models.classification_model import ClassificationModel, fit_model
from utils.model_evaluator import evaluate_model
from config.paths import JSON_FILE_PATH, RESULTS_PATH

def run_experiment(name, ablation_mode, X_train, X_test, y_train, y_test, category_weights, device):
    print(f"\n[Running: {name} | mode = {ablation_mode}]")

    calculator = StudentScoreCalculator(category_weights=category_weights, ablation_mode=ablation_mode)
    model, scaler = fit_model(X_train, y_train, calculator, device)
    predictions = evaluate_model(model, X_test, y_test, calculator, scaler, device, 
                                ablation_name=name, results_dir=os.path.dirname(RESULTS_PATH))

    results = []
    for item, pred in zip(X_test, predictions):
        results.append({"path": item["path"], "original_score": item["score"], "predicted_class": int(pred)})
    
    result_path = os.path.join(os.path.dirname(RESULTS_PATH), f"results_{name.replace(' ', '_')}.json")
    with open(result_path, "w") as f:
        json.dump(results, f, indent=4)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Loading data from {JSON_FILE_PATH}...")
    try:
        data = load_data(JSON_FILE_PATH)
        print(f"Loaded {len(data)} data points")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    category_weights = {
        "land flooded or covered with water": 1.0,
        "changes in squirrels": 30.0,
        "survival of squirrels": 20.0
    }

    print("Splitting data...")
    X_train, X_test, y_train, y_test = split_data(data)
    print(f"Training set: {len(X_train)} samples, Test set: {len(X_test)} samples")

    ablation_modes = {
        "Full Model": "drawing_cnn_only"
    }

    for name, ablation_mode in ablation_modes.items():
        run_experiment(name, ablation_mode, X_train, X_test, y_train, y_test, category_weights, device)

    print("✅ All ablation experiments complete.")

if __name__ == "__main__":
    main()
