import argparse
import json
import os

import torch

from config.paths import GROUND_TRUTH_GRAPH_PATH, JSON_FILE_PATH, RESULTS_PATH, TEST_JSON_FILE_PATH, GROUND_TRUTH_TEST_GRAPH_PATH
from models.classification_model import fit_model
from utils.data_loader import load_data
from utils.data_splitter import categorize_score, split_data
from utils.feature_extractor import StudentScoreCalculator
from utils.model_evaluator import evaluate_model


def run_experiment(name, ablation_mode, X_train, X_val, X_test, y_train, y_val, y_test, gpt_test, category_weights, device):
    print(f"\n[Running: {name} | mode = {ablation_mode}]")

    calculator = StudentScoreCalculator(category_weights=category_weights, ablation_mode=ablation_mode, print_graphs=True)
    model, scaler = fit_model(X_train, y_train, calculator, device, X_val=X_val, y_val=y_val)
    predictions = evaluate_model(
        model,
        X_test,
        y_test,
        gpt_test,
        calculator,
        scaler,
        device,
        num_classes=5,
        class_names=[str(i) for i in range(5)],
        ablation_name=name,
        results_dir=os.path.dirname(RESULTS_PATH),
    )

    results = []
    for item, pred in zip(X_test, predictions):
        results.append({
            "question_id": item.get("question_id"),
            "original_score": item.get("score"),
            "predicted_class": int(pred),
        })

    result_path = os.path.join(os.path.dirname(RESULTS_PATH), f"results_{name.replace(' ', '_')}.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)


def main():
    parser = argparse.ArgumentParser(description="Train an auto-grading model for scientific-question responses.")
    parser.add_argument("--train-data", default=JSON_FILE_PATH, help="Path to the training data JSON file")
    parser.add_argument("--test-data", default=TEST_JSON_FILE_PATH, help="Path to the evaluation data JSON file")
    parser.add_argument("--ground-truth", default=GROUND_TRUTH_GRAPH_PATH, help="Path to the reasoning_gt_graphs.json file")
    parser.add_argument("--ground-truth-test", default=GROUND_TRUTH_TEST_GRAPH_PATH, help="Path to the testing reasoning_gt_graphs.json file")
    parser.add_argument("--test-size", type=float, default=0.15, help="Fraction of the data to reserve for the final test split.")
    parser.add_argument("--val-size", type=float, default=0.15, help="Fraction of the data to reserve for the validation split.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Loading training data from {args.train_data}...")
    try:
        # train_data = load_data(args.train_data, ground_truth_path=args.ground_truth)
        # print(f"Loaded {len(train_data)} training data points")

        # test_data = load_data(args.test_data, ground_truth_path=args.ground_truth_test)
        # print(f"Loaded {len(test_data)} test data points")

        train_data = load_data(args.train_data, ground_truth_path=args.ground_truth)
        print(f"Loaded {len(train_data)} training data points")

        test_data = load_data(args.test_data, ground_truth_path=args.ground_truth_test)
        print(f"Loaded {len(test_data)} external test data points")

        train_split, val_split, _ = split_data(
            train_data,
            test_size=args.test_size,
            val_size=args.val_size,
        )
        test_data = test_data  # Use the external test data as-is
        train_data = train_split
        val_data = val_split
    except Exception as exc:
        print(f"Error loading data: {exc}")
        return

    category_weights = {
        "Question Context or Given Information": 1.0,
        "Student's Explanation or Mechanism": 30.0,
        "Student's Conclusion": 3.0,
        "Not relevant": 0.5,
    }

    y_train = [categorize_score(item.get("score", 0)) for item in train_data]
    y_val = [categorize_score(item.get("score", 0)) for item in val_data]
    y_test = [categorize_score(item.get("score", 0)) for item in test_data]
    gpt_test = [categorize_score(item.get("Adjusted LLM Score", item.get("LLM Score", 0))) for item in test_data]

    print(f"Training set: {len(train_data)} samples, Validation set: {len(val_data)} samples, Test set: {len(test_data)} samples")

    ablation_modes = {
        "Full Model": "no_images",
        "no_graph": "no_graph",
        "no_graph_smiliarity": "no_graph_similarity",
        "no_text_embedding": "no_text_embedding"
    }

    for name, ablation_mode in ablation_modes.items():
        run_experiment(name, ablation_mode, train_data, val_data, test_data, y_train, y_val, y_test, gpt_test, category_weights, device)

    print("✅ All ablation experiments complete.")


if __name__ == "__main__":
    main()
