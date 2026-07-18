import torch
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import os


def evaluate_model(model, X_test, y_test, gpt_test, calculator, scaler, device, num_classes=None, class_names=None, ablation_name="default", results_dir="results"):
    X, y = [], []
    for item, label in zip(X_test, y_test):
        X.append(calculator.calculate_features(item))
        y.append(label)

    X = np.array(X)
    y = np.array(y)
    X = scaler.transform(X)

    if num_classes is None:
        num_classes = len(set(y))

    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
        predictions = model(X_tensor)
        predicted_classes = torch.argmax(predictions, axis=1).cpu().numpy()
        y_probs = torch.softmax(predictions, axis=1).cpu().numpy()

        overall_accuracy = accuracy_score(y, predicted_classes)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y,
            predicted_classes,
            average='weighted',
            zero_division=0,
        )

        per_class_acc = {}
        for class_id in range(num_classes):
            mask = (y == class_id)
            if mask.sum() > 0:
                per_class_acc[class_id] = accuracy_score(y[mask], predicted_classes[mask])
            else:
                per_class_acc[class_id] = None

        try:
            roc_auc = roc_auc_score(y, y_probs, multi_class="ovr")
        except ValueError:
            roc_auc = float('nan')

        conf_matrix = confusion_matrix(y, predicted_classes)

        # Print results
        print(f"[Ablation: {ablation_name}] Overall Accuracy: {overall_accuracy:.4f}")
        print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")
        print(f"ROC AUC (OvR): {roc_auc:.4f}")

        gpt_test = np.array(gpt_test)

        gpt_accuracy = accuracy_score(y, gpt_test)
        gpt_precision, gpt_recall, gpt_f1, _ = precision_recall_fscore_support(
            y,
            gpt_test,
            average="weighted",
            zero_division=0)

        print(f"[Ablation: {ablation_name}] GPT Accuracy: {gpt_accuracy:.4f}")
        print(f"GPT Precision: {gpt_precision:.4f}, Recall: {gpt_recall:.4f}, F1-score: {gpt_f1:.4f}")
        

        print("Per-Class Accuracy:")
        for class_id, acc in per_class_acc.items():
            if acc is not None:
                print(f"  Class {class_id}: {acc:.4f}")
            else:
                print(f"  Class {class_id}: No samples in test set")

        print("\nConfusion Matrix:\n", conf_matrix)

        labels = list(range(len(class_names)))

        if class_names:
            print("\nClassification Report:")
            print(classification_report(y, predicted_classes, labels=labels, target_names=class_names, zero_division=0))
        else:
            print("\nClassification Report:")
            print(classification_report(y, predicted_classes, labels=labels, zero_division=0))

        # Save results to CSV
        os.makedirs(results_dir, exist_ok=True)
        csv_path = os.path.join(results_dir, "ablation_results.csv")
        row = {
            "Ablation Mode": ablation_name,
            "Accuracy": round(overall_accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1": round(f1, 4),
            "AUC": round(roc_auc, 4)
        }

        df = pd.DataFrame([row])
        if not os.path.exists(csv_path):
            df.to_csv(csv_path, index=False)
        else:
            df.to_csv(csv_path, mode='a', header=False, index=False)

    return predicted_classes
