"""
src/evaluation/evaluate.py
==========================
Evaluates a trained model.

INPUT:  Trained model + test data
OUTPUT: Metrics logged to MLflow
"""

import argparse
import numpy as np
import os
import mlflow
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def main():
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_input", type=str, help="Path to trained model")
    parser.add_argument("--prepared_data", type=str, help="Path to prepared data")
    args = parser.parse_args()
    
    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    # Load model
    print("\n[1/3] Loading model...")
    model_path = os.path.join(args.model_input, "model.pkl")
    model = joblib.load(model_path)
    print("      ✓ Model loaded")
    
    # Load test data
    print("\n[2/3] Loading test data...")
    X_test = np.load(os.path.join(args.prepared_data, "X_test.npy"))
    y_test = np.load(os.path.join(args.prepared_data, "y_test.npy"))
    print(f"      ✓ Loaded {len(X_test)} test samples")
    
    # Evaluate
    print("\n[3/3] Evaluating model...")
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    # Log to MLflow
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.log_metric("test_precision", precision)
    mlflow.log_metric("test_recall", recall)
    mlflow.log_metric("test_f1", f1)
    
    # Print results
    print(f"\n{'=' * 60}")
    print("RESULTS")
    print(f"{'=' * 60}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"{'=' * 60}")
    
    print("\n🎉 Evaluation complete!\n")


if __name__ == "__main__":
    main()