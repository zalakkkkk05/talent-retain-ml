"""
src/evaluation/evaluate.py
==========================
Evaluates model with optimized threshold (20%) for better recall.
"""

import argparse
import numpy as np
import os
import mlflow
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_input", type=str, help="Path to model")
    parser.add_argument("--prepared_data", type=str, help="Path to test data")
    parser.add_argument("--threshold", type=float, default=0.20, help="Prediction threshold")
    args = parser.parse_args()

    print("=" * 60)
    print("MODEL EVALUATION (OPTIMIZED THRESHOLD)")
    print("=" * 60)

    # Load test data
    print("\n[1/3] Loading test data...")
    X_test = np.load(os.path.join(args.prepared_data, "X_test.npy"))
    y_test = np.load(os.path.join(args.prepared_data, "y_test.npy"))
    print(f"      ✓ Loaded {len(X_test)} test samples")
    
    # Load model
    print("\n[2/3] Loading model...")
    model = mlflow.sklearn.load_model(args.model_input)
    print("      ✓ Model loaded")
    
    # Predict with custom threshold
    print(f"\n[3/3] Evaluating with threshold = {args.threshold}...")
    y_proba = model.predict_proba(X_test)[:, 1]  # Probability of leaving
    y_pred = (y_proba >= args.threshold).astype(int)  # Apply threshold
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    # Log metrics
    mlflow.log_metric("threshold", args.threshold)
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.log_metric("test_precision", precision)
    mlflow.log_metric("test_recall", recall)
    mlflow.log_metric("test_f1", f1)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    total_leavers = sum(y_test == 1)
    caught = cm[1][1]
    
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\n      Threshold: {args.threshold}")
    print(f"\n      Accuracy:  {accuracy*100:.1f}%")
    print(f"      Precision: {precision*100:.1f}%")
    print(f"      Recall:    {recall*100:.1f}%  ← Catching {recall*100:.0f}% of leavers!")
    print(f"      F1 Score:  {f1*100:.1f}%")
    
    print(f"\n      Confusion Matrix:")
    print(f"                        Predicted")
    print(f"                      Stay    Leave")
    print(f"      Actual Stay     {cm[0][0]:<7} {cm[0][1]}")
    print(f"      Actual Leave    {cm[1][0]:<7} {cm[1][1]}")
    
    print(f"\n      🎯 Caught {caught} out of {total_leavers} employees who left!")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()