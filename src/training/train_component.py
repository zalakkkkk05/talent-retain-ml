"""
src/training/train_component.py
===============================
Trains model with optimized threshold for better recall.
"""

import argparse
import numpy as np
import os
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared_data", type=str, help="Path to prepared data")
    parser.add_argument("--model_output", type=str, help="Path to save model")
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=20)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    print("=" * 60)
    print("MODEL TRAINING (OPTIMIZED)")
    print("=" * 60)

    mlflow.autolog()
    
    # Load data
    print("\n[1/3] Loading prepared data...")
    X_train = np.load(os.path.join(args.prepared_data, "X_train.npy"))
    y_train = np.load(os.path.join(args.prepared_data, "y_train.npy"))
    print(f"      ✓ Loaded {len(X_train)} training samples")
    
    # Train model with more trees and deeper depth
    print("\n[2/3] Training optimized model...")
    print(f"      → n_estimators: {args.n_estimators}")
    print(f"      → max_depth: {args.max_depth}")
    print(f"      → Note: Use threshold=0.20 for predictions!")

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("      ✓ Model trained")
    
    # Save model in MLflow format
    print("\n[3/3] Saving model...")
    os.makedirs(args.model_output, exist_ok=True)
    mlflow.sklearn.save_model(model, args.model_output)
    print(f"      ✓ Model saved to {args.model_output}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()