import argparse
import numpy as np 
import os
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
import joblib

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared_data", type=str, help="Path to prepared data")
    parser.add_argument("--model_output", type=str, help="Path to save model")
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    print("=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)

    mlflow.autolog()
    print("\n[1/3] Loading prepared data...")
    X_train= np.load(os.path.join(args.prepared_data, "X_train.npy"))
    y_train = np.load(os.path.join(args.prepared_data, "y_train.npy"))
    print(f"      ✓ Loaded {len(X_train)} training samples")
    
    # Train model
    print("\n[2/3] Training model...")
    print(f"      → n_estimators: {args.n_estimators}")
    print(f"      → max_depth: {args.max_depth}")

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
        n_jobs= -1
    )
    model.fit(X_train, y_train) 
    print("      ✓ Model trained")
    
    # Save model
    print("\n[3/3] Saving model...")
    os.makedirs(args.model_output, exist_ok=True)
    model_path = os.path.join(args.model_output, "model.pkl")
    joblib.dump(model, model_path)
    print(f"      ✓ Model saved to {model_path}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
   