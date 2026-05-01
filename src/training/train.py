"""
src/training/train.py
=====================
Trains a Random Forest model to predict employee attrition.

THIS SCRIPT RUNS ON AZURE (not your Mac):
- Azure ML copies this script to the compute cluster
- Runs it inside the environment we created (with pandas, sklearn, mlflow)
- MLflow tracks all metrics automatically
"""

# ============================================================
# IMPORTS
# ============================================================

# argparse: Lets us pass parameters from command line
# Example: python train.py --n_estimators 100 --max_depth 10
import argparse

# pandas: For loading and manipulating data (CSV → DataFrame)
import pandas as pd

# mlflow: For tracking experiments (logging metrics, saving models)
import mlflow
import mlflow.sklearn

# sklearn: Machine learning tools
from sklearn.model_selection import train_test_split  # Split data into train/test
from sklearn.preprocessing import LabelEncoder        # Convert text → numbers
from sklearn.preprocessing import StandardScaler      # Scale numbers to same range
from sklearn.ensemble import RandomForestClassifier   # The ML algorithm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():
    # ----------------------------------------------------------
    # STEP 1: Parse command-line arguments
    # ----------------------------------------------------------
    # These let us pass parameters when running the script
    # Example: python train.py --data data.csv --n_estimators 200
    
    parser = argparse.ArgumentParser()
    
    # --data: Path to the CSV file (required)
    parser.add_argument("--data", type=str, help="Path to input data")
    
    # --n_estimators: Number of trees in the forest (default 100)
    parser.add_argument("--n_estimators", type=int, default=100, help="Number of trees")
    
    # --max_depth: How deep each tree can grow (default 10)
    parser.add_argument("--max_depth", type=int, default=10, help="Max tree depth")
    
    # --random_state: Seed for reproducibility (default 42)
    parser.add_argument("--random_state", type=int, default=42, help="Random seed")
    
    # Parse the arguments into 'args' object
    args = parser.parse_args()
    
    # Now we can use: args.data, args.n_estimators, args.max_depth, args.random_state
    
    print("=" * 60)
    print("TRAINING STARTED")
    print("=" * 60)
    print(f"\nParameters:")
    print(f"  → n_estimators: {args.n_estimators}")
    print(f"  → max_depth: {args.max_depth}")
    print(f"  → random_state: {args.random_state}")
    print(f"  → data path: {args.data}")
    
    # ----------------------------------------------------------
    # STEP 2: Enable MLflow autologging
    # ----------------------------------------------------------
    # This ONE line automatically logs:
    # - Model parameters (n_estimators, max_depth, etc.)
    # - Metrics (accuracy, etc.)
    # - The trained model itself
    # No manual logging needed!
    
    mlflow.autolog()
    
    # ----------------------------------------------------------
    # STEP 3: Load the data
    # ----------------------------------------------------------
    # Read CSV file into a pandas DataFrame
    # args.data contains the path (passed from command line)
    
    print("\n[1/5] Loading data...")
    df = pd.read_csv(args.data)
    print(f"      ✓ Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # ----------------------------------------------------------
    # STEP 4: Preprocess the data
    # ----------------------------------------------------------
    print("\n[2/5] Preprocessing data...")
    
    # 4a. Drop columns that won't help prediction
    # These columns have the same value for everyone (useless)
    columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
    df = df.drop(columns=[c for c in columns_to_drop if c in df.columns])
    
    # 4b. Separate features (X) and target (y)
    # X = Everything EXCEPT Attrition (the inputs)
    # y = Only Attrition (what we're predicting)
    X = df.drop('Attrition', axis=1)
    y = df['Attrition'].map({'Yes': 1, 'No': 0})  # Convert Yes/No → 1/0
    
    # 4c. Encode categorical columns (text → numbers)
    # ML algorithms only understand numbers, not text
    # Example: "Sales" → 2, "HR" → 0, "R&D" → 1
    label_encoders = {}
    for column in X.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X[column] = le.fit_transform(X[column])
        label_encoders[column] = le  # Save encoder for later use
    
    # 4d. Scale numerical features
    # Makes all numbers on similar scale (mean=0, std=1)
    # Example: Age(35) and Income(5000) → both become small numbers like -0.5, 1.2
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"      ✓ Features: {X.shape[1]}, Target classes: {y.nunique()}")
    
    # ----------------------------------------------------------
    # STEP 5: Split into train and test sets
    # ----------------------------------------------------------
    # Train on 80% of data → Model learns patterns
    # Test on 20% of data → Check if model works on new data
    
    print("\n[3/5] Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, 
        test_size=0.2,           # 20% for testing
        random_state=args.random_state,  # For reproducibility
        stratify=y               # Keep same Yes/No ratio in both sets
    )
    print(f"      ✓ Train: {len(X_train)}, Test: {len(X_test)}")
    
    # ----------------------------------------------------------
    # STEP 6: Train the model
    # ----------------------------------------------------------
    # Create a Random Forest with our parameters
    # Random Forest = Many decision trees that vote together
    
    print("\n[4/5] Training model...")
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,  # Number of trees (from command line)
        max_depth=args.max_depth,        # Max depth (from command line)
        random_state=args.random_state,  # Seed (from command line)
        n_jobs=-1                        # Use all CPU cores for speed
    )
    
    # fit() = Train the model on our training data
    # Model learns: "Given these features, predict this target"
    model.fit(X_train, y_train)
    print("      ✓ Model trained")
    
    # ----------------------------------------------------------
    # STEP 7: Evaluate the model
    # ----------------------------------------------------------
    # Test the model on data it hasn't seen before
    
    print("\n[5/5] Evaluating model...")
    
    # predict() = Use trained model to make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)   # % of correct predictions
    precision = precision_score(y_test, y_pred) # Of predicted "Yes", how many correct?
    recall = recall_score(y_test, y_pred)       # Of actual "Yes", how many caught?
    f1 = f1_score(y_test, y_pred)               # Balance of precision and recall
    
    # Log metrics to MLflow (in addition to autolog)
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
    
    print("\n🎉 Training complete! Model and metrics logged to MLflow.\n")


# ============================================================
# RUN THE SCRIPT
# ============================================================
# This runs main() when you execute: python train.py

if __name__ == "__main__":
    main()
