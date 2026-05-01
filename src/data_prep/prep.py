import argparse
import pandas as pd
import numpy as np 
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument ("--data", type=str, help="Path to raw data CSV")
    parser.add_argument("--output", type=str, help= "Path to output folder")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    print("=" * 60)
    print("DATA PREPARATION")
    print("=" * 60)
    
    # Load data
    print("\n[1/4] Loading data...")
    df = pd.read_csv(args.data)
    print(f"      ✓ Loaded {len(df)} rows")

    print("\n[2/4] Cleaning data...")

    columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
    df = df.drop(columns = [c for c in columns_to_drop if c in df.columns])
    print(f"      ✓ Dropped {len(columns_to_drop)} columns")


    X = df.drop('Attrition', axis=1)
    y = df['Attrition'].map({'Yes':1, 'No':0})

    print("\n[3/4] Encoding and scaling...")
    for column in X.select_dtypes(include = ['object']).columns:
        le = LabelEncoder()
        X[column] = le.fit_transform(X[column])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print(f"      ✓ Encoded and scaled {X.shape[1]} features")

    print("\n[4/4] Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size = args.test_size,
        random_state = args.random_state,
        stratify= y
    )
    print(f"      ✓ Train: {len(X_train)}, Test: {len(X_test)}")
    os.makedirs(args.output, exist_ok=True)
    np.save(os.path.join(args.output, "X_train.npy"), X_train)
    np.save(os.path.join(args.output, "X_test.npy"), X_test)
    np.save(os.path.join(args.output, "y_train.npy"), y_train.values)
    np.save(os.path.join(args.output, "y_test.npy"), y_test.values)
    
    print(f"\n✓ Saved prepared data to {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
