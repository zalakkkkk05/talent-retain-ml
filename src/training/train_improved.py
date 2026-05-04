"""
Compare multiple approaches to fix imbalanced data.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def train_and_compare():
    print("=" * 60)
    print("TESTING MULTIPLE APPROACHES")
    print("=" * 60)
    
    # Load data
    print("\n[1/2] Loading data...")
    df = pd.read_csv("./data/raw/employee_attrition.csv")
    
    columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
    df = df.drop(columns=[c for c in columns_to_drop if c in df.columns])
    
    X = df.drop('Attrition', axis=1)
    y = df['Attrition'].map({'Yes': 1, 'No': 0})
    
    for column in X.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X[column] = le.fit_transform(X[column])
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      ✓ Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Store results
    results = []
    
    print("\n[2/2] Testing models...")
    
    # ─────────────────────────────────────────────────────────
    # MODEL 1: Current baseline
    # ─────────────────────────────────────────────────────────
    print("\n   Testing: Baseline (n_estimators=100, max_depth=10)...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results.append({
        'name': 'Baseline',
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'caught': confusion_matrix(y_test, y_pred)[1][1]
    })
    
    # ─────────────────────────────────────────────────────────
    # MODEL 2: More trees, deeper
    # ─────────────────────────────────────────────────────────
    print("   Testing: More trees (n_estimators=200, max_depth=20)...")
    model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results.append({
        'name': 'More Trees',
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'caught': confusion_matrix(y_test, y_pred)[1][1]
    })
    
    # ─────────────────────────────────────────────────────────
    # MODEL 3: Aggressive class weight
    # ─────────────────────────────────────────────────────────
    print("   Testing: Aggressive class weight {0:1, 1:10}...")
    model = RandomForestClassifier(
        n_estimators=200, max_depth=20, random_state=42,
        class_weight={0: 1, 1: 10}  # 10x weight for "Left" class
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results.append({
        'name': 'Weight 1:10',
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'caught': confusion_matrix(y_test, y_pred)[1][1]
    })
    
    # ─────────────────────────────────────────────────────────
    # MODEL 4: Very aggressive class weight
    # ─────────────────────────────────────────────────────────
    print("   Testing: Very aggressive weight {0:1, 1:20}...")
    model = RandomForestClassifier(
        n_estimators=200, max_depth=None, random_state=42,
        class_weight={0: 1, 1: 20}  # 20x weight for "Left" class
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results.append({
        'name': 'Weight 1:20',
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'caught': confusion_matrix(y_test, y_pred)[1][1]
    })
    
    # ─────────────────────────────────────────────────────────
    # MODEL 5: Lower threshold (probability-based)
    # ─────────────────────────────────────────────────────────
    print("   Testing: Lower threshold (predict if >30% chance of leaving)...")
    model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]  # Probability of "Left"
    y_pred = (y_proba >= 0.30).astype(int)  # Lower threshold from 50% to 30%
    results.append({
        'name': 'Threshold 30%',
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'caught': confusion_matrix(y_test, y_pred)[1][1]
    })
    
    # ─────────────────────────────────────────────────────────
    # MODEL 6: Even lower threshold
    # ─────────────────────────────────────────────────────────
    print("   Testing: Even lower threshold (predict if >20% chance)...")
    y_pred = (y_proba >= 0.20).astype(int)
    results.append({
        'name': 'Threshold 20%',
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'caught': confusion_matrix(y_test, y_pred)[1][1]
    })
    
    # ─────────────────────────────────────────────────────────
    # RESULTS TABLE
    # ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RESULTS COMPARISON")
    print("=" * 60)
    
    total_leavers = sum(y_test == 1)
    
    print(f"\n   Total employees who actually left: {total_leavers}")
    print(f"\n   {'Model':<16} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Caught':>8}")
    print("   " + "-" * 66)
    
    for r in results:
        print(f"   {r['name']:<16} {r['accuracy']*100:>9.1f}% {r['precision']*100:>9.1f}% {r['recall']*100:>9.1f}% {r['f1']*100:>9.1f}% {r['caught']:>6}/{total_leavers}")
    
    # Find best recall
    best = max(results, key=lambda x: x['recall'])
    
    print("\n" + "=" * 60)
    print(f"🏆 BEST FOR CATCHING LEAVERS: {best['name']}")
    print("=" * 60)
    print(f"""
    This model catches {best['caught']} out of {total_leavers} employees who leave!
    
    Recall = {best['recall']*100:.1f}% (vs baseline {results[0]['recall']*100:.1f}%)
    
    📊 Business Impact:
       Baseline caught: {results[0]['caught']} employees
       Best model catches: {best['caught']} employees
       Improvement: +{best['caught'] - results[0]['caught']} more at-risk employees identified!
    """)


if __name__ == "__main__":
    train_and_compare()