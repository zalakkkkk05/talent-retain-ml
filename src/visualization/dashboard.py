"""
Interactive Streamlit Dashboard - OPTIMIZED MODEL
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Page config
st.set_page_config(
    page_title="TalentRetain ML Platform",
    page_icon="👥",
    layout="wide"
)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("./data/raw/employee_attrition.csv")
    return df

@st.cache_data
def train_models(df):
    columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
    df_clean = df.drop(columns=[c for c in columns_to_drop if c in df.columns])
    
    X = df_clean.drop('Attrition', axis=1)
    y = df_clean['Attrition'].map({'Yes': 1, 'No': 0})
    
    feature_names = X.columns.tolist()
    
    for column in X.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X[column] = le.fit_transform(X[column])
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # OPTIMIZED MODEL: More trees, deeper, lower threshold
    model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)
    model.fit(X_train, y_train)
    
    # Baseline predictions (50% threshold)
    y_pred_baseline = model.predict(X_test)
    
    # Optimized predictions (20% threshold)
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred_optimized = (y_proba >= 0.20).astype(int)
    
    # Baseline metrics
    baseline_metrics = {
        'accuracy': accuracy_score(y_test, y_pred_baseline),
        'precision': precision_score(y_test, y_pred_baseline, zero_division=0),
        'recall': recall_score(y_test, y_pred_baseline, zero_division=0),
        'f1': f1_score(y_test, y_pred_baseline, zero_division=0),
        'caught': confusion_matrix(y_test, y_pred_baseline)[1][1]
    }
    
    # Optimized metrics
    optimized_metrics = {
        'accuracy': accuracy_score(y_test, y_pred_optimized),
        'precision': precision_score(y_test, y_pred_optimized, zero_division=0),
        'recall': recall_score(y_test, y_pred_optimized, zero_division=0),
        'f1': f1_score(y_test, y_pred_optimized, zero_division=0),
        'caught': confusion_matrix(y_test, y_pred_optimized)[1][1]
    }
    
    # Feature importance
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Confusion matrices
    cm_baseline = confusion_matrix(y_test, y_pred_baseline)
    cm_optimized = confusion_matrix(y_test, y_pred_optimized)
    
    total_leavers = sum(y_test == 1)
    
    return model, baseline_metrics, optimized_metrics, importance_df, cm_baseline, cm_optimized, total_leavers

# Load and train
df = load_data()
model, baseline_metrics, optimized_metrics, importance_df, cm_baseline, cm_optimized, total_leavers = train_models(df)

# Header
st.title("👥 TalentRetain ML Platform")
st.markdown("### Employee Attrition Prediction Dashboard")
st.markdown("---")

# Model comparison toggle
st.subheader("🔄 Model Comparison")
model_choice = st.radio(
    "Select Model Version:",
    ["Optimized (20% threshold)", "Baseline (50% threshold)"],
    horizontal=True
)

if model_choice == "Optimized (20% threshold)":
    metrics = optimized_metrics
    cm = cm_optimized
    threshold_text = "20%"
else:
    metrics = baseline_metrics
    cm = cm_baseline
    threshold_text = "50%"

st.markdown("---")

# Key metrics
col1, col2, col3, col4, col5 = st.columns(5)

total_employees = len(df)
attrition_count = len(df[df['Attrition'] == 'Yes'])
attrition_rate = attrition_count / total_employees * 100

col1.metric("Total Employees", f"{total_employees:,}")
col2.metric("Attrition Rate", f"{attrition_rate:.1f}%")
col3.metric("Model Accuracy", f"{metrics['accuracy']*100:.1f}%")
col4.metric("Precision", f"{metrics['precision']*100:.1f}%")
col5.metric(
    "Recall", 
    f"{metrics['recall']*100:.1f}%",
    delta=f"+{(optimized_metrics['recall']-baseline_metrics['recall'])*100:.0f}% vs baseline" if model_choice == "Optimized (20% threshold)" else None
)

st.markdown("---")

# Improvement callout
if model_choice == "Optimized (20% threshold)":
    st.success(f"""
    🎯 **Model Improvement Summary**
    - Recall improved from {baseline_metrics['recall']*100:.1f}% to {optimized_metrics['recall']*100:.1f}%
    - Now catching **{optimized_metrics['caught']}** out of **{total_leavers}** employees who leave (was {baseline_metrics['caught']})
    - **{optimized_metrics['caught'] - baseline_metrics['caught']} more at-risk employees** identified!
    """)

# Row 1: Charts
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Attrition Distribution")
    attrition_counts = df['Attrition'].value_counts().reset_index()
    attrition_counts.columns = ['Attrition', 'Count']
    fig = px.pie(attrition_counts, values='Count', names='Attrition',
                 color='Attrition', color_discrete_map={'Yes': '#e74c3c', 'No': '#2ecc71'}, hole=0.4)
    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🏢 Attrition by Department")
    dept_data = df.groupby(['Department', 'Attrition']).size().reset_index(name='Count')
    fig = px.bar(dept_data, x='Department', y='Count', color='Attrition',
                 color_discrete_map={'Yes': '#e74c3c', 'No': '#2ecc71'}, barmode='group')
    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)

# Row 2: Feature Importance & Confusion Matrix
col1, col2 = st.columns(2)

with col1:
    st.subheader("🎯 Top 10 Attrition Factors")
    top_10 = importance_df.head(10)
    fig = px.bar(top_10, x='importance', y='feature', orientation='h',
                 color='importance', color_continuous_scale='RdYlGn_r')
    fig.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader(f"🔍 Model Predictions (Threshold: {threshold_text})")
    fig = px.imshow(cm, labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=['Stayed', 'Left'], y=['Stayed', 'Left'],
                    color_continuous_scale='Blues', text_auto=True)
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# Row 3: Before/After Comparison
st.markdown("---")
st.subheader("📈 Model Performance Comparison")

comparison_data = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
    'Baseline (50%)': [
        baseline_metrics['accuracy']*100,
        baseline_metrics['precision']*100,
        baseline_metrics['recall']*100,
        baseline_metrics['f1']*100
    ],
    'Optimized (20%)': [
        optimized_metrics['accuracy']*100,
        optimized_metrics['precision']*100,
        optimized_metrics['recall']*100,
        optimized_metrics['f1']*100
    ]
})

fig = go.Figure()
fig.add_trace(go.Bar(name='Baseline (50%)', x=comparison_data['Metric'], y=comparison_data['Baseline (50%)'], marker_color='#95a5a6'))
fig.add_trace(go.Bar(name='Optimized (20%)', x=comparison_data['Metric'], y=comparison_data['Optimized (20%)'], marker_color='#3498db'))
fig.update_layout(barmode='group', height=400, yaxis_title='Percentage (%)')
st.plotly_chart(fig, use_container_width=True)

# Filters
st.markdown("---")
st.subheader("🔎 Explore Data by Filters")

col1, col2, col3 = st.columns(3)
with col1:
    dept_filter = st.selectbox("Department", ['All'] + list(df['Department'].unique()))
with col2:
    job_filter = st.selectbox("Job Role", ['All'] + list(df['JobRole'].unique()))
with col3:
    overtime_filter = st.selectbox("OverTime", ['All', 'Yes', 'No'])

filtered_df = df.copy()
if dept_filter != 'All':
    filtered_df = filtered_df[filter