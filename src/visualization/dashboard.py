"""
Interactive Streamlit Dashboard - OPTIMIZED MODEL with Predictions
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
    
    model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred_baseline = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred_optimized = (y_proba >= 0.20).astype(int)
    
    baseline_metrics = {
        'accuracy': accuracy_score(y_test, y_pred_baseline),
        'precision': precision_score(y_test, y_pred_baseline, zero_division=0),
        'recall': recall_score(y_test, y_pred_baseline, zero_division=0),
        'f1': f1_score(y_test, y_pred_baseline, zero_division=0),
        'caught': confusion_matrix(y_test, y_pred_baseline)[1][1]
    }
    
    optimized_metrics = {
        'accuracy': accuracy_score(y_test, y_pred_optimized),
        'precision': precision_score(y_test, y_pred_optimized, zero_division=0),
        'recall': recall_score(y_test, y_pred_optimized, zero_division=0),
        'f1': f1_score(y_test, y_pred_optimized, zero_division=0),
        'caught': confusion_matrix(y_test, y_pred_optimized)[1][1]
    }
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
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

# Model toggle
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
col5.metric("Recall", f"{metrics['recall']*100:.1f}%")

st.markdown("---")

# Improvement callout
if model_choice == "Optimized (20% threshold)":
    extra = optimized_metrics['caught'] - baseline_metrics['caught']
    st.success(
        f"🎯 Recall: {baseline_metrics['recall']*100:.1f}% → {optimized_metrics['recall']*100:.1f}% | "
        f"Catching {optimized_metrics['caught']} of {total_leavers} leavers | +{extra} more identified!"
    )

# Charts Row 1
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

# Charts Row 2
col1, col2 = st.columns(2)

with col1:
    st.subheader("🎯 Top 10 Attrition Factors")
    top_10 = importance_df.head(10)
    fig = px.bar(top_10, x='importance', y='feature', orientation='h',
                 color='importance', color_continuous_scale='RdYlGn_r')
    fig.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader(f"🔍 Predictions (Threshold: {threshold_text})")
    fig = px.imshow(cm, labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=['Stayed', 'Left'], y=['Stayed', 'Left'],
                    color_continuous_scale='Blues', text_auto=True)
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# Comparison Chart
st.markdown("---")
st.subheader("📈 Model Performance Comparison")

comparison_data = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
    'Baseline': [baseline_metrics['accuracy']*100, baseline_metrics['precision']*100, 
                 baseline_metrics['recall']*100, baseline_metrics['f1']*100],
    'Optimized': [optimized_metrics['accuracy']*100, optimized_metrics['precision']*100,
                  optimized_metrics['recall']*100, optimized_metrics['f1']*100]
})

fig = go.Figure()
fig.add_trace(go.Bar(name='Baseline (50%)', x=comparison_data['Metric'], y=comparison_data['Baseline'], marker_color='#95a5a6'))
fig.add_trace(go.Bar(name='Optimized (20%)', x=comparison_data['Metric'], y=comparison_data['Optimized'], marker_color='#3498db'))
fig.update_layout(barmode='group', height=400, yaxis_title='Percentage (%)')
st.plotly_chart(fig, use_container_width=True)

# ==================== PREDICTION SECTION ====================
st.markdown("---")
st.subheader("🔮 Predict Employee Attrition Risk")
st.markdown("Enter employee details to predict if they're at risk of leaving:")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.slider("Age", 18, 65, 35)
    monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 5000)
    years_at_company = st.slider("Years at Company", 0, 40, 5)
    distance_from_home = st.slider("Distance from Home (miles)", 1, 30, 10)

with col2:
    job_satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4], index=2)
    work_life_balance = st.selectbox("Work-Life Balance", [1, 2, 3, 4], index=2)
    overtime = st.selectbox("Works Overtime?", ["No", "Yes"])
    department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])

with col3:
    education = st.selectbox("Education Level", [1, 2, 3, 4, 5], index=2)
    num_companies_worked = st.slider("Companies Worked", 0, 10, 2)
    total_working_years = st.slider("Total Working Years", 0, 40, 10)
    environment_satisfaction = st.selectbox("Environment Satisfaction", [1, 2, 3, 4], index=2)

if st.button("🔍 Predict Attrition Risk", type="primary"):
    sample_data = {
        'Age': age, 'BusinessTravel': 1, 'DailyRate': 800,
        'Department': ['Human Resources', 'Research & Development', 'Sales'].index(department),
        'DistanceFromHome': distance_from_home, 'Education': education, 'EducationField': 2,
        'EnvironmentSatisfaction': environment_satisfaction, 'Gender': 1, 'HourlyRate': 65,
        'JobInvolvement': 3, 'JobLevel': 2, 'JobRole': 7, 'JobSatisfaction': job_satisfaction,
        'MaritalStatus': 1, 'MonthlyIncome': monthly_income, 'MonthlyRate': 14000,
        'NumCompaniesWorked': num_companies_worked, 'OverTime': 1 if overtime == "Yes" else 0,
        'PercentSalaryHike': 14, 'PerformanceRating': 3, 'RelationshipSatisfaction': 3,
        'StockOptionLevel': 1, 'TotalWorkingYears': total_working_years, 'TrainingTimesLastYear': 3,
        'WorkLifeBalance': work_life_balance, 'YearsAtCompany': years_at_company,
        'YearsInCurrentRole': min(years_at_company, 5), 'YearsSinceLastPromotion': min(years_at_company, 3),
        'YearsWithCurrManager': min(years_at_company, 4)
    }
    
    sample_df = pd.DataFrame([sample_data])
    probability = model.predict_proba(sample_df)[0][1]
    
    st.markdown("---")
    
    if probability >= 0.20:
        st.error(f"⚠️ **HIGH RISK** - {probability*100:.1f}% chance of leaving!")
        st.markdown("**Actions:** Schedule 1-on-1, review compensation, discuss growth opportunities")
    else:
        st.success(f"✅ **LOW RISK** - {probability*100:.1f}% chance of leaving")
        st.markdown("**This employee appears satisfied. Continue regular engagement.**")
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability*100,
        title={'text': "Attrition Risk (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "darkred" if probability >= 0.20 else "green"},
            'steps': [
                {'range': [0, 20], 'color': "lightgreen"},
                {'range': [20, 50], 'color': "yellow"},
                {'range': [50, 100], 'color': "lightcoral"}
            ],
            'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 20}
        }
    ))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "<p>Built with ❤️ using Azure ML SDK v2 | Streamlit | Plotly</p>"
    "<p>TalentRetain ML Platform - Zalak Patel</p></div>",
    unsafe_allow_html=True
)