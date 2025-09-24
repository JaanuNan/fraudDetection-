import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from mlflow.tracking import MlflowClient
import streamlit as st
import mlflow.exceptions
import plotly.express as px
import plotly.graph_objects as go

class FraudDetectionPredictor:
    def __init__(self):
        self.model = None
        self.model_name = None
        self.model_version = None
        self.load_production_model()

    def load_production_model(self):
        client = MlflowClient()
        for name in ["Fraud_XGBoost", "Fraud_RandomForest", "Fraud_LogisticRegression"]:
            try:
                versions = client.get_latest_versions(name, stages=["Production"])
                if versions:
                    model_uri = f"models:/{versions[0].name}/{versions[0].current_stage}"
                    if "XGBoost" in versions[0].name:
                        self.model = mlflow.xgboost.load_model(model_uri)
                    else:
                        self.model = mlflow.sklearn.load_model(model_uri)
                    self.model_name = versions[0].name
                    self.model_version = versions[0].version
                    print(f"✅ Loaded production model: {self.model_name} v{self.model_version}")
                    return
            except mlflow.exceptions.MlflowException:
                continue
        print("⚠️ No production model found. Please train and register a model first.")
        self.model = None

    def predict(self, df):
        if self.model is None:
            raise ValueError("No model loaded. Please train a model first.")
        pred = self.model.predict(df)
        proba = self.model.predict_proba(df)[:, 1]
        return {
            'prediction': pred[0],
            'probability': proba[0],
            'is_fraud': bool(pred[0]),
            'fraud_confidence': float(proba[0]),
            'model_name': self.model_name,
            'model_version': self.model_version
        }

# ===============================
# MLflow setup
# ===============================
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Fraud_Detection")

# ===============================
# Generate synthetic fraud detection data
# ===============================
@st.cache_data
def generate_fraud_data(n_samples=10000):
    np.random.seed(42)
    data = {
        'transaction_amount': np.random.exponential(100, n_samples),
        'user_history_days': np.random.randint(1, 365, n_samples),
        'time_of_day': np.random.randint(0, 24, n_samples),
        'location_mismatch': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'device_risk_score': np.random.uniform(0, 1, n_samples),
        'ip_risk_score': np.random.uniform(0, 1, n_samples),
        'previous_chargebacks': np.random.poisson(0.1, n_samples)
    }
    df = pd.DataFrame(data)
    fraud_prob = (
        0.3 * (df['transaction_amount'] > 500) +
        0.2 * (df['location_mismatch'] == 1) +
        0.4 * (df['device_risk_score'] > 0.8) +
        0.3 * (df['ip_risk_score'] > 0.7) +
        0.5 * (df['previous_chargebacks'] > 0)
    )
    df['is_fraud'] = np.random.binomial(1, fraud_prob.clip(0, 0.9))
    return df

fraud_data = generate_fraud_data()
X = fraud_data.drop('is_fraud', axis=1)
y = fraud_data['is_fraud']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# ===============================
# Training & Logging
# ===============================
def train_and_log_model(model, model_name, params, X_train, y_train, X_test, y_test):
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        auc_score = roc_auc_score(y_test, y_pred_proba)
        report = classification_report(y_test, y_pred, output_dict=True)['1']
        mlflow.log_metrics({
            'auc_score': auc_score,
            'precision': report['precision'],
            'recall': report['recall'],
            'f1_score': report['f1-score']
        })
        if hasattr(model, 'save_model'):
            mlflow.xgboost.log_model(model, "model", registered_model_name=f"Fraud_{model_name}")
        else:
            mlflow.sklearn.log_model(model, "model", registered_model_name=f"Fraud_{model_name}")
        return {
            'model_name': model_name,
            'auc_score': auc_score,
            'precision': report['precision'],
            'recall': report['recall'],
            'f1_score': report['f1-score'],
            'model': model
        }

# ===============================
# Registry Management
# ===============================
def manage_model_registry():
    client = MlflowClient()
    registered_models = client.search_registered_models()
    best_model_name = None
    best_auc = 0
    
    for model_info in registered_models:
        try:
            latest_version = client.get_latest_versions(model_info.name, stages=["None"])[0]
            run = mlflow.get_run(latest_version.run_id)
            auc_score = run.data.metrics.get('auc_score', 0)
            if auc_score > best_auc:
                best_auc = auc_score
                best_model_name = model_info.name
        except:
            continue
    
    for model_info in registered_models:
        try:
            latest_version = client.get_latest_versions(model_info.name, stages=["None"])[0]
            if model_info.name == best_model_name:
                client.transition_model_version_stage(model_info.name, latest_version.version, stage="Production")
            else:
                client.transition_model_version_stage(model_info.name, latest_version.version, stage="Staging")
        except:
            continue
    return best_model_name

# ===============================
# Dashboard Functions
# ===============================
@st.cache_data(ttl=300)  # Cache for 5 minutes
def get_model_registry_status():
    client = MlflowClient()
    production_models = []
    staging_models = []
    
    for model_name in ["Fraud_LogisticRegression", "Fraud_RandomForest", "Fraud_XGBoost"]:
        try:
            prod_versions = client.get_latest_versions(model_name, stages=["Production"])
            for version in prod_versions:
                run = mlflow.get_run(version.run_id)
                production_models.append({
                    'name': version.name.replace('Fraud_', ''),
                    'version': version.version,
                    'metrics': run.data.metrics,
                    'stage': 'Production',
                    'run_id': version.run_id
                })
                
            staging_versions = client.get_latest_versions(model_name, stages=["Staging"])
            for version in staging_versions:
                run = mlflow.get_run(version.run_id)
                staging_models.append({
                    'name': version.name.replace('Fraud_', ''),
                    'version': version.version,
                    'metrics': run.data.metrics,
                    'stage': 'Staging',
                    'run_id': version.run_id
                })
        except Exception as e:
            continue
    
    return production_models, staging_models

def create_performance_chart():
    production_models, staging_models = get_model_registry_status()
    all_models = production_models + staging_models
    
    if not all_models:
        return None
    
    model_names = [m['name'] for m in all_models]
    auc_scores = [m['metrics'].get('auc_score', 0) for m in all_models]
    f1_scores = [m['metrics'].get('f1_score', 0) for m in all_models]
    stages = [m['stage'] for m in all_models]
    
    # Create subplot
    fig = go.Figure()
    
    # Add AUC scores
    fig.add_trace(go.Bar(
        name='AUC Score',
        x=model_names,
        y=auc_scores,
        marker_color=['#28a745' if stage == 'Production' else '#ffc107' for stage in stages],
        text=[f'{score:.3f}' for score in auc_scores],
        textposition='auto'
    ))
    
    fig.update_layout(
        title="Model Performance Comparison (AUC Score)",
        xaxis_title="Model",
        yaxis_title="AUC Score",
        yaxis=dict(range=[0, 1])
    )
    
    return fig

def create_confusion_matrix_plot(model_name):
    client = MlflowClient()
    try:
        model_versions = client.get_latest_versions(f"Fraud_{model_name}", stages=["Production", "Staging"])
        if not model_versions:
            return None
            
        model_uri = f"models:/{model_versions[0].name}/{model_versions[0].current_stage}"
        
        if "XGBoost" in model_versions[0].name:
            model = mlflow.xgboost.load_model(model_uri)
        else:
            model = mlflow.sklearn.load_model(model_uri)
            
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Legitimate', 'Fraud'],
                   yticklabels=['Legitimate', 'Fraud'],
                   ax=ax)
        ax.set_title(f'Confusion Matrix - {model_name}')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
        return fig
        
    except Exception as e:
        st.error(f"Error creating confusion matrix: {e}")
        return None

def get_historical_comparison():
    experiments = mlflow.search_experiments()
    historical_data = []
    
    for exp in experiments:
        if exp.name == "Fraud_Detection":
            runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
            
            for _, run in runs.iterrows():
                if pd.notna(run.get('metrics.auc_score')):
                    historical_data.append({
                        'run_id': run['run_id'],
                        'model_name': run.get('tags.mlflow.runName', 'Unknown'),
                        'auc_score': run.get('metrics.auc_score', 0),
                        'f1_score': run.get('metrics.f1_score', 0),
                        'timestamp': run['start_time']
                    })
    
    return pd.DataFrame(historical_data)

def create_historical_trend_chart():
    historical_df = get_historical_comparison()
    
    if historical_df.empty:
        return None
    
    historical_df['timestamp'] = pd.to_datetime(historical_df['timestamp'])
    historical_df = historical_df.sort_values('timestamp')
    
    fig = go.Figure()
    
    for model in historical_df['model_name'].unique():
        model_data = historical_df[historical_df['model_name'] == model]
        fig.add_trace(go.Scatter(
            x=model_data['timestamp'],
            y=model_data['auc_score'],
            mode='lines+markers',
            name=model,
            line=dict(width=2)
        ))
    
    fig.update_layout(
        title='Historical Model Performance (AUC Score)',
        xaxis_title='Timestamp',
        yaxis_title='AUC Score',
        yaxis=dict(range=[0, 1])
    )
    
    return fig

# ===============================
# Streamlit UI
# ===============================
st.set_page_config(page_title="Fraud Detection Dashboard", page_icon="🕵️", layout="wide")

st.title("🕵️ Fraud Detection Model Dashboard")
st.write("Monitor, manage and test fraud detection models across different environments")

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None

# Sidebar with dataset info
with st.sidebar:
    st.header("📊 Dataset Information")
    st.metric("Total Samples", len(fraud_data))
    st.metric("Fraud Rate", f"{fraud_data['is_fraud'].mean():.2%}")
    st.write("**Features:**")
    for col in X.columns:
        st.write(f"• {col}")
    
    st.header("🕒 Last Updated")
    st.write(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Model Monitoring", "🔍 Model Analysis", "🎯 Fraud Prediction", "📈 Historical Trends", "🔄 Model Management"])

with tab1:
    st.subheader("Model Registry Status")
    
    if st.button("🔄 Refresh Dashboard"):
        st.cache_data.clear()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🚀 Production Environment")
        production_models, staging_models = get_model_registry_status()
        
        if production_models:
            for model in production_models:
                with st.container():
                    st.success(f"✅ **{model['name']}** v{model['version']}")
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("AUC", f"{model['metrics'].get('auc_score', 0):.4f}")
                    col_b.metric("F1", f"{model['metrics'].get('f1_score', 0):.4f}")
                    col_c.metric("Precision", f"{model['metrics'].get('precision', 0):.4f}")
                    st.caption(f"Run ID: {model['run_id'][:8]}...")
        else:
            st.warning("No models in production")
    
    with col2:
        st.subheader("⚡ Staging Environment")
        
        if staging_models:
            for model in staging_models:
                with st.container():
                    st.info(f"🔄 **{model['name']}** v{model['version']}")
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("AUC", f"{model['metrics'].get('auc_score', 0):.4f}")
                    col_b.metric("F1", f"{model['metrics'].get('f1_score', 0):.4f}")
                    col_c.metric("Precision", f"{model['metrics'].get('precision', 0):.4f}")
                    st.caption(f"Run ID: {model['run_id'][:8]}...")
        else:
            st.warning("No models in staging")
    
    # Performance comparison chart
    st.subheader("📊 Performance Comparison")
    perf_chart = create_performance_chart()
    if perf_chart:
        st.plotly_chart(perf_chart, use_container_width=True)
    else:
        st.info("No models available for comparison. Train models first.")
    
    # Training section
    st.subheader("🎯 Train Initial Models")
    if st.button("Train All Models", type="primary"):
        with st.spinner("Training models..."):
            progress_bar = st.progress(0)
            
            # Train models
            models_to_train = [
                ('LogisticRegression', LogisticRegression(C=1.0, penalty='l2', solver='liblinear'), {'C': 1.0}),
                ('RandomForest', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42), {'n_estimators': 100}),
                ('XGBoost', XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42), {'n_estimators': 100})
            ]
            
            results = []
            for i, (model_name, model, params) in enumerate(models_to_train):
                result = train_and_log_model(model, model_name, params, X_train, y_train, X_test, y_test)
                results.append(result)
                progress_bar.progress((i + 1) / len(models_to_train))
            
            best = manage_model_registry()
            st.session_state.predictor = FraudDetectionPredictor()
            
            st.success(f"✅ Training complete! Best model: {best}")
            st.balloons()
            st.rerun()

with tab2:
    st.subheader("🔍 Model Analysis")
    
    model_selector = st.selectbox(
        "Select Model for Analysis",
        ["LogisticRegression", "RandomForest", "XGBoost"],
        index=2
    )
    
    confusion_fig = create_confusion_matrix_plot(model_selector)
    if confusion_fig:
        st.pyplot(confusion_fig)
    else:
        st.warning(f"No trained {model_selector} model found. Please train models first.")

with tab3:
    st.subheader("🎯 Test Fraud Detection")
    
    if st.session_state.predictor is None or st.session_state.predictor.model is None:
        st.warning("⚠️ No model available for prediction. Please train models first in the 'Model Monitoring' tab.")
    else:
        st.info(f"**Using model:** {st.session_state.predictor.model_name} v{st.session_state.predictor.model_version}")
        
        with st.container():
            col1, col2 = st.columns(2)
            
            with col1:
                amount = st.number_input("Transaction Amount ($)", value=150.0, min_value=0.0)
                history_days = st.number_input("User History (days)", value=180, min_value=1, max_value=365)
                time_of_day = st.slider("Time of Day (0-23)", 0, 23, 14)
                location_mismatch = st.radio("Location Mismatch", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            
            with col2:
                device_risk = st.slider("Device Risk Score", 0.0, 1.0, 0.3)
                ip_risk = st.slider("IP Risk Score", 0.0, 1.0, 0.2)
                chargebacks = st.number_input("Previous Chargebacks", value=0, min_value=0)
        
        if st.button("🔍 Predict Fraud Risk", type="primary"):
            input_df = pd.DataFrame([{
                'transaction_amount': float(amount),
                'user_history_days': int(history_days),
                'time_of_day': int(time_of_day),
                'location_mismatch': int(location_mismatch),
                'device_risk_score': float(device_risk),
                'ip_risk_score': float(ip_risk),
                'previous_chargebacks': int(chargebacks)
            }])
            
            try:
                result = st.session_state.predictor.predict(input_df)
                
                # Display results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Fraud Confidence", f"{result['fraud_confidence']*100:.1f}%")
                
                with col2:
                    if result['is_fraud']:
                        st.error("🔴 FRAUD DETECTED")
                    else:
                        st.success("🟢 LEGITIMATE")
                
                with col3:
                    st.metric("Prediction Score", f"{result['fraud_confidence']:.4f}")
                
                # Risk level indicator
                if result['fraud_confidence'] > 0.7:
                    st.error("⚠️ **HIGH RISK** - Review immediately")
                elif result['fraud_confidence'] > 0.3:
                    st.warning("⚠️ **MEDIUM RISK** - Monitor closely")
                else:
                    st.success("✅ **LOW RISK** - Likely legitimate")
                    
            except Exception as e:
                st.error(f"Prediction failed: {str(e)}")

with tab4:
    st.subheader("📈 Historical Performance Trends")
    
    historical_chart = create_historical_trend_chart()
    if historical_chart:
        st.plotly_chart(historical_chart, use_container_width=True)
        
        # Show historical data table
        historical_df = get_historical_comparison()
        if not historical_df.empty:
            st.subheader("📋 Training History")
            historical_df_display = historical_df.copy()
            historical_df_display['timestamp'] = historical_df_display['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
            st.dataframe(historical_df_display[['model_name', 'auc_score', 'f1_score', 'timestamp']], use_container_width=True)
    else:
        st.info("No historical data available. Train some models to see trends.")

with tab5:
    st.subheader("🔄 Model Management & Retraining")
    
    st.info("Retrain all models with updated hyperparameters and automatically promote the best performer to production.")
    
    if st.button("🚀 Retrain All Models", type="primary"):
        with st.spinner("Retraining models with updated parameters..."):
            progress_bar = st.progress(0)
            
            new_models_to_train = [
                ('LogisticRegression', LogisticRegression(C=0.8, penalty='l2', solver='liblinear'), {'C': 0.8}),
                ('RandomForest', RandomForestClassifier(n_estimators=120, max_depth=12, random_state=42), {'n_estimators': 120}),
                ('XGBoost', XGBClassifier(n_estimators=150, max_depth=8, learning_rate=0.08, random_state=42), {'n_estimators': 150})
            ]
            
            results = []
            for i, (model_name, model, params) in enumerate(new_models_to_train):
                result = train_and_log_model(model, model_name, params, X_train, y_train, X_test, y_test)
                results.append(result)
                progress_bar.progress((i + 1) / len(new_models_to_train))
            
            best = manage_model_registry()
            st.session_state.predictor = FraudDetectionPredictor()
            
            st.success(f"✅ Models retrained successfully! Best model promoted to production: {best}")
            st.balloons()
    
    # Show current model info
    if st.session_state.predictor is not None and st.session_state.predictor.model is not None:
        st.success(f"**Current Production Model:** {st.session_state.predictor.model_name} v{st.session_state.predictor.model_version}")
    else:
        st.warning("No production model currently loaded")

# Footer
st.markdown("---")
st.markdown("**Fraud Detection ML Pipeline** - Real-time monitoring and management dashboard")