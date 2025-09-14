"""
Zero-Human ML Agent - Autonomous Data Scientist
PhD-Level Multi-Team Effort ML Platform
Main entry point for the application
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os
import logging
import time
from datetime import datetime
import json

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Core modules
from src.core import DataHandler, DataCleaner, DataValidator
from src.features import FeatureEngineer
from src.models import ModelSelector, AdvancedModelSelector, ExplainabilityEngine
from src.visualization import DashboardBuilder, AdvancedVisualizer
from src.utils import ReportGenerator, get_config, ConfigManager
from src.monitoring import ml_agent_monitor, PerformanceProfiler

def main():
    st.set_page_config(
        page_title="Zero-Human ML Agent - PhD Platform",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🤖 Zero-Human ML Agent")
    st.markdown("**PhD-Level Autonomous Data Scientist Platform - Enterprise-Grade ML Automation**")
    
    # Initialize advanced components
    config_manager = ConfigManager()
    config = config_manager.get_config()
    
    # Initialize session state with advanced features
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'cleaned_data' not in st.session_state:
        st.session_state.cleaned_data = None
    if 'features' not in st.session_state:
        st.session_state.features = None
    if 'model_results' not in st.session_state:
        st.session_state.model_results = None
    if 'explanations' not in st.session_state:
        st.session_state.explanations = None
    if 'validation_result' not in st.session_state:
        st.session_state.validation_result = None
    if 'advanced_models' not in st.session_state:
        st.session_state.advanced_models = None
    if 'performance_metrics' not in st.session_state:
        st.session_state.performance_metrics = None
    if 'config' not in st.session_state:
        st.session_state.config = config
    
    # Sidebar for data upload
    with st.sidebar:
        st.header("📁 Data Input")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload your CSV file",
            type=['csv'],
            help="Upload a CSV file to get started with automated ML analysis"
        )
        
        # API endpoint input
        st.subheader("Or provide API endpoint")
        api_url = st.text_input("API URL", placeholder="https://api.example.com/data")
        api_key = st.text_input("API Key (optional)", type="password")
        
        if st.button("🔍 Analyze Data", type="primary"):
            if uploaded_file is not None:
                process_uploaded_file(uploaded_file)
            elif api_url:
                process_api_data(api_url, api_key)
            else:
                st.error("Please upload a file or provide an API URL")
    
    # Main content area
    if st.session_state.data is not None:
        display_results()
    else:
        display_welcome()

def process_uploaded_file(uploaded_file):
    """Process uploaded CSV file"""
    try:
        with st.spinner("📊 Loading and analyzing data..."):
            # Initialize data handler
            data_handler = DataHandler()
            
            # Load data
            data = data_handler.load_csv(uploaded_file)
            st.session_state.data = data
            
            # Auto-analyze data
            analysis = data_handler.analyze_data(data)
            st.session_state.data_analysis = analysis
            
            st.success("✅ Data loaded successfully!")
            
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")

def process_api_data(api_url, api_key):
    """Process data from API endpoint"""
    try:
        with st.spinner("🌐 Fetching data from API..."):
            data_handler = DataHandler()
            data = data_handler.load_from_api(api_url, api_key)
            st.session_state.data = data
            st.success("✅ Data loaded from API!")
    except Exception as e:
        st.error(f"❌ Error loading from API: {str(e)}")

def display_welcome():
    """Display welcome screen with instructions"""
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 🎯 What this does
        - **Auto-cleans** your messy data
        - **Finds patterns** automatically  
        - **Picks the best model**
        - **Explains everything**
        """)
    
    with col2:
        st.markdown("""
        ### 📈 Supported Data Types
        - **Classification** (predict categories)
        - **Regression** (predict numbers)
        - **Clustering** (find groups)
        - **Time series** (forecasting)
        """)
    
    with col3:
        st.markdown("""
        ### 🚀 Quick Start
        1. Upload a CSV file
        2. Let AI analyze it
        3. View insights & predictions
        4. Download reports
        """)
    
    # Sample data section
    st.markdown("---")
    st.subheader("📋 Try with Sample Data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🏦 Loan Default Dataset", use_container_width=True):
            load_sample_data("loan_default")
    
    with col2:
        if st.button("🏠 House Price Dataset", use_container_width=True):
            load_sample_data("house_prices")
    
    with col3:
        if st.button("🛒 Customer Segmentation", use_container_width=True):
            load_sample_data("customer_segmentation")

def load_sample_data(dataset_type):
    """Load sample dataset for demonstration"""
    try:
        with st.spinner("📊 Loading sample data..."):
            data_handler = DataHandler()
            data = data_handler.load_sample_data(dataset_type)
            st.session_state.data = data
            st.session_state.data_analysis = data_handler.analyze_data(data)
            st.success(f"✅ Sample {dataset_type} data loaded!")
    except Exception as e:
        st.error(f"❌ Error loading sample data: {str(e)}")

def display_results():
    """Display analysis results and dashboard"""
    if st.session_state.data is None:
        return
    
    # Create advanced tabs for different views
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
        "📊 Data Overview", 
        "🔍 Data Validation", 
        "🧹 Data Cleaning", 
        "🔧 Feature Engineering", 
        "🤖 Advanced Modeling", 
        "💡 Explainability", 
        "📈 Advanced Dashboard", 
        "⚙️ Configuration",
        "📊 Performance Monitoring"
    ])
    
    with tab1:
        display_data_overview()
    
    with tab2:
        display_data_validation()
    
    with tab3:
        display_data_cleaning()
    
    with tab4:
        display_feature_engineering()
    
    with tab5:
        display_advanced_modeling()
    
    with tab6:
        display_explainability()
    
    with tab7:
        display_advanced_dashboard()
    
    with tab8:
        display_configuration()
    
    with tab9:
        display_performance_monitoring()

def display_data_overview():
    """Display data overview and basic statistics"""
    st.subheader("📊 Data Overview")
    
    data = st.session_state.data
    analysis = st.session_state.get('data_analysis', {})
    
    # Basic info
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Rows", f"{len(data):,}")
    
    with col2:
        st.metric("Columns", len(data.columns))
    
    with col3:
        missing_pct = (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
        st.metric("Missing Data", f"{missing_pct:.1f}%")
    
    with col4:
        if 'problem_type' in analysis:
            st.metric("Problem Type", analysis['problem_type'])
    
    # Data preview
    st.subheader("📋 Data Preview")
    st.dataframe(data.head(10), use_container_width=True)
    
    # Data types
    st.subheader("🔍 Data Types")
    dtype_df = pd.DataFrame({
        'Column': data.columns,
        'Type': data.dtypes,
        'Non-Null Count': data.count(),
        'Null Count': data.isnull().sum()
    })
    st.dataframe(dtype_df, use_container_width=True)

def display_data_cleaning():
    """Display data cleaning process and results"""
    st.subheader("🧹 Data Cleaning Process")
    
    if st.button("🔧 Start Data Cleaning", type="primary"):
        with st.spinner("🧹 Cleaning data..."):
            try:
                cleaner = DataCleaner()
                cleaned_data = cleaner.clean_data(st.session_state.data)
                st.session_state.cleaned_data = cleaned_data
                st.success("✅ Data cleaning completed!")
            except Exception as e:
                st.error(f"❌ Error during cleaning: {str(e)}")
    
    if st.session_state.cleaned_data is not None:
        st.subheader("✅ Cleaning Results")
        
        original_data = st.session_state.data
        cleaned_data = st.session_state.cleaned_data
        
        # Compare before/after
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Before Cleaning**")
            st.dataframe(original_data.head())
        
        with col2:
            st.markdown("**After Cleaning**")
            st.dataframe(cleaned_data.head())
        
        # Cleaning report
        st.subheader("📋 Cleaning Report")
        cleaner = DataCleaner()
        report = cleaner.generate_cleaning_report(original_data, cleaned_data)
        st.json(report)

def display_feature_analysis():
    """Display feature engineering and analysis"""
    st.subheader("🔍 Feature Analysis")
    
    if st.session_state.cleaned_data is None:
        st.warning("⚠️ Please clean the data first")
        return
    
    if st.button("🔧 Start Feature Engineering", type="primary"):
        with st.spinner("🔧 Engineering features..."):
            try:
                engineer = FeatureEngineer()
                features = engineer.engineer_features(st.session_state.cleaned_data)
                st.session_state.features = features
                st.success("✅ Feature engineering completed!")
            except Exception as e:
                st.error(f"❌ Error during feature engineering: {str(e)}")
    
    if st.session_state.features is not None:
        st.subheader("✅ Feature Engineering Results")
        
        features = st.session_state.features
        
        # Feature importance
        if 'feature_importance' in features:
            st.subheader("📊 Feature Importance")
            importance_df = pd.DataFrame({
                'Feature': features['feature_importance'].index,
                'Importance': features['feature_importance'].values
            }).sort_values('Importance', ascending=False)
            
            st.dataframe(importance_df.head(10))
            
            # Plot feature importance
            import plotly.express as px
            fig = px.bar(importance_df.head(10), x='Importance', y='Feature', 
                        orientation='h', title="Top 10 Most Important Features")
            st.plotly_chart(fig, use_container_width=True)

def display_model_results():
    """Display model training and results"""
    st.subheader("🤖 Model Training & Results")
    
    if st.session_state.features is None:
        st.warning("⚠️ Please complete feature engineering first")
        return
    
    if st.button("🚀 Start Model Training", type="primary"):
        with st.spinner("🤖 Training models..."):
            try:
                selector = ModelSelector()
                results = selector.train_and_evaluate(st.session_state.features)
                st.session_state.model_results = results
                st.success("✅ Model training completed!")
            except Exception as e:
                st.error(f"❌ Error during model training: {str(e)}")
    
    if st.session_state.model_results is not None:
        st.subheader("✅ Model Results")
        
        results = st.session_state.model_results
        
        # Model leaderboard
        if 'leaderboard' in results:
            st.subheader("🏆 Model Leaderboard")
            leaderboard_df = pd.DataFrame(results['leaderboard'])
            st.dataframe(leaderboard_df, use_container_width=True)
        
        # Best model details
        if 'best_model' in results:
            st.subheader("🥇 Best Model")
            best_model = results['best_model']
            st.write(f"**Model:** {best_model['name']}")
            st.write(f"**Score:** {best_model['score']:.4f}")
            st.write(f"**Parameters:** {best_model['params']}")

def display_dashboard():
    """Display interactive dashboard"""
    st.subheader("📈 Interactive Dashboard")
    
    if st.session_state.model_results is None:
        st.warning("⚠️ Please complete model training first")
        return
    
    try:
        dashboard = DashboardBuilder()
        dashboard.build_dashboard(st.session_state)
    except Exception as e:
        st.error(f"❌ Error building dashboard: {str(e)}")

def display_data_validation():
    """Display data validation results"""
    st.subheader("🔍 Data Validation & Quality Assessment")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload data first")
        return
    
    if st.button("🔍 Start Data Validation", type="primary"):
        with st.spinner("🔍 Validating data quality..."):
            try:
                validator = DataValidator()
                validation_result = validator.validate_dataset(
                    st.session_state.data, 
                    st.session_state.data_analysis.get('target_column')
                )
                st.session_state.validation_result = validation_result
                st.success("✅ Data validation completed!")
            except Exception as e:
                st.error(f"❌ Error during validation: {str(e)}")
    
    if st.session_state.validation_result is not None:
        result = st.session_state.validation_result
        
        # Display validation score
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Validation Score", f"{result.score:.2f}")
        with col2:
            st.metric("Valid", "✅ Yes" if result.is_valid else "❌ No")
        with col3:
            st.metric("Issues Found", len(result.issues))
        
        # Display issues and warnings
        if result.issues:
            st.subheader("🚨 Issues")
            for issue in result.issues:
                st.error(f"• {issue}")
        
        if result.warnings:
            st.subheader("⚠️ Warnings")
            for warning in result.warnings:
                st.warning(f"• {warning}")
        
        if result.recommendations:
            st.subheader("💡 Recommendations")
            for rec in result.recommendations:
                st.info(f"• {rec}")

def display_feature_engineering():
    """Display feature engineering results"""
    st.subheader("🔧 Advanced Feature Engineering")
    
    if st.session_state.cleaned_data is None:
        st.warning("⚠️ Please clean the data first")
        return
    
    if st.button("🔧 Start Advanced Feature Engineering", type="primary"):
        with st.spinner("🔧 Engineering features..."):
            try:
                engineer = FeatureEngineer()
                features = engineer.engineer_features(st.session_state.cleaned_data)
                st.session_state.features = features
                st.success("✅ Feature engineering completed!")
            except Exception as e:
                st.error(f"❌ Error during feature engineering: {str(e)}")
    
    if st.session_state.features is not None:
        features = st.session_state.features
        
        # Display feature engineering summary
        st.subheader("✅ Feature Engineering Summary")
        summary = features.get('engineering_log', [])
        for log_entry in summary:
            st.info(f"• {log_entry}")

def display_advanced_modeling():
    """Display advanced modeling results"""
    st.subheader("🤖 Advanced Model Training & Optimization")
    
    if st.session_state.features is None:
        st.warning("⚠️ Please complete feature engineering first")
        return
    
    if st.button("🚀 Start Advanced Model Training", type="primary"):
        with st.spinner("🤖 Training advanced models with hyperparameter optimization..."):
            try:
                selector = AdvancedModelSelector()
                results = selector.comprehensive_model_evaluation(
                    st.session_state.features['data'],
                    st.session_state.features['data'][st.session_state.data_analysis['target_column']],
                    st.session_state.data_analysis['problem_type']
                )
                st.session_state.advanced_models = results
                st.success("✅ Advanced model training completed!")
            except Exception as e:
                st.error(f"❌ Error during model training: {str(e)}")

def display_explainability():
    """Display explainability results"""
    st.subheader("💡 Model Explainability & Interpretability")
    
    if st.session_state.advanced_models is None:
        st.warning("⚠️ Please complete model training first")
        return
    
    st.info("💡 Explainability features will be available after model training")

def display_advanced_dashboard():
    """Display advanced dashboard with visualizations"""
    st.subheader("📈 Advanced Analytics Dashboard")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload data first")
        return
    
    try:
        visualizer = AdvancedVisualizer()
        
        # Create comprehensive dashboard
        dashboard = visualizer.create_data_overview_dashboard(
            st.session_state.data,
            st.session_state.data_analysis.get('target_column')
        )
        
        st.plotly_chart(dashboard, use_container_width=True)
        
    except Exception as e:
        st.error(f"❌ Error creating dashboard: {str(e)}")

def display_configuration():
    """Display configuration management"""
    st.subheader("⚙️ System Configuration")
    
    config = st.session_state.config
    
    # Data configuration
    with st.expander("📊 Data Configuration"):
        st.write(f"Max Missing Threshold: {config.data.max_missing_threshold}")
        st.write(f"Outlier Method: {config.data.outlier_method}")
        st.write(f"Correlation Threshold: {config.data.correlation_threshold}")
        st.write(f"Scaling Method: {config.data.scaling_method}")
    
    # Feature configuration
    with st.expander("🔧 Feature Configuration"):
        st.write(f"Enable Polynomial Features: {config.features.enable_polynomial_features}")
        st.write(f"Enable Interaction Features: {config.features.enable_interaction_features}")
        st.write(f"Max Features: {config.features.max_features}")
        st.write(f"Feature Selection Method: {config.features.feature_selection_method}")
    
    # Model configuration
    with st.expander("🤖 Model Configuration"):
        st.write(f"Enable Hyperparameter Optimization: {config.models.enable_hyperparameter_optimization}")
        st.write(f"Optimization Trials: {config.models.optimization_trials}")
        st.write(f"CV Folds: {config.models.cv_folds}")
        st.write(f"Test Size: {config.models.test_size}")

def display_performance_monitoring():
    """Display performance monitoring"""
    st.subheader("📊 Performance Monitoring & Metrics")
    
    try:
        report = ml_agent_monitor.get_comprehensive_report()
        
        # Display performance metrics
        if 'performance' in report:
            perf = report['performance']
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Operations", perf.get('total_operations', 0))
            with col2:
                st.metric("Success Rate", f"{perf.get('success_rate', 0):.1%}")
            with col3:
                st.metric("Avg Duration", f"{perf.get('average_duration', 0):.2f}s")
            with col4:
                st.metric("Peak Memory", f"{perf.get('peak_memory_usage', 0):.1f}MB")
        
        # Display system metrics
        if 'system' in report:
            sys_metrics = report['system']
            st.subheader("🖥️ System Metrics")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("CPU Usage", f"{sys_metrics.get('current_cpu', 0):.1f}%")
            with col2:
                st.metric("Memory Usage", f"{sys_metrics.get('current_memory', 0):.1f}%")
            with col3:
                st.metric("Monitoring Duration", f"{sys_metrics.get('monitoring_duration', 0):.1f}s")
    
    except Exception as e:
        st.error(f"❌ Error retrieving metrics: {str(e)}")

if __name__ == "__main__":
    main()
