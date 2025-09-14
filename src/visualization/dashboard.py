"""
Dashboard Module
Builds interactive Streamlit dashboard with visualizations
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional
import warnings
warnings.filterwarnings('ignore')

class DashboardBuilder:
    """Builds interactive dashboard with visualizations"""
    
    def __init__(self):
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                      '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    def build_dashboard(self, session_state: Dict[str, Any]):
        """Build the main dashboard"""
        st.title("📈 Interactive ML Dashboard")
        
        # Create tabs for different views
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Data Overview", 
            "🔍 Feature Analysis", 
            "🤖 Model Performance", 
            "💡 Insights & Explanations",
            "📋 Report"
        ])
        
        with tab1:
            self._build_data_overview_tab(session_state)
        
        with tab2:
            self._build_feature_analysis_tab(session_state)
        
        with tab3:
            self._build_model_performance_tab(session_state)
        
        with tab4:
            self._build_insights_tab(session_state)
        
        with tab5:
            self._build_report_tab(session_state)
    
    def _build_data_overview_tab(self, session_state: Dict[str, Any]):
        """Build data overview tab"""
        st.subheader("📊 Data Overview")
        
        if session_state.get('data') is not None:
            data = session_state['data']
            
            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Rows", f"{len(data):,}")
            
            with col2:
                st.metric("Total Columns", len(data.columns))
            
            with col3:
                missing_pct = (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
                st.metric("Missing Data", f"{missing_pct:.1f}%")
            
            with col4:
                duplicate_pct = (data.duplicated().sum() / len(data)) * 100
                st.metric("Duplicates", f"{duplicate_pct:.1f}%")
            
            # Data types distribution
            st.subheader("📋 Data Types Distribution")
            dtype_counts = data.dtypes.value_counts()
            
            fig = px.pie(
                values=dtype_counts.values, 
                names=dtype_counts.index,
                title="Data Types Distribution",
                color_discrete_sequence=self.colors
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Missing values heatmap
            if data.isnull().any().any():
                st.subheader("🔍 Missing Values Heatmap")
                missing_data = data.isnull().sum().sort_values(ascending=False)
                missing_data = missing_data[missing_data > 0]
                
                if len(missing_data) > 0:
                    fig = px.bar(
                        x=missing_data.values,
                        y=missing_data.index,
                        orientation='h',
                        title="Missing Values by Column",
                        color=missing_data.values,
                        color_continuous_scale='Reds'
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
            
            # Data preview
            st.subheader("👀 Data Preview")
            st.dataframe(data.head(10), use_container_width=True)
            
            # Download button
            csv = data.to_csv(index=False)
            st.download_button(
                label="📥 Download Cleaned Data",
                data=csv,
                file_name="cleaned_data.csv",
                mime="text/csv"
            )
        else:
            st.warning("No data available. Please upload a dataset first.")
    
    def _build_feature_analysis_tab(self, session_state: Dict[str, Any]):
        """Build feature analysis tab"""
        st.subheader("🔍 Feature Analysis")
        
        if session_state.get('features') is not None:
            features = session_state['features']
            
            # Feature importance
            if 'feature_importance' in features and features['feature_importance'] is not None:
                st.subheader("📊 Feature Importance")
                
                importance_df = pd.DataFrame({
                    'Feature': features['feature_importance'].index,
                    'Importance': features['feature_importance'].values
                }).head(15)
                
                fig = px.bar(
                    importance_df,
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title="Top 15 Most Important Features",
                    color='Importance',
                    color_continuous_scale='Viridis'
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
            
            # Feature correlation heatmap
            if 'data' in features:
                data = features['data']
                numerical_cols = data.select_dtypes(include=[np.number]).columns
                
                if len(numerical_cols) > 1:
                    st.subheader("🔥 Feature Correlation Heatmap")
                    
                    # Limit to top 20 features for readability
                    if len(numerical_cols) > 20:
                        # Select top 20 by variance
                        top_features = data[numerical_cols].var().nlargest(20).index
                        corr_data = data[top_features].corr()
                    else:
                        corr_data = data[numerical_cols].corr()
                    
                    fig = px.imshow(
                        corr_data,
                        title="Feature Correlation Matrix",
                        color_continuous_scale='RdBu',
                        aspect="auto"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Feature distribution plots
            if 'data' in features:
                data = features['data']
                numerical_cols = data.select_dtypes(include=[np.number]).columns
                
                if len(numerical_cols) > 0:
                    st.subheader("📈 Feature Distributions")
                    
                    # Select top 6 features for distribution plots
                    top_features = numerical_cols[:6]
                    
                    fig = make_subplots(
                        rows=2, cols=3,
                        subplot_titles=top_features,
                        specs=[[{"secondary_y": False}] * 3] * 2
                    )
                    
                    for i, feature in enumerate(top_features):
                        row = (i // 3) + 1
                        col = (i % 3) + 1
                        
                        fig.add_trace(
                            go.Histogram(x=data[feature], name=feature, showlegend=False),
                            row=row, col=col
                        )
                    
                    fig.update_layout(height=600, title_text="Feature Distribution Plots")
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No feature analysis available. Please run feature engineering first.")
    
    def _build_model_performance_tab(self, session_state: Dict[str, Any]):
        """Build model performance tab"""
        st.subheader("🤖 Model Performance")
        
        if session_state.get('model_results') is not None:
            results = session_state['model_results']
            
            # Model leaderboard
            if 'leaderboard' in results:
                st.subheader("🏆 Model Leaderboard")
                
                leaderboard_df = pd.DataFrame(results['leaderboard'])
                
                # Create performance comparison chart
                fig = px.bar(
                    leaderboard_df,
                    x='model',
                    y='score',
                    title="Model Performance Comparison",
                    color='score',
                    color_continuous_scale='Viridis',
                    error_y='std'
                )
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)
                
                # Detailed leaderboard table
                st.subheader("📋 Detailed Results")
                st.dataframe(leaderboard_df, use_container_width=True)
            
            # Best model details
            if 'best_model' in results and results['best_model']:
                st.subheader("🥇 Best Model Details")
                
                best_model = results['best_model']
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Model Name", best_model['model'])
                    st.metric("Score", f"{best_model['score']:.4f}")
                    st.metric("Standard Deviation", f"{best_model['std']:.4f}")
                
                with col2:
                    if 'metrics' in best_model:
                        metrics = best_model['metrics']
                        
                        # Create metrics visualization
                        metric_names = list(metrics.keys())
                        metric_values = list(metrics.values())
                        
                        fig = px.bar(
                            x=metric_names,
                            y=metric_values,
                            title="Model Metrics",
                            color=metric_values,
                            color_continuous_scale='Blues'
                        )
                        fig.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig, use_container_width=True)
            
            # Model comparison radar chart
            if 'leaderboard' in results and len(results['leaderboard']) > 1:
                st.subheader("🕸️ Model Comparison Radar Chart")
                
                # Select top 3 models for radar chart
                top_models = results['leaderboard'][:3]
                
                fig = go.Figure()
                
                for i, model_data in enumerate(top_models):
                    if 'metrics' in model_data:
                        metrics = model_data['metrics']
                        metric_names = list(metrics.keys())
                        metric_values = list(metrics.values())
                        
                        # Normalize values to 0-1 scale
                        max_val = max(metric_values)
                        min_val = min(metric_values)
                        if max_val != min_val:
                            normalized_values = [(v - min_val) / (max_val - min_val) for v in metric_values]
                        else:
                            normalized_values = [0.5] * len(metric_values)
                        
                        fig.add_trace(go.Scatterpolar(
                            r=normalized_values,
                            theta=metric_names,
                            fill='toself',
                            name=model_data['model'],
                            line_color=self.colors[i % len(self.colors)]
                        ))
                
                fig.update_layout(
                    polar=dict(
                        radialaxis=dict(
                            visible=True,
                            range=[0, 1]
                        )),
                    showlegend=True,
                    title="Model Performance Radar Chart"
                )
                
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No model results available. Please run model training first.")
    
    def _build_insights_tab(self, session_state: Dict[str, Any]):
        """Build insights and explanations tab"""
        st.subheader("💡 Insights & Explanations")
        
        if session_state.get('explanations') is not None:
            explanations = session_state['explanations']
            
            # SHAP explanations
            if 'shap_importance' in explanations:
                st.subheader("🔍 SHAP Feature Importance")
                
                shap_importance = explanations['shap_importance']
                top_features = shap_importance.head(10)
                
                fig = px.bar(
                    x=top_features.values,
                    y=top_features.index,
                    orientation='h',
                    title="SHAP Feature Importance",
                    color=top_features.values,
                    color_continuous_scale='Viridis'
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            # Correlation insights
            if 'correlation_analysis' in explanations:
                corr_data = explanations['correlation_analysis']
                
                if 'high_correlations' in corr_data and corr_data['high_correlations']:
                    st.subheader("🔗 High Correlations")
                    
                    high_corr_df = pd.DataFrame(corr_data['high_correlations'])
                    
                    fig = px.bar(
                        high_corr_df,
                        x='correlation',
                        y='feature1',
                        title="High Feature Correlations",
                        color='correlation',
                        color_continuous_scale='Reds'
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Partial dependence plots
            if 'partial_dependence' in explanations:
                partial_dep = explanations['partial_dependence']
                
                if isinstance(partial_dep, dict) and 'error' not in partial_dep:
                    st.subheader("📈 Partial Dependence Plots")
                    
                    # Create subplots for partial dependence
                    features = list(partial_dep.keys())
                    n_features = len(features)
                    
                    if n_features > 0:
                        cols = min(2, n_features)
                        rows = (n_features + cols - 1) // cols
                        
                        fig = make_subplots(
                            rows=rows, cols=cols,
                            subplot_titles=features
                        )
                        
                        for i, (feature, data) in enumerate(partial_dep.items()):
                            if isinstance(data, dict) and 'values' in data:
                                row = (i // cols) + 1
                                col = (i % cols) + 1
                                
                                fig.add_trace(
                                    go.Scatter(
                                        x=data['grid'],
                                        y=data['values'],
                                        mode='lines+markers',
                                        name=feature,
                                        showlegend=False
                                    ),
                                    row=row, col=col
                                )
                        
                        fig.update_layout(height=300 * rows, title_text="Partial Dependence Plots")
                        st.plotly_chart(fig, use_container_width=True)
            
            # Generate insights summary
            st.subheader("📝 Key Insights")
            
            insights = []
            
            if 'feature_importance' in explanations:
                importance_data = explanations['feature_importance']
                if 'shap' in importance_data:
                    top_feature = importance_data['shap'].index[0]
                    top_importance = importance_data['shap'].iloc[0]
                    insights.append(f"🎯 **{top_feature}** is the most important feature (importance: {top_importance:.3f})")
            
            if 'correlation_analysis' in explanations:
                corr_data = explanations['correlation_analysis']
                if 'high_correlations' in corr_data and corr_data['high_correlations']:
                    top_corr = corr_data['high_correlations'][0]
                    insights.append(f"🔗 **{top_corr['feature1']}** and **{top_corr['feature2']}** are highly correlated ({top_corr['correlation']:.3f})")
            
            if insights:
                for insight in insights:
                    st.info(insight)
            else:
                st.info("No specific insights available at this time.")
        else:
            st.warning("No explanations available. Please run model training and explainability analysis first.")
    
    def _build_report_tab(self, session_state: Dict[str, Any]):
        """Build report generation tab"""
        st.subheader("📋 Automated Report")
        
        # Generate comprehensive report
        report = self._generate_comprehensive_report(session_state)
        
        # Display report sections
        for section, content in report.items():
            if section == 'summary':
                st.subheader("📊 Executive Summary")
                st.json(content)
            
            elif section == 'data_quality':
                st.subheader("🔍 Data Quality Assessment")
                st.json(content)
            
            elif section == 'model_performance':
                st.subheader("🤖 Model Performance Summary")
                st.json(content)
            
            elif section == 'recommendations':
                st.subheader("💡 Recommendations")
                for rec in content:
                    st.info(rec)
        
        # Download report button
        if st.button("📥 Download Full Report"):
            report_text = self._format_report_for_download(report)
            st.download_button(
                label="Download Report as Text",
                data=report_text,
                file_name="ml_analysis_report.txt",
                mime="text/plain"
            )
    
    def _generate_comprehensive_report(self, session_state: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a comprehensive analysis report"""
        report = {
            'summary': {},
            'data_quality': {},
            'model_performance': {},
            'recommendations': []
        }
        
        # Data summary
        if session_state.get('data') is not None:
            data = session_state['data']
            report['summary'] = {
                'total_rows': len(data),
                'total_columns': len(data.columns),
                'missing_data_percentage': (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100,
                'duplicate_rows': data.duplicated().sum()
            }
            
            # Data quality assessment
            report['data_quality'] = {
                'missing_values': data.isnull().sum().to_dict(),
                'data_types': data.dtypes.to_dict(),
                'numeric_columns': len(data.select_dtypes(include=[np.number]).columns),
                'categorical_columns': len(data.select_dtypes(include=['object', 'category']).columns)
            }
        
        # Model performance
        if session_state.get('model_results') is not None:
            results = session_state['model_results']
            
            if 'best_model' in results and results['best_model']:
                best_model = results['best_model']
                report['model_performance'] = {
                    'best_model': best_model['model'],
                    'best_score': best_model['score'],
                    'total_models_tested': len(results.get('leaderboard', [])),
                    'problem_type': results.get('problem_type', 'unknown')
                }
        
        # Generate recommendations
        recommendations = []
        
        if session_state.get('data') is not None:
            data = session_state['data']
            missing_pct = (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
            
            if missing_pct > 10:
                recommendations.append("Consider addressing missing values - more than 10% of data is missing")
            
            if data.duplicated().sum() > 0:
                recommendations.append(f"Remove {data.duplicated().sum()} duplicate rows")
        
        if session_state.get('model_results') is not None:
            results = session_state['model_results']
            if 'leaderboard' in results and len(results['leaderboard']) > 1:
                score_diff = results['leaderboard'][0]['score'] - results['leaderboard'][1]['score']
                if score_diff < 0.01:
                    recommendations.append("Consider ensemble methods - top models have similar performance")
        
        report['recommendations'] = recommendations
        
        return report
    
    def _format_report_for_download(self, report: Dict[str, Any]) -> str:
        """Format report for text download"""
        report_text = "MACHINE LEARNING ANALYSIS REPORT\n"
        report_text += "=" * 50 + "\n\n"
        
        # Summary section
        if 'summary' in report:
            report_text += "EXECUTIVE SUMMARY\n"
            report_text += "-" * 20 + "\n"
            for key, value in report['summary'].items():
                report_text += f"{key.replace('_', ' ').title()}: {value}\n"
            report_text += "\n"
        
        # Data quality section
        if 'data_quality' in report:
            report_text += "DATA QUALITY ASSESSMENT\n"
            report_text += "-" * 25 + "\n"
            for key, value in report['data_quality'].items():
                report_text += f"{key.replace('_', ' ').title()}: {value}\n"
            report_text += "\n"
        
        # Model performance section
        if 'model_performance' in report:
            report_text += "MODEL PERFORMANCE\n"
            report_text += "-" * 18 + "\n"
            for key, value in report['model_performance'].items():
                report_text += f"{key.replace('_', ' ').title()}: {value}\n"
            report_text += "\n"
        
        # Recommendations section
        if 'recommendations' in report and report['recommendations']:
            report_text += "RECOMMENDATIONS\n"
            report_text += "-" * 15 + "\n"
            for i, rec in enumerate(report['recommendations'], 1):
                report_text += f"{i}. {rec}\n"
        
        return report_text
