"""
Explainability Module
Handles SHAP-based explainability and feature importance analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class ExplainabilityEngine:
    """Handles model explainability and feature importance analysis"""
    
    def __init__(self):
        self.explainer = None
        self.shap_values = None
        self.feature_importance = None
        self.explanations = {}
    
    def explain_model(self, model, X: pd.DataFrame, y: pd.Series = None, 
                     model_name: str = "model") -> Dict[str, Any]:
        """Generate comprehensive model explanations"""
        explanations = {}
        
        try:
            # Generate SHAP explanations
            shap_explanations = self._generate_shap_explanations(model, X, model_name)
            explanations.update(shap_explanations)
            
            # Generate feature importance
            feature_importance = self._calculate_feature_importance(model, X, y)
            explanations['feature_importance'] = feature_importance
            
            # Generate correlation analysis
            correlation_analysis = self._analyze_correlations(X, y)
            explanations['correlation_analysis'] = correlation_analysis
            
            # Generate partial dependence plots
            partial_dependence = self._generate_partial_dependence(model, X, model_name)
            explanations['partial_dependence'] = partial_dependence
            
            self.explanations = explanations
            return explanations
            
        except Exception as e:
            print(f"Error generating explanations: {str(e)}")
            return {'error': str(e)}
    
    def _generate_shap_explanations(self, model, X: pd.DataFrame, model_name: str) -> Dict[str, Any]:
        """Generate SHAP explanations for the model"""
        try:
            # Create SHAP explainer based on model type
            if hasattr(model, 'predict_proba'):
                # Tree-based models
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X)
            else:
                # Linear models
                explainer = shap.LinearExplainer(model, X)
                shap_values = explainer.shap_values(X)
            
            self.explainer = explainer
            self.shap_values = shap_values
            
            # Calculate summary statistics
            if isinstance(shap_values, list):
                # Multi-class classification
                shap_values_array = np.array(shap_values)
                mean_abs_shap = np.mean(np.abs(shap_values_array), axis=0)
            else:
                # Single output
                mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
            
            # Create feature importance from SHAP values
            feature_names = X.columns.tolist()
            shap_importance = pd.Series(mean_abs_shap, index=feature_names).sort_values(ascending=False)
            
            return {
                'shap_values': shap_values,
                'shap_importance': shap_importance,
                'explainer': explainer,
                'summary_plot_data': self._prepare_summary_plot_data(shap_values, X),
                'waterfall_plot_data': self._prepare_waterfall_plot_data(shap_values, X, 0)  # First sample
            }
            
        except Exception as e:
            print(f"SHAP explanation failed: {str(e)}")
            return {'shap_error': str(e)}
    
    def _calculate_feature_importance(self, model, X: pd.DataFrame, y: pd.Series = None) -> Dict[str, Any]:
        """Calculate feature importance using multiple methods"""
        importance_data = {}
        
        try:
            # Method 1: Built-in feature importance (if available)
            if hasattr(model, 'feature_importances_'):
                importance_data['built_in'] = pd.Series(
                    model.feature_importances_, 
                    index=X.columns
                ).sort_values(ascending=False)
            
            # Method 2: Permutation importance
            if y is not None:
                from sklearn.inspection import permutation_importance
                perm_importance = permutation_importance(model, X, y, n_repeats=10, random_state=42)
                importance_data['permutation'] = pd.Series(
                    perm_importance.importances_mean,
                    index=X.columns
                ).sort_values(ascending=False)
            
            # Method 3: SHAP importance (if available)
            if self.shap_values is not None:
                if isinstance(self.shap_values, list):
                    mean_abs_shap = np.mean(np.abs(self.shap_values), axis=0)
                else:
                    mean_abs_shap = np.mean(np.abs(self.shap_values), axis=0)
                
                importance_data['shap'] = pd.Series(
                    mean_abs_shap, 
                    index=X.columns
                ).sort_values(ascending=False)
            
            return importance_data
            
        except Exception as e:
            print(f"Feature importance calculation failed: {str(e)}")
            return {'error': str(e)}
    
    def _analyze_correlations(self, X: pd.DataFrame, y: pd.Series = None) -> Dict[str, Any]:
        """Analyze feature correlations and relationships"""
        correlation_data = {}
        
        try:
            # Feature-feature correlations
            feature_corr = X.corr()
            correlation_data['feature_correlations'] = feature_corr
            
            # Find highly correlated pairs
            high_corr_pairs = []
            for i in range(len(feature_corr.columns)):
                for j in range(i+1, len(feature_corr.columns)):
                    corr_val = abs(feature_corr.iloc[i, j])
                    if corr_val > 0.7:  # High correlation threshold
                        high_corr_pairs.append({
                            'feature1': feature_corr.columns[i],
                            'feature2': feature_corr.columns[j],
                            'correlation': corr_val
                        })
            
            correlation_data['high_correlations'] = sorted(high_corr_pairs, 
                                                         key=lambda x: x['correlation'], 
                                                         reverse=True)
            
            # Target correlations (if available)
            if y is not None:
                target_corr = X.corrwith(y).abs().sort_values(ascending=False)
                correlation_data['target_correlations'] = target_corr
            
            return correlation_data
            
        except Exception as e:
            print(f"Correlation analysis failed: {str(e)}")
            return {'error': str(e)}
    
    def _generate_partial_dependence(self, model, X: pd.DataFrame, model_name: str) -> Dict[str, Any]:
        """Generate partial dependence plots for top features"""
        try:
            from sklearn.inspection import partial_dependence, PartialDependenceDisplay
            
            # Get top 5 features by variance
            feature_variance = X.var().sort_values(ascending=False)
            top_features = feature_variance.head(5).index.tolist()
            
            partial_dep_data = {}
            
            for feature in top_features:
                try:
                    # Calculate partial dependence
                    pd_result = partial_dependence(model, X, [feature], kind='average')
                    
                    partial_dep_data[feature] = {
                        'values': pd_result['values'][0].tolist(),
                        'grid': pd_result['grid'][0].tolist(),
                        'feature_name': feature
                    }
                except Exception as e:
                    print(f"Partial dependence failed for {feature}: {str(e)}")
                    continue
            
            return partial_dep_data
            
        except Exception as e:
            print(f"Partial dependence generation failed: {str(e)}")
            return {'error': str(e)}
    
    def _prepare_summary_plot_data(self, shap_values, X: pd.DataFrame) -> Dict[str, Any]:
        """Prepare data for SHAP summary plot"""
        try:
            if isinstance(shap_values, list):
                # Multi-class: use first class
                shap_values_plot = shap_values[0]
            else:
                shap_values_plot = shap_values
            
            # Get top 20 features by mean absolute SHAP value
            mean_abs_shap = np.mean(np.abs(shap_values_plot), axis=0)
            top_indices = np.argsort(mean_abs_shap)[-20:]
            
            return {
                'shap_values': shap_values_plot[:, top_indices],
                'features': X.columns[top_indices].tolist(),
                'feature_values': X.iloc[:, top_indices].values
            }
            
        except Exception as e:
            print(f"Summary plot data preparation failed: {str(e)}")
            return {'error': str(e)}
    
    def _prepare_waterfall_plot_data(self, shap_values, X: pd.DataFrame, sample_idx: int) -> Dict[str, Any]:
        """Prepare data for SHAP waterfall plot"""
        try:
            if isinstance(shap_values, list):
                # Multi-class: use first class
                shap_values_sample = shap_values[0][sample_idx]
            else:
                shap_values_sample = shap_values[sample_idx]
            
            # Get feature values for this sample
            feature_values = X.iloc[sample_idx].values
            
            # Sort by absolute SHAP value
            sorted_indices = np.argsort(np.abs(shap_values_sample))[::-1]
            
            return {
                'shap_values': shap_values_sample[sorted_indices],
                'features': X.columns[sorted_indices].tolist(),
                'feature_values': feature_values[sorted_indices],
                'sample_idx': sample_idx
            }
            
        except Exception as e:
            print(f"Waterfall plot data preparation failed: {str(e)}")
            return {'error': str(e)}
    
    def create_explanation_plots(self, explanations: Dict[str, Any]) -> Dict[str, Any]:
        """Create visualization plots for explanations"""
        plots = {}
        
        try:
            # Feature importance plot
            if 'feature_importance' in explanations:
                plots['feature_importance'] = self._create_feature_importance_plot(explanations['feature_importance'])
            
            # SHAP summary plot
            if 'summary_plot_data' in explanations:
                plots['shap_summary'] = self._create_shap_summary_plot(explanations['summary_plot_data'])
            
            # Correlation heatmap
            if 'correlation_analysis' in explanations:
                plots['correlation_heatmap'] = self._create_correlation_heatmap(explanations['correlation_analysis'])
            
            # Partial dependence plots
            if 'partial_dependence' in explanations:
                plots['partial_dependence'] = self._create_partial_dependence_plots(explanations['partial_dependence'])
            
            return plots
            
        except Exception as e:
            print(f"Plot creation failed: {str(e)}")
            return {'error': str(e)}
    
    def _create_feature_importance_plot(self, importance_data: Dict[str, Any]) -> go.Figure:
        """Create feature importance plot"""
        fig = go.Figure()
        
        # Plot different importance methods
        colors = ['blue', 'red', 'green', 'orange']
        methods = list(importance_data.keys())
        
        for i, method in enumerate(methods):
            if method != 'error' and isinstance(importance_data[method], pd.Series):
                importance_series = importance_data[method].head(10)
                
                fig.add_trace(go.Bar(
                    x=importance_series.values,
                    y=importance_series.index,
                    orientation='h',
                    name=method.title(),
                    marker_color=colors[i % len(colors)]
                ))
        
        fig.update_layout(
            title="Feature Importance Comparison",
            xaxis_title="Importance Score",
            yaxis_title="Features",
            height=400,
            showlegend=True
        )
        
        return fig
    
    def _create_shap_summary_plot(self, summary_data: Dict[str, Any]) -> go.Figure:
        """Create SHAP summary plot"""
        if 'error' in summary_data:
            return go.Figure()
        
        fig = go.Figure()
        
        shap_values = summary_data['shap_values']
        features = summary_data['features']
        feature_values = summary_data['feature_values']
        
        # Create scatter plot
        for i, feature in enumerate(features):
            fig.add_trace(go.Scatter(
                x=shap_values[:, i],
                y=[feature] * len(shap_values),
                mode='markers',
                name=feature,
                text=[f"Value: {val:.2f}" for val in feature_values[:, i]],
                hovertemplate="SHAP Value: %{x}<br>Feature: %{y}<br>%{text}<extra></extra>"
            ))
        
        fig.update_layout(
            title="SHAP Summary Plot",
            xaxis_title="SHAP Value",
            yaxis_title="Features",
            height=400
        )
        
        return fig
    
    def _create_correlation_heatmap(self, correlation_data: Dict[str, Any]) -> go.Figure:
        """Create correlation heatmap"""
        if 'error' in correlation_data or 'feature_correlations' not in correlation_data:
            return go.Figure()
        
        corr_matrix = correlation_data['feature_correlations']
        
        # Limit to top 20 features for readability
        top_features = corr_matrix.var().nlargest(20).index
        corr_subset = corr_matrix.loc[top_features, top_features]
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_subset.values,
            x=corr_subset.columns,
            y=corr_subset.index,
            colorscale='RdBu',
            zmid=0,
            hoverongaps=False
        ))
        
        fig.update_layout(
            title="Feature Correlation Heatmap",
            height=500,
            width=500
        )
        
        return fig
    
    def _create_partial_dependence_plots(self, partial_dep_data: Dict[str, Any]) -> Dict[str, go.Figure]:
        """Create partial dependence plots"""
        plots = {}
        
        if 'error' in partial_dep_data:
            return plots
        
        for feature, data in partial_dep_data.items():
            if isinstance(data, dict) and 'values' in data:
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=data['grid'],
                    y=data['values'],
                    mode='lines+markers',
                    name=feature,
                    line=dict(width=2)
                ))
                
                fig.update_layout(
                    title=f"Partial Dependence: {feature}",
                    xaxis_title=feature,
                    yaxis_title="Partial Dependence",
                    height=300
                )
                
                plots[feature] = fig
        
        return plots
    
    def generate_explanation_report(self, explanations: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a comprehensive explanation report"""
        report = {
            'summary': {},
            'insights': [],
            'recommendations': []
        }
        
        try:
            # Feature importance summary
            if 'feature_importance' in explanations:
                importance_data = explanations['feature_importance']
                
                # Get the best available importance method
                best_method = None
                for method in ['shap', 'built_in', 'permutation']:
                    if method in importance_data and isinstance(importance_data[method], pd.Series):
                        best_method = method
                        break
                
                if best_method:
                    top_features = importance_data[best_method].head(5)
                    report['summary']['top_features'] = top_features.to_dict()
                    
                    # Generate insights
                    for feature, importance in top_features.items():
                        report['insights'].append(f"Feature '{feature}' has high importance ({importance:.3f})")
            
            # Correlation insights
            if 'correlation_analysis' in explanations:
                corr_data = explanations['correlation_analysis']
                
                if 'high_correlations' in corr_data:
                    high_corr = corr_data['high_correlations'][:3]  # Top 3
                    for pair in high_corr:
                        report['insights'].append(
                            f"High correlation between '{pair['feature1']}' and '{pair['feature2']}' ({pair['correlation']:.3f})"
                        )
            
            # Generate recommendations
            if 'feature_importance' in explanations:
                importance_data = explanations['feature_importance']
                if 'shap' in importance_data:
                    shap_importance = importance_data['shap']
                    low_importance_features = shap_importance[shap_importance < shap_importance.quantile(0.1)]
                    
                    if len(low_importance_features) > 0:
                        report['recommendations'].append(
                            f"Consider removing {len(low_importance_features)} low-importance features"
                        )
            
            return report
            
        except Exception as e:
            print(f"Report generation failed: {str(e)}")
            return {'error': str(e)}
