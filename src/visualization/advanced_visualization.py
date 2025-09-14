"""
Advanced Visualization and Reporting System
Comprehensive visualization suite for ML analysis and reporting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from typing import Dict, Any, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class AdvancedVisualizer:
    """Advanced visualization system for ML analysis"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.color_palette = self.config.get('color_palette', 'viridis')
        self.theme = self.config.get('theme', 'light')
        self.figure_size = self.config.get('figure_size', (12, 8))
        
        # Setup color schemes
        self._setup_color_schemes()
    
    def _setup_color_schemes(self) -> None:
        """Setup color schemes for different themes"""
        self.color_schemes = {
            'light': {
                'background': 'white',
                'text': 'black',
                'grid': 'lightgray',
                'primary': '#1f77b4',
                'secondary': '#ff7f0e',
                'accent': '#2ca02c'
            },
            'dark': {
                'background': '#2b2b2b',
                'text': 'white',
                'grid': '#404040',
                'primary': '#00d4ff',
                'secondary': '#ff6b6b',
                'accent': '#4ecdc4'
            }
        }
    
    def create_data_overview_dashboard(self, data: pd.DataFrame, 
                                     target_column: Optional[str] = None) -> go.Figure:
        """Create comprehensive data overview dashboard"""
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=[
                'Data Shape & Types', 'Missing Data Heatmap',
                'Target Distribution', 'Feature Correlations',
                'Data Quality Score', 'Sample Data Preview'
            ],
            specs=[
                [{"type": "indicator"}, {"type": "heatmap"}],
                [{"type": "bar"}, {"type": "heatmap"}],
                [{"type": "indicator"}, {"type": "table"}]
            ]
        )
        
        # 1. Data shape and types
        fig.add_trace(
            go.Indicator(
                mode="number+gauge",
                value=len(data),
                title={"text": "Total Rows"},
                gauge={'axis': {'range': [None, len(data) * 2]}}
            ),
            row=1, col=1
        )
        
        # 2. Missing data heatmap
        missing_data = data.isnull().sum()
        missing_pct = (missing_data / len(data) * 100).round(2)
        
        fig.add_trace(
            go.Heatmap(
                z=[missing_pct.values],
                x=missing_pct.index,
                colorscale='Reds',
                showscale=True,
                name="Missing %"
            ),
            row=1, col=2
        )
        
        # 3. Target distribution
        if target_column and target_column in data.columns:
            target_data = data[target_column].value_counts()
            fig.add_trace(
                go.Bar(
                    x=target_data.index,
                    y=target_data.values,
                    name="Target Distribution"
                ),
                row=2, col=1
            )
        
        # 4. Feature correlations
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            corr_matrix = data[numeric_cols].corr()
            fig.add_trace(
                go.Heatmap(
                    z=corr_matrix.values,
                    x=corr_matrix.columns,
                    y=corr_matrix.index,
                    colorscale='RdBu',
                    zmid=0,
                    name="Correlations"
                ),
                row=2, col=2
            )
        
        # 5. Data quality score
        quality_score = self._calculate_data_quality_score(data)
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=quality_score,
                title={"text": "Data Quality Score"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "yellow"},
                        {'range': [80, 100], 'color': "green"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ),
            row=3, col=1
        )
        
        # 6. Sample data preview
        sample_data = data.head(10)
        fig.add_trace(
            go.Table(
                header=dict(values=list(sample_data.columns)),
                cells=dict(values=[sample_data[col] for col in sample_data.columns])
            ),
            row=3, col=2
        )
        
        fig.update_layout(
            title="Data Overview Dashboard",
            height=800,
            showlegend=False
        )
        
        return fig
    
    def create_model_performance_dashboard(self, performance_data: List[Dict[str, Any]]) -> go.Figure:
        """Create model performance comparison dashboard"""
        # Extract data
        model_names = [d['model_name'] for d in performance_data]
        cv_scores = [d['cv_mean'] for d in performance_data]
        cv_stds = [d['cv_std'] for d in performance_data]
        training_times = [d['training_time'] for d in performance_data]
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Model Performance Comparison',
                'Training Time vs Performance',
                'Performance Distribution',
                'Model Ranking'
            ],
            specs=[
                [{"type": "bar"}, {"type": "scatter"}],
                [{"type": "box"}, {"type": "bar"}]
            ]
        )
        
        # 1. Performance comparison
        fig.add_trace(
            go.Bar(
                x=model_names,
                y=cv_scores,
                error_y=dict(type='data', array=cv_stds),
                name="CV Score",
                marker_color='lightblue'
            ),
            row=1, col=1
        )
        
        # 2. Training time vs performance
        fig.add_trace(
            go.Scatter(
                x=training_times,
                y=cv_scores,
                mode='markers+text',
                text=model_names,
                textposition="top center",
                name="Time vs Performance",
                marker=dict(size=10, color='red')
            ),
            row=1, col=2
        )
        
        # 3. Performance distribution
        fig.add_trace(
            go.Box(
                y=cv_scores,
                name="Score Distribution",
                marker_color='lightgreen'
            ),
            row=2, col=1
        )
        
        # 4. Model ranking
        sorted_models = sorted(zip(model_names, cv_scores), key=lambda x: x[1], reverse=True)
        ranked_names = [m[0] for m in sorted_models]
        ranked_scores = [m[1] for m in sorted_models]
        
        fig.add_trace(
            go.Bar(
                x=ranked_names,
                y=ranked_scores,
                name="Ranking",
                marker_color='gold'
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title="Model Performance Dashboard",
            height=600,
            showlegend=False
        )
        
        return fig
    
    def create_feature_importance_analysis(self, feature_importance: Dict[str, float],
                                         top_n: int = 20) -> go.Figure:
        """Create comprehensive feature importance analysis"""
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:top_n]
        
        feature_names = [f[0] for f in top_features]
        importance_values = [f[1] for f in top_features]
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Top Feature Importance',
                'Cumulative Importance',
                'Feature Importance Distribution',
                'Feature Categories'
            ],
            specs=[
                [{"type": "bar"}, {"type": "scatter"}],
                [{"type": "histogram"}, {"type": "pie"}]
            ]
        )
        
        # 1. Top feature importance
        fig.add_trace(
            go.Bar(
                x=importance_values,
                y=feature_names,
                orientation='h',
                name="Importance",
                marker_color='lightcoral'
            ),
            row=1, col=1
        )
        
        # 2. Cumulative importance
        cumulative_importance = np.cumsum(importance_values)
        cumulative_pct = cumulative_importance / cumulative_importance[-1] * 100
        
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(cumulative_pct) + 1)),
                y=cumulative_pct,
                mode='lines+markers',
                name="Cumulative %",
                line=dict(color='blue', width=2)
            ),
            row=1, col=2
        )
        
        # 3. Importance distribution
        fig.add_trace(
            go.Histogram(
                x=importance_values,
                name="Distribution",
                marker_color='lightgreen',
                nbinsx=20
            ),
            row=2, col=1
        )
        
        # 4. Feature categories (mock data)
        categories = {
            'Numerical': len([f for f in feature_names if any(x in f.lower() for x in ['age', 'income', 'score', 'amount'])]),
            'Categorical': len([f for f in feature_names if any(x in f.lower() for x in ['type', 'category', 'class'])]),
            'Engineered': len([f for f in feature_names if any(x in f.lower() for x in ['ratio', 'interaction', 'polynomial'])])
        }
        
        fig.add_trace(
            go.Pie(
                labels=list(categories.keys()),
                values=list(categories.values()),
                name="Categories"
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title="Feature Importance Analysis",
            height=600,
            showlegend=False
        )
        
        return fig
    
    def create_correlation_analysis(self, data: pd.DataFrame, 
                                  target_column: Optional[str] = None) -> go.Figure:
        """Create comprehensive correlation analysis"""
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) < 2:
            return go.Figure().add_annotation(text="Not enough numeric columns for correlation analysis")
        
        # Calculate correlations
        corr_matrix = data[numeric_cols].corr()
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Correlation Heatmap',
                'Target Correlations',
                'High Correlations',
                'Correlation Distribution'
            ],
            specs=[
                [{"type": "heatmap"}, {"type": "bar"}],
                [{"type": "scatter"}, {"type": "histogram"}]
            ]
        )
        
        # 1. Correlation heatmap
        fig.add_trace(
            go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.index,
                colorscale='RdBu',
                zmid=0,
                name="Correlations"
            ),
            row=1, col=1
        )
        
        # 2. Target correlations
        if target_column and target_column in numeric_cols:
            target_corr = corr_matrix[target_column].drop(target_column).abs().sort_values(ascending=True)
            
            fig.add_trace(
                go.Bar(
                    x=target_corr.values,
                    y=target_corr.index,
                    orientation='h',
                    name="Target Correlations",
                    marker_color='lightblue'
                ),
                row=1, col=2
            )
        
        # 3. High correlations scatter
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.7:
                    high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_val))
        
        if high_corr_pairs:
            x_vals = [pair[0] for pair in high_corr_pairs]
            y_vals = [pair[1] for pair in high_corr_pairs]
            corr_vals = [pair[2] for pair in high_corr_pairs]
            
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode='markers+text',
                    text=[f"{c:.2f}" for c in corr_vals],
                    textposition="top center",
                    name="High Correlations",
                    marker=dict(size=abs(np.array(corr_vals)) * 20, color=corr_vals, colorscale='RdBu')
                ),
                row=2, col=1
            )
        
        # 4. Correlation distribution
        corr_values = corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)]
        
        fig.add_trace(
            go.Histogram(
                x=corr_values,
                name="Correlation Distribution",
                marker_color='lightgreen',
                nbinsx=20
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title="Correlation Analysis",
            height=600,
            showlegend=False
        )
        
        return fig
    
    def create_model_explanation_dashboard(self, explanations: Dict[str, Any]) -> go.Figure:
        """Create model explanation dashboard"""
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'SHAP Summary',
                'Partial Dependence',
                'Feature Interactions',
                'Model Decision Path'
            ],
            specs=[
                [{"type": "bar"}, {"type": "scatter"}],
                [{"type": "heatmap"}, {"type": "treemap"}]
            ]
        )
        
        # 1. SHAP summary (if available)
        if 'shap_importance' in explanations:
            shap_data = explanations['shap_importance']
            if isinstance(shap_data, dict):
                features = list(shap_data.keys())[:10]
                values = list(shap_data.values())[:10]
                
                fig.add_trace(
                    go.Bar(
                        x=values,
                        y=features,
                        orientation='h',
                        name="SHAP Values",
                        marker_color='lightcoral'
                    ),
                    row=1, col=1
                )
        
        # 2. Partial dependence (mock data)
        x_range = np.linspace(0, 100, 50)
        y_values = np.sin(x_range * 0.1) * 10 + x_range * 0.5
        
        fig.add_trace(
            go.Scatter(
                x=x_range,
                y=y_values,
                mode='lines',
                name="Partial Dependence",
                line=dict(color='blue', width=2)
            ),
            row=1, col=2
        )
        
        # 3. Feature interactions (mock data)
        interaction_matrix = np.random.rand(5, 5)
        interaction_matrix = (interaction_matrix + interaction_matrix.T) / 2
        np.fill_diagonal(interaction_matrix, 1)
        
        fig.add_trace(
            go.Heatmap(
                z=interaction_matrix,
                colorscale='Blues',
                name="Feature Interactions"
            ),
            row=2, col=1
        )
        
        # 4. Model decision path (treemap)
        decision_data = {
            'Root': 100,
            'Feature A > 50': 60,
            'Feature A <= 50': 40,
            'Feature B > 30': 35,
            'Feature B <= 30': 25,
            'Feature C > 20': 20,
            'Feature C <= 20': 15
        }
        
        fig.add_trace(
            go.Treemap(
                labels=list(decision_data.keys()),
                values=list(decision_data.values()),
                name="Decision Path"
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title="Model Explanation Dashboard",
            height=600,
            showlegend=False
        )
        
        return fig
    
    def create_learning_curves(self, X: pd.DataFrame, y: pd.Series, 
                              model, problem_type: str) -> go.Figure:
        """Create learning curves for model analysis"""
        from sklearn.model_selection import learning_curve
        
        # Generate learning curve data
        train_sizes = np.linspace(0.1, 1.0, 10)
        
        if problem_type == 'classification':
            scoring = 'f1_weighted'
        else:
            scoring = 'r2'
        
        train_sizes_abs, train_scores, val_scores = learning_curve(
            model, X, y, train_sizes=train_sizes, cv=5, scoring=scoring, n_jobs=-1
        )
        
        # Calculate means and stds
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        # Create figure
        fig = go.Figure()
        
        # Training curve
        fig.add_trace(go.Scatter(
            x=train_sizes_abs,
            y=train_mean,
            error_y=dict(type='data', array=train_std),
            mode='lines+markers',
            name='Training Score',
            line=dict(color='blue', width=2)
        ))
        
        # Validation curve
        fig.add_trace(go.Scatter(
            x=train_sizes_abs,
            y=val_mean,
            error_y=dict(type='data', array=val_std),
            mode='lines+markers',
            name='Validation Score',
            line=dict(color='red', width=2)
        ))
        
        fig.update_layout(
            title='Learning Curves',
            xaxis_title='Training Set Size',
            yaxis_title='Score',
            height=400
        )
        
        return fig
    
    def create_validation_curves(self, X: pd.DataFrame, y: pd.Series, 
                                model, param_name: str, param_range: List[Any],
                                problem_type: str) -> go.Figure:
        """Create validation curves for hyperparameter analysis"""
        from sklearn.model_selection import validation_curve
        
        # Generate validation curve data
        if problem_type == 'classification':
            scoring = 'f1_weighted'
        else:
            scoring = 'r2'
        
        train_scores, val_scores = validation_curve(
            model, X, y, param_name=param_name, param_range=param_range,
            cv=5, scoring=scoring, n_jobs=-1
        )
        
        # Calculate means and stds
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        # Create figure
        fig = go.Figure()
        
        # Training curve
        fig.add_trace(go.Scatter(
            x=param_range,
            y=train_mean,
            error_y=dict(type='data', array=train_std),
            mode='lines+markers',
            name='Training Score',
            line=dict(color='blue', width=2)
        ))
        
        # Validation curve
        fig.add_trace(go.Scatter(
            x=param_range,
            y=val_mean,
            error_y=dict(type='data', array=val_std),
            mode='lines+markers',
            name='Validation Score',
            line=dict(color='red', width=2)
        ))
        
        fig.update_layout(
            title=f'Validation Curves - {param_name}',
            xaxis_title=param_name,
            yaxis_title='Score',
            height=400
        )
        
        return fig
    
    def _calculate_data_quality_score(self, data: pd.DataFrame) -> float:
        """Calculate overall data quality score"""
        score = 100.0
        
        # Deduct for missing values
        missing_pct = (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
        score -= missing_pct * 0.5
        
        # Deduct for duplicates
        duplicate_pct = (data.duplicated().sum() / len(data)) * 100
        score -= duplicate_pct * 0.3
        
        # Deduct for constant columns
        constant_cols = data.nunique() == 1
        constant_pct = (constant_cols.sum() / len(data.columns)) * 100
        score -= constant_pct * 0.2
        
        return max(0, score)
    
    def export_visualization(self, fig: go.Figure, filepath: str, 
                           format: str = 'html') -> None:
        """Export visualization to file"""
        if format == 'html':
            fig.write_html(filepath)
        elif format == 'png':
            fig.write_image(filepath)
        elif format == 'pdf':
            fig.write_image(filepath)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def create_comprehensive_report(self, data: pd.DataFrame, 
                                  performance_data: List[Dict[str, Any]],
                                  feature_importance: Dict[str, float],
                                  explanations: Dict[str, Any],
                                  target_column: Optional[str] = None) -> go.Figure:
        """Create comprehensive ML analysis report"""
        # This would create a multi-page report with all visualizations
        # For now, return the data overview dashboard
        return self.create_data_overview_dashboard(data, target_column)
