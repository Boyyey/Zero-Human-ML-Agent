"""
Report Generator Module
Generates natural language reports and insights
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from datetime import datetime
import json

class ReportGenerator:
    """Generates natural language reports and insights"""
    
    def __init__(self):
        self.template_phrases = {
            'data_quality': {
                'excellent': "The dataset shows excellent data quality with minimal missing values and no significant issues.",
                'good': "The dataset has good data quality with some minor issues that have been addressed.",
                'fair': "The dataset has fair data quality with some missing values and inconsistencies that need attention.",
                'poor': "The dataset has poor data quality with significant missing values and data quality issues."
            },
            'model_performance': {
                'excellent': "The model achieved excellent performance with high accuracy and reliability.",
                'good': "The model shows good performance with acceptable accuracy for the given problem.",
                'fair': "The model demonstrates fair performance but may benefit from additional tuning or feature engineering.",
                'poor': "The model performance is below expectations and requires significant improvement."
            },
            'insights': {
                'high_importance': "The most important feature is {feature} with an importance score of {score:.3f}.",
                'correlation': "There is a strong correlation ({correlation:.3f}) between {feature1} and {feature2}.",
                'outliers': "The analysis identified {count} potential outliers that may need attention.",
                'missing_data': "Missing data was found in {columns} columns, with {percentage:.1f}% of values missing overall."
            }
        }
    
    def generate_comprehensive_report(self, session_state: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a comprehensive natural language report"""
        report = {
            'executive_summary': self._generate_executive_summary(session_state),
            'data_analysis': self._generate_data_analysis(session_state),
            'model_analysis': self._generate_model_analysis(session_state),
            'insights': self._generate_insights(session_state),
            'recommendations': self._generate_recommendations(session_state),
            'technical_details': self._generate_technical_details(session_state)
        }
        
        return report
    
    def _generate_executive_summary(self, session_state: Dict[str, Any]) -> str:
        """Generate executive summary"""
        summary_parts = []
        
        # Data overview
        if session_state.get('data') is not None:
            data = session_state['data']
            summary_parts.append(f"This analysis was performed on a dataset containing {len(data):,} rows and {len(data.columns)} columns.")
            
            # Data quality assessment
            missing_pct = (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
            if missing_pct < 5:
                quality_desc = "excellent data quality"
            elif missing_pct < 15:
                quality_desc = "good data quality"
            elif missing_pct < 30:
                quality_desc = "fair data quality"
            else:
                quality_desc = "poor data quality"
            
            summary_parts.append(f"The dataset shows {quality_desc} with {missing_pct:.1f}% missing values.")
        
        # Model performance
        if session_state.get('model_results') is not None:
            results = session_state['model_results']
            if 'best_model' in results and results['best_model']:
                best_model = results['best_model']
                problem_type = results.get('problem_type', 'unknown')
                
                summary_parts.append(f"The analysis identified this as a {problem_type} problem.")
                summary_parts.append(f"The best performing model was {best_model['model']} with a score of {best_model['score']:.4f}.")
        
        # Key insights
        if session_state.get('explanations') is not None:
            explanations = session_state['explanations']
            if 'feature_importance' in explanations:
                importance_data = explanations['feature_importance']
                if 'shap' in importance_data:
                    top_feature = importance_data['shap'].index[0]
                    summary_parts.append(f"The most important feature for predictions is '{top_feature}'.")
        
        return " ".join(summary_parts) + " The complete analysis provides detailed insights and recommendations for improving model performance and data quality."
    
    def _generate_data_analysis(self, session_state: Dict[str, Any]) -> str:
        """Generate data analysis section"""
        analysis_parts = []
        
        if session_state.get('data') is not None:
            data = session_state['data']
            
            # Data structure
            analysis_parts.append(f"The dataset contains {len(data):,} observations across {len(data.columns)} features.")
            
            # Data types
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            categorical_cols = data.select_dtypes(include=['object', 'category']).columns
            
            if len(numeric_cols) > 0:
                analysis_parts.append(f"There are {len(numeric_cols)} numerical features and {len(categorical_cols)} categorical features.")
            
            # Missing data analysis
            missing_data = data.isnull().sum()
            missing_cols = missing_data[missing_data > 0]
            
            if len(missing_cols) > 0:
                analysis_parts.append(f"Missing data was found in {len(missing_cols)} columns: {', '.join(missing_cols.index.tolist())}.")
                
                for col, missing_count in missing_cols.items():
                    missing_pct = (missing_count / len(data)) * 100
                    analysis_parts.append(f"Column '{col}' has {missing_count} missing values ({missing_pct:.1f}%).")
            else:
                analysis_parts.append("No missing values were found in the dataset.")
            
            # Duplicate analysis
            duplicate_count = data.duplicated().sum()
            if duplicate_count > 0:
                analysis_parts.append(f"The dataset contains {duplicate_count} duplicate rows that were identified and handled.")
            else:
                analysis_parts.append("No duplicate rows were found in the dataset.")
            
            # Outlier analysis
            if len(numeric_cols) > 0:
                outlier_analysis = self._analyze_outliers(data[numeric_cols])
                if outlier_analysis['total_outliers'] > 0:
                    analysis_parts.append(f"Outlier analysis identified {outlier_analysis['total_outliers']} potential outliers across {outlier_analysis['columns_with_outliers']} columns.")
        
        return " ".join(analysis_parts)
    
    def _generate_model_analysis(self, session_state: Dict[str, Any]) -> str:
        """Generate model analysis section"""
        analysis_parts = []
        
        if session_state.get('model_results') is not None:
            results = session_state['model_results']
            
            # Problem type
            problem_type = results.get('problem_type', 'unknown')
            analysis_parts.append(f"The analysis identified this as a {problem_type} problem.")
            
            # Model comparison
            if 'leaderboard' in results:
                leaderboard = results['leaderboard']
                analysis_parts.append(f"A total of {len(leaderboard)} different models were trained and evaluated.")
                
                if len(leaderboard) > 1:
                    best_score = leaderboard[0]['score']
                    second_best_score = leaderboard[1]['score']
                    score_diff = best_score - second_best_score
                    
                    if score_diff > 0.05:
                        analysis_parts.append(f"The best model significantly outperformed the second-best model by {score_diff:.4f} points.")
                    else:
                        analysis_parts.append(f"The top models showed similar performance with only {score_diff:.4f} points difference.")
            
            # Best model details
            if 'best_model' in results and results['best_model']:
                best_model = results['best_model']
                analysis_parts.append(f"The best performing model was {best_model['model']} with a score of {best_model['score']:.4f} (±{best_model['std']:.4f}).")
                
                # Performance metrics
                if 'metrics' in best_model:
                    metrics = best_model['metrics']
                    metric_descriptions = []
                    
                    for metric, value in metrics.items():
                        if metric == 'accuracy':
                            metric_descriptions.append(f"{metric} of {value:.3f}")
                        elif metric == 'f1':
                            metric_descriptions.append(f"F1-score of {value:.3f}")
                        elif metric == 'r2':
                            metric_descriptions.append(f"R² of {value:.3f}")
                        elif metric == 'rmse':
                            metric_descriptions.append(f"RMSE of {value:.3f}")
                    
                    if metric_descriptions:
                        analysis_parts.append(f"Key performance metrics include: {', '.join(metric_descriptions)}.")
        
        return " ".join(analysis_parts)
    
    def _generate_insights(self, session_state: Dict[str, Any]) -> str:
        """Generate insights section"""
        insights_parts = []
        
        # Feature importance insights
        if session_state.get('explanations') is not None:
            explanations = session_state['explanations']
            
            if 'feature_importance' in explanations:
                importance_data = explanations['feature_importance']
                
                if 'shap' in importance_data:
                    shap_importance = importance_data['shap']
                    top_features = shap_importance.head(3)
                    
                    insights_parts.append("Feature importance analysis revealed the following key insights:")
                    
                    for i, (feature, importance) in enumerate(top_features.items(), 1):
                        insights_parts.append(f"{i}. '{feature}' is the {self._get_ordinal(i)} most important feature with an importance score of {importance:.3f}.")
            
            # Correlation insights
            if 'correlation_analysis' in explanations:
                corr_data = explanations['correlation_analysis']
                
                if 'high_correlations' in corr_data and corr_data['high_correlations']:
                    high_corr = corr_data['high_correlations'][:3]  # Top 3
                    
                    insights_parts.append("Correlation analysis identified strong relationships between features:")
                    for pair in high_corr:
                        insights_parts.append(f"- '{pair['feature1']}' and '{pair['feature2']}' have a correlation of {pair['correlation']:.3f}.")
        
        # Data quality insights
        if session_state.get('data') is not None:
            data = session_state['data']
            
            # Check for potential data quality issues
            issues = []
            
            # Missing data
            missing_pct = (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
            if missing_pct > 20:
                issues.append(f"high missing data rate ({missing_pct:.1f}%)")
            
            # Duplicates
            duplicate_pct = (data.duplicated().sum() / len(data)) * 100
            if duplicate_pct > 5:
                issues.append(f"significant duplicate data ({duplicate_pct:.1f}%)")
            
            # Constant columns
            constant_cols = data.nunique() == 1
            if constant_cols.any():
                issues.append(f"constant columns ({constant_cols.sum()})")
            
            if issues:
                insights_parts.append(f"Data quality assessment identified: {', '.join(issues)}.")
            else:
                insights_parts.append("Data quality assessment found no significant issues.")
        
        return " ".join(insights_parts) if insights_parts else "No specific insights were generated from the analysis."
    
    def _generate_recommendations(self, session_state: Dict[str, Any]) -> List[str]:
        """Generate recommendations section"""
        recommendations = []
        
        # Data quality recommendations
        if session_state.get('data') is not None:
            data = session_state['data']
            
            # Missing data recommendations
            missing_pct = (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
            if missing_pct > 10:
                recommendations.append("Address missing data by implementing appropriate imputation strategies or collecting additional data.")
            
            # Duplicate recommendations
            if data.duplicated().sum() > 0:
                recommendations.append("Remove duplicate rows to improve data quality and model performance.")
            
            # Feature recommendations
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 50:
                recommendations.append("Consider feature selection or dimensionality reduction techniques due to the high number of features.")
        
        # Model recommendations
        if session_state.get('model_results') is not None:
            results = session_state['model_results']
            
            if 'leaderboard' in results:
                leaderboard = results['leaderboard']
                
                if len(leaderboard) > 1:
                    best_score = leaderboard[0]['score']
                    second_best_score = leaderboard[1]['score']
                    score_diff = best_score - second_best_score
                    
                    if score_diff < 0.01:
                        recommendations.append("Consider ensemble methods or model stacking since the top models have similar performance.")
                
                # Check for overfitting
                if 'best_model' in results and results['best_model']:
                    best_model = results['best_model']
                    if 'metrics' in best_model and 'cv_std' in best_model:
                        if best_model['cv_std'] > best_model['score'] * 0.1:  # High variance
                            recommendations.append("Consider regularization or cross-validation to address potential overfitting.")
        
        # Feature engineering recommendations
        if session_state.get('explanations') is not None:
            explanations = session_state['explanations']
            
            if 'correlation_analysis' in explanations:
                corr_data = explanations['correlation_analysis']
                if 'high_correlations' in corr_data and len(corr_data['high_correlations']) > 5:
                    recommendations.append("Consider removing highly correlated features to reduce multicollinearity.")
        
        # General recommendations
        recommendations.extend([
            "Regularly retrain the model with new data to maintain performance.",
            "Monitor model performance in production and set up alerts for performance degradation.",
            "Consider collecting additional features that might improve model performance.",
            "Implement proper data validation and quality checks in the data pipeline."
        ])
        
        return recommendations
    
    def _generate_technical_details(self, session_state: Dict[str, Any]) -> Dict[str, Any]:
        """Generate technical details section"""
        technical_details = {
            'timestamp': datetime.now().isoformat(),
            'data_info': {},
            'model_info': {},
            'processing_steps': []
        }
        
        # Data information
        if session_state.get('data') is not None:
            data = session_state['data']
            technical_details['data_info'] = {
                'shape': data.shape,
                'columns': list(data.columns),
                'dtypes': data.dtypes.to_dict(),
                'memory_usage': data.memory_usage(deep=True).sum()
            }
        
        # Model information
        if session_state.get('model_results') is not None:
            results = session_state['model_results']
            technical_details['model_info'] = {
                'problem_type': results.get('problem_type', 'unknown'),
                'models_tested': len(results.get('leaderboard', [])),
                'best_model': results.get('best_model', {}).get('model', 'unknown'),
                'best_score': results.get('best_model', {}).get('score', 0)
            }
        
        # Processing steps
        processing_steps = []
        
        if session_state.get('cleaned_data') is not None:
            processing_steps.append("Data cleaning and preprocessing")
        
        if session_state.get('features') is not None:
            processing_steps.append("Feature engineering and selection")
        
        if session_state.get('model_results') is not None:
            processing_steps.append("Model training and evaluation")
        
        if session_state.get('explanations') is not None:
            processing_steps.append("Model explainability analysis")
        
        technical_details['processing_steps'] = processing_steps
        
        return technical_details
    
    def _analyze_outliers(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze outliers in numerical data"""
        outlier_info = {
            'total_outliers': 0,
            'columns_with_outliers': 0,
            'outlier_details': {}
        }
        
        for col in data.columns:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = (data[col] < lower_bound) | (data[col] > upper_bound)
            outlier_count = outliers.sum()
            
            if outlier_count > 0:
                outlier_info['total_outliers'] += outlier_count
                outlier_info['columns_with_outliers'] += 1
                outlier_info['outlier_details'][col] = {
                    'count': outlier_count,
                    'percentage': (outlier_count / len(data)) * 100
                }
        
        return outlier_info
    
    def _get_ordinal(self, n: int) -> str:
        """Convert number to ordinal string"""
        if 10 <= n % 100 <= 20:
            suffix = 'th'
        else:
            suffix = {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')
        return f"{n}{suffix}"
    
    def format_report_for_display(self, report: Dict[str, Any]) -> str:
        """Format report for display in Streamlit"""
        formatted_report = "# 🤖 Zero-Human ML Agent Analysis Report\n\n"
        
        # Executive Summary
        formatted_report += "## 📊 Executive Summary\n\n"
        formatted_report += f"{report['executive_summary']}\n\n"
        
        # Data Analysis
        formatted_report += "## 🔍 Data Analysis\n\n"
        formatted_report += f"{report['data_analysis']}\n\n"
        
        # Model Analysis
        formatted_report += "## 🤖 Model Analysis\n\n"
        formatted_report += f"{report['model_analysis']}\n\n"
        
        # Insights
        formatted_report += "## 💡 Key Insights\n\n"
        formatted_report += f"{report['insights']}\n\n"
        
        # Recommendations
        formatted_report += "## 🎯 Recommendations\n\n"
        for i, rec in enumerate(report['recommendations'], 1):
            formatted_report += f"{i}. {rec}\n"
        
        formatted_report += "\n---\n"
        formatted_report += f"*Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n"
        
        return formatted_report
