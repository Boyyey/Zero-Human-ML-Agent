"""
Feature Engineering Module
Handles automated feature engineering and selection
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from sklearn.feature_selection import (
    SelectKBest, SelectPercentile, RFE, RFECV,
    f_classif, f_regression, mutual_info_classif, mutual_info_regression
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

class FeatureEngineer:
    """Handles automated feature engineering and selection"""
    
    def __init__(self):
        self.feature_importance = None
        self.selected_features = None
        self.feature_engineering_log = []
        self.polynomial_features = None
        self.pca = None
    
    def engineer_features(self, data: pd.DataFrame, target_column: str = None, 
                         problem_type: str = 'auto') -> Dict[str, Any]:
        """Main feature engineering pipeline"""
        self.feature_engineering_log = []
        engineered_data = data.copy()
        
        # Step 1: Create new features
        engineered_data = self._create_new_features(engineered_data)
        
        # Step 2: Handle categorical features
        engineered_data = self._engineer_categorical_features(engineered_data)
        
        # Step 3: Create interaction features
        engineered_data = self._create_interaction_features(engineered_data)
        
        # Step 4: Create polynomial features (for numerical columns)
        engineered_data = self._create_polynomial_features(engineered_data)
        
        # Step 5: Feature selection
        if target_column and target_column in engineered_data.columns:
            engineered_data, selected_features = self._select_features(
                engineered_data, target_column, problem_type
            )
            self.selected_features = selected_features
        
        # Step 6: Dimensionality reduction (if needed)
        if len(engineered_data.columns) > 50:
            engineered_data = self._apply_dimensionality_reduction(engineered_data)
        
        # Step 7: Calculate feature importance
        if target_column and target_column in engineered_data.columns:
            self.feature_importance = self._calculate_feature_importance(
                engineered_data, target_column, problem_type
            )
        
        return {
            'data': engineered_data,
            'feature_importance': self.feature_importance,
            'selected_features': self.selected_features,
            'engineering_log': self.feature_engineering_log
        }
    
    def _create_new_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create new features from existing ones"""
        engineered_data = data.copy()
        
        # Create date-based features if datetime columns exist
        datetime_cols = engineered_data.select_dtypes(include=['datetime64']).columns
        for col in datetime_cols:
            engineered_data[f'{col}_year'] = engineered_data[col].dt.year
            engineered_data[f'{col}_month'] = engineered_data[col].dt.month
            engineered_data[f'{col}_day'] = engineered_data[col].dt.day
            engineered_data[f'{col}_weekday'] = engineered_data[col].dt.weekday
            engineered_data[f'{col}_quarter'] = engineered_data[col].dt.quarter
            self.feature_engineering_log.append(f"Created date features from {col}")
        
        # Create ratio features for numerical columns
        numerical_cols = engineered_data.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) >= 2:
            # Create some common ratio features
            for i, col1 in enumerate(numerical_cols):
                for col2 in numerical_cols[i+1:]:
                    if col1 != col2:
                        # Avoid division by zero
                        if (engineered_data[col2] != 0).all():
                            engineered_data[f'{col1}_div_{col2}'] = engineered_data[col1] / engineered_data[col2]
                            self.feature_engineering_log.append(f"Created ratio feature: {col1}_div_{col2}")
        
        # Create statistical features for numerical columns
        for col in numerical_cols:
            if engineered_data[col].nunique() > 10:  # Only for columns with sufficient variance
                # Rolling statistics (if data is ordered)
                if len(engineered_data) > 10:
                    engineered_data[f'{col}_rolling_mean_5'] = engineered_data[col].rolling(window=5, min_periods=1).mean()
                    engineered_data[f'{col}_rolling_std_5'] = engineered_data[col].rolling(window=5, min_periods=1).std()
                    self.feature_engineering_log.append(f"Created rolling statistics for {col}")
        
        return engineered_data
    
    def _engineer_categorical_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Engineer categorical features"""
        engineered_data = data.copy()
        categorical_cols = engineered_data.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            if engineered_data[col].nunique() > 2:  # Not binary
                # Create frequency encoding
                freq_map = engineered_data[col].value_counts().to_dict()
                engineered_data[f'{col}_freq'] = engineered_data[col].map(freq_map)
                
                # Create target encoding (if we have a target)
                # This will be handled in feature selection
                
                self.feature_engineering_log.append(f"Created frequency encoding for {col}")
        
        return engineered_data
    
    def _create_interaction_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between numerical columns"""
        engineered_data = data.copy()
        numerical_cols = engineered_data.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) >= 2:
            # Create multiplication features for top correlated pairs
            corr_matrix = engineered_data[numerical_cols].corr().abs()
            
            # Find highly correlated pairs
            high_corr_pairs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    if corr_matrix.iloc[i, j] > 0.5:  # High correlation threshold
                        high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j]))
            
            # Create interaction features for top pairs
            for col1, col2 in high_corr_pairs[:5]:  # Limit to top 5 pairs
                engineered_data[f'{col1}_x_{col2}'] = engineered_data[col1] * engineered_data[col2]
                self.feature_engineering_log.append(f"Created interaction feature: {col1}_x_{col2}")
        
        return engineered_data
    
    def _create_polynomial_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create polynomial features for numerical columns"""
        engineered_data = data.copy()
        numerical_cols = engineered_data.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) > 0 and len(numerical_cols) <= 10:  # Only for reasonable number of features
            try:
                # Select top numerical features for polynomial features
                top_features = numerical_cols[:5]  # Limit to top 5 features
                
                poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
                poly_features = poly.fit_transform(engineered_data[top_features])
                
                # Create feature names
                feature_names = [f"poly_{i}" for i in range(poly_features.shape[1])]
                poly_df = pd.DataFrame(poly_features, columns=feature_names, index=engineered_data.index)
                
                # Add polynomial features to the dataset
                engineered_data = pd.concat([engineered_data, poly_df], axis=1)
                
                self.polynomial_features = poly
                self.feature_engineering_log.append(f"Created polynomial features for {len(top_features)} numerical columns")
                
            except Exception as e:
                self.feature_engineering_log.append(f"Polynomial features creation failed: {str(e)}")
        
        return engineered_data
    
    def _select_features(self, data: pd.DataFrame, target_column: str, 
                        problem_type: str) -> Tuple[pd.DataFrame, List[str]]:
        """Select the most important features"""
        X = data.drop(columns=[target_column])
        y = data[target_column]
        
        # Remove any remaining non-numeric columns
        X_numeric = X.select_dtypes(include=[np.number])
        
        if len(X_numeric.columns) == 0:
            return data, []
        
        # Determine the number of features to select
        n_features = min(20, len(X_numeric.columns))  # Select up to 20 features
        
        try:
            if problem_type == 'classification':
                # Use mutual information for classification
                selector = SelectKBest(score_func=mutual_info_classif, k=n_features)
                X_selected = selector.fit_transform(X_numeric, y)
                selected_features = X_numeric.columns[selector.get_support()].tolist()
                
            elif problem_type == 'regression':
                # Use mutual information for regression
                selector = SelectKBest(score_func=mutual_info_regression, k=n_features)
                X_selected = selector.fit_transform(X_numeric, y)
                selected_features = X_numeric.columns[selector.get_support()].tolist()
                
            else:
                # Use variance threshold for unsupervised
                from sklearn.feature_selection import VarianceThreshold
                selector = VarianceThreshold(threshold=0.01)
                X_selected = selector.fit_transform(X_numeric)
                selected_features = X_numeric.columns[selector.get_support()].tolist()
            
            # Create new dataset with selected features
            selected_data = pd.DataFrame(X_selected, columns=selected_features, index=data.index)
            selected_data[target_column] = y
            
            self.feature_engineering_log.append(f"Selected {len(selected_features)} features out of {len(X_numeric.columns)}")
            
            return selected_data, selected_features
            
        except Exception as e:
            self.feature_engineering_log.append(f"Feature selection failed: {str(e)}")
            return data, list(X_numeric.columns)
    
    def _apply_dimensionality_reduction(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply PCA for dimensionality reduction"""
        try:
            numerical_cols = data.select_dtypes(include=[np.number]).columns
            if len(numerical_cols) > 50:
                # Apply PCA to reduce dimensions
                n_components = min(50, len(numerical_cols))
                self.pca = PCA(n_components=n_components, random_state=42)
                
                pca_features = self.pca.fit_transform(data[numerical_cols])
                pca_df = pd.DataFrame(
                    pca_features, 
                    columns=[f'PC_{i+1}' for i in range(n_components)],
                    index=data.index
                )
                
                # Replace original numerical columns with PCA components
                data_reduced = data.drop(columns=numerical_cols)
                data_reduced = pd.concat([data_reduced, pca_df], axis=1)
                
                self.feature_engineering_log.append(f"Applied PCA: reduced {len(numerical_cols)} features to {n_components}")
                
                return data_reduced
            else:
                return data
                
        except Exception as e:
            self.feature_engineering_log.append(f"PCA failed: {str(e)}")
            return data
    
    def _calculate_feature_importance(self, data: pd.DataFrame, target_column: str, 
                                    problem_type: str) -> pd.Series:
        """Calculate feature importance using tree-based models"""
        try:
            X = data.drop(columns=[target_column])
            y = data[target_column]
            
            # Remove non-numeric columns
            X_numeric = X.select_dtypes(include=[np.number])
            
            if len(X_numeric.columns) == 0:
                return pd.Series()
            
            # Use appropriate model based on problem type
            if problem_type == 'classification':
                model = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            
            # Fit model and get feature importance
            model.fit(X_numeric, y)
            importance = model.feature_importances_
            
            # Create feature importance series
            feature_importance = pd.Series(importance, index=X_numeric.columns)
            feature_importance = feature_importance.sort_values(ascending=False)
            
            self.feature_engineering_log.append(f"Calculated feature importance using {model.__class__.__name__}")
            
            return feature_importance
            
        except Exception as e:
            self.feature_engineering_log.append(f"Feature importance calculation failed: {str(e)}")
            return pd.Series()
    
    def get_feature_engineering_summary(self, original_data: pd.DataFrame, 
                                      engineered_data: pd.DataFrame) -> Dict[str, Any]:
        """Get summary of feature engineering process"""
        summary = {
            'original_features': len(original_data.columns),
            'engineered_features': len(engineered_data.columns),
            'new_features_created': len(engineered_data.columns) - len(original_data.columns),
            'feature_engineering_steps': self.feature_engineering_log,
            'feature_importance_available': self.feature_importance is not None,
            'selected_features_count': len(self.selected_features) if self.selected_features else 0
        }
        
        if self.feature_importance is not None:
            summary['top_5_features'] = self.feature_importance.head(5).to_dict()
        
        return summary
    
    def suggest_feature_engineering_actions(self, data: pd.DataFrame) -> List[str]:
        """Suggest feature engineering actions based on data analysis"""
        suggestions = []
        
        # Check for datetime columns
        datetime_cols = data.select_dtypes(include=['datetime64']).columns
        if len(datetime_cols) > 0:
            suggestions.append(f"Create date-based features from {len(datetime_cols)} datetime columns")
        
        # Check for high cardinality categorical columns
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns
        high_cardinality_cols = [col for col in categorical_cols if data[col].nunique() > 10]
        if high_cardinality_cols:
            suggestions.append(f"Consider encoding high cardinality columns: {', '.join(high_cardinality_cols)}")
        
        # Check for potential interaction features
        numerical_cols = data.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) >= 2:
            corr_matrix = data[numerical_cols].corr().abs()
            high_corr_pairs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    if corr_matrix.iloc[i, j] > 0.5:
                        high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j]))
            
            if high_corr_pairs:
                suggestions.append(f"Create interaction features for {len(high_corr_pairs)} highly correlated pairs")
        
        # Check for feature selection needs
        if len(numerical_cols) > 20:
            suggestions.append(f"Consider feature selection - {len(numerical_cols)} numerical features")
        
        return suggestions
