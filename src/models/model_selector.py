"""
Model Selector Module
Handles automated model selection and training
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score, calinski_harabasz_score, davies_bouldin_score
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import optuna
import warnings
warnings.filterwarnings('ignore')

class ModelSelector:
    """Handles automated model selection and training"""
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.training_log = []
        self.leaderboard = []
    
    def train_and_evaluate(self, features_data: Dict[str, Any], 
                          target_column: str = None, 
                          problem_type: str = 'auto') -> Dict[str, Any]:
        """Main model training and evaluation pipeline"""
        self.training_log = []
        self.leaderboard = []
        
        data = features_data['data']
        
        if target_column is None:
            target_column = self._detect_target_column(data)
        
        if target_column is None:
            # Unsupervised learning
            return self._train_unsupervised_models(data)
        else:
            # Supervised learning
            return self._train_supervised_models(data, target_column, problem_type)
    
    def _detect_target_column(self, data: pd.DataFrame) -> Optional[str]:
        """Detect potential target column"""
        target_keywords = [
            'target', 'label', 'y', 'class', 'category', 'outcome',
            'price', 'value', 'amount', 'score', 'rating', 'default',
            'churn', 'conversion', 'success', 'failure'
        ]
        
        for col in data.columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in target_keywords):
                return col
        
        # If no obvious target, check if last column is numeric and has reasonable distribution
        if len(data.columns) > 1:
            last_col = data.columns[-1]
            if data[last_col].dtype in ['int64', 'float64']:
                unique_vals = data[last_col].nunique()
                if 2 <= unique_vals <= 20:  # Potential classification target
                    return last_col
                elif unique_vals > 20:  # Potential regression target
                    return last_col
        
        return None
    
    def _detect_problem_type(self, data: pd.DataFrame, target_column: str) -> str:
        """Detect the type of ML problem"""
        target_data = data[target_column].dropna()
        
        if target_data.dtype in ['object', 'category']:
            return "classification"
        elif target_data.dtype in ['int64', 'float64']:
            unique_vals = target_data.nunique()
            if unique_vals <= 20:
                return "classification"
            else:
                return "regression"
        else:
            return "unknown"
    
    def _train_supervised_models(self, data: pd.DataFrame, target_column: str, 
                               problem_type: str) -> Dict[str, Any]:
        """Train supervised learning models"""
        if problem_type == 'auto':
            problem_type = self._detect_problem_type(data, target_column)
        
        # Prepare data
        X = data.drop(columns=[target_column])
        y = data[target_column]
        
        # Remove non-numeric columns
        X_numeric = X.select_dtypes(include=[np.number])
        
        if len(X_numeric.columns) == 0:
            raise ValueError("No numeric features found for training")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_numeric, y, test_size=0.2, random_state=42, stratify=y if problem_type == 'classification' else None
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Define models based on problem type
        if problem_type == 'classification':
            models = self._get_classification_models()
            scoring_metric = 'f1'
        else:
            models = self._get_regression_models()
            scoring_metric = 'r2'
        
        # Train and evaluate models
        for model_name, model in models.items():
            try:
                self.training_log.append(f"Training {model_name}...")
                
                # Train model
                if model_name in ['XGBoost', 'LightGBM']:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
                else:
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                    y_pred_proba = model.predict_proba(X_test_scaled) if hasattr(model, 'predict_proba') else None
                
                # Calculate metrics
                metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba, problem_type)
                
                # Cross-validation score
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring=scoring_metric)
                metrics['cv_mean'] = cv_scores.mean()
                metrics['cv_std'] = cv_scores.std()
                
                # Store model and results
                self.models[model_name] = model
                
                # Add to leaderboard
                self.leaderboard.append({
                    'model': model_name,
                    'score': metrics['cv_mean'],
                    'std': metrics['cv_std'],
                    'metrics': metrics
                })
                
                self.training_log.append(f"{model_name} completed - Score: {metrics['cv_mean']:.4f}")
                
            except Exception as e:
                self.training_log.append(f"{model_name} failed: {str(e)}")
                continue
        
        # Sort leaderboard by score
        self.leaderboard.sort(key=lambda x: x['score'], reverse=True)
        
        # Select best model
        if self.leaderboard:
            self.best_model = self.leaderboard[0]
            self.best_score = self.best_model['score']
        
        return {
            'leaderboard': self.leaderboard,
            'best_model': self.best_model,
            'training_log': self.training_log,
            'problem_type': problem_type,
            'target_column': target_column
        }
    
    def _train_unsupervised_models(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Train unsupervised learning models"""
        # Use only numeric columns
        X = data.select_dtypes(include=[np.number])
        
        if len(X.columns) == 0:
            raise ValueError("No numeric features found for clustering")
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Define clustering models
        models = {
            'KMeans': KMeans(n_clusters=3, random_state=42),
            'DBSCAN': DBSCAN(eps=0.5, min_samples=5),
            'Agglomerative': AgglomerativeClustering(n_clusters=3)
        }
        
        # Train and evaluate models
        for model_name, model in models.items():
            try:
                self.training_log.append(f"Training {model_name}...")
                
                # Fit model
                labels = model.fit_predict(X_scaled)
                
                # Calculate clustering metrics
                metrics = self._calculate_clustering_metrics(X_scaled, labels)
                
                # Store model and results
                self.models[model_name] = model
                
                # Add to leaderboard
                self.leaderboard.append({
                    'model': model_name,
                    'score': metrics['silhouette_score'],
                    'metrics': metrics
                })
                
                self.training_log.append(f"{model_name} completed - Silhouette Score: {metrics['silhouette_score']:.4f}")
                
            except Exception as e:
                self.training_log.append(f"{model_name} failed: {str(e)}")
                continue
        
        # Sort leaderboard by silhouette score
        self.leaderboard.sort(key=lambda x: x['score'], reverse=True)
        
        # Select best model
        if self.leaderboard:
            self.best_model = self.leaderboard[0]
            self.best_score = self.best_model['score']
        
        return {
            'leaderboard': self.leaderboard,
            'best_model': self.best_model,
            'training_log': self.training_log,
            'problem_type': 'clustering',
            'target_column': None
        }
    
    def _get_classification_models(self) -> Dict[str, Any]:
        """Get classification models"""
        return {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
            'LightGBM': lgb.LGBMClassifier(random_state=42, verbose=-1),
            'SVM': SVC(random_state=42, probability=True),
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'Naive Bayes': GaussianNB(),
            'Decision Tree': DecisionTreeClassifier(random_state=42)
        }
    
    def _get_regression_models(self) -> Dict[str, Any]:
        """Get regression models"""
        return {
            'Linear Regression': LinearRegression(),
            'Ridge': Ridge(random_state=42),
            'Lasso': Lasso(random_state=42),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(random_state=42),
            'XGBoost': xgb.XGBRegressor(random_state=42),
            'LightGBM': lgb.LGBMRegressor(random_state=42, verbose=-1),
            'SVR': SVR(),
            'KNN': KNeighborsRegressor(n_neighbors=5),
            'Decision Tree': DecisionTreeRegressor(random_state=42)
        }
    
    def _calculate_metrics(self, y_true, y_pred, y_pred_proba, problem_type):
        """Calculate evaluation metrics"""
        metrics = {}
        
        if problem_type == 'classification':
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            
            if y_pred_proba is not None and len(np.unique(y_true)) == 2:
                try:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
                except:
                    metrics['roc_auc'] = 0
        else:
            metrics['mse'] = mean_squared_error(y_true, y_pred)
            metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
            metrics['mae'] = mean_absolute_error(y_true, y_pred)
            metrics['r2'] = r2_score(y_true, y_pred)
        
        return metrics
    
    def _calculate_clustering_metrics(self, X, labels):
        """Calculate clustering evaluation metrics"""
        metrics = {}
        
        if len(np.unique(labels)) > 1:  # More than one cluster
            metrics['silhouette_score'] = silhouette_score(X, labels)
            metrics['calinski_harabasz_score'] = calinski_harabasz_score(X, labels)
            metrics['davies_bouldin_score'] = davies_bouldin_score(X, labels)
        else:
            metrics['silhouette_score'] = -1
            metrics['calinski_harabasz_score'] = 0
            metrics['davies_bouldin_score'] = 1
        
        return metrics
    
    def optimize_hyperparameters(self, data: pd.DataFrame, target_column: str, 
                                problem_type: str, model_name: str) -> Dict[str, Any]:
        """Optimize hyperparameters for a specific model"""
        X = data.drop(columns=[target_column])
        y = data[target_column]
        
        # Remove non-numeric columns
        X_numeric = X.select_dtypes(include=[np.number])
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_numeric, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Define parameter grids
        param_grids = {
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10]
            },
            'XGBoost': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 10],
                'learning_rate': [0.01, 0.1, 0.2]
            },
            'Logistic Regression': {
                'C': [0.1, 1, 10],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
        }
        
        if model_name not in param_grids:
            return {'error': f'No parameter grid defined for {model_name}'}
        
        # Get base model
        if problem_type == 'classification':
            base_models = self._get_classification_models()
        else:
            base_models = self._get_regression_models()
        
        if model_name not in base_models:
            return {'error': f'Model {model_name} not found'}
        
        base_model = base_models[model_name]
        
        # Perform grid search
        scoring = 'f1' if problem_type == 'classification' else 'r2'
        grid_search = GridSearchCV(
            base_model, param_grids[model_name], 
            cv=5, scoring=scoring, n_jobs=-1
        )
        
        # Fit on scaled data if needed
        if model_name in ['XGBoost', 'LightGBM']:
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            y_pred = best_model.predict(X_test)
        else:
            grid_search.fit(X_train_scaled, y_train)
            best_model = grid_search.best_estimator_
            y_pred = best_model.predict(X_test_scaled)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, None, problem_type)
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'test_metrics': metrics
        }
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get summary of model training results"""
        return {
            'total_models_trained': len(self.models),
            'best_model': self.best_model,
            'best_score': self.best_score,
            'leaderboard': self.leaderboard,
            'training_log': self.training_log
        }
    
    def predict(self, data: pd.DataFrame, model_name: str = None) -> np.ndarray:
        """Make predictions using a trained model"""
        if model_name is None:
            model_name = self.best_model['model'] if self.best_model else None
        
        if model_name is None or model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        
        # Remove non-numeric columns
        X = data.select_dtypes(include=[np.number])
        
        # Make predictions
        if model_name in ['XGBoost', 'LightGBM']:
            predictions = model.predict(X)
        else:
            # Scale features for models that need scaling
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            predictions = model.predict(X_scaled)
        
        return predictions
