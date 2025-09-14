"""
Advanced Modeling System
Advanced ensemble methods, hyperparameter optimization, and model management
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Union, Callable
from dataclasses import dataclass, asdict
import joblib
import json
from pathlib import Path
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.ensemble import (
    VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor,
    BaggingClassifier, BaggingRegressor, AdaBoostClassifier, AdaBoostRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor
)
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, KFold, GridSearchCV, RandomizedSearchCV,
    validation_curve, learning_curve
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb
import lightgbm as lgb
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import hyperopt
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK, STATUS_FAIL

@dataclass
class ModelPerformance:
    """Model performance metrics"""
    model_name: str
    train_score: float
    val_score: float
    test_score: float
    cv_mean: float
    cv_std: float
    training_time: float
    prediction_time: float
    memory_usage: float
    parameters: Dict[str, Any]
    feature_importance: Optional[Dict[str, float]] = None

@dataclass
class EnsembleConfig:
    """Ensemble configuration"""
    method: str  # voting, stacking, bagging, boosting
    base_models: List[str]
    meta_model: Optional[str] = None
    voting_type: str = "soft"  # soft, hard
    cv_folds: int = 5
    random_state: int = 42

class AdvancedModelSelector:
    """Advanced model selection with ensemble methods and hyperparameter optimization"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = logging.getLogger("AdvancedModelSelector")
        self.models = {}
        self.performance_history = []
        self.best_models = {}
        self.ensemble_models = {}
        
        # Setup optimization parameters
        self.optimization_trials = self.config.get('optimization_trials', 100)
        self.cv_folds = self.config.get('cv_folds', 5)
        self.random_state = self.config.get('random_state', 42)
        self.n_jobs = self.config.get('n_jobs', -1)
        
        # Initialize model registry
        self._setup_model_registry()
    
    def _setup_model_registry(self) -> None:
        """Setup comprehensive model registry"""
        self.model_registry = {
            'classification': {
                'logistic_regression': {
                    'class': LogisticRegression,
                    'param_space': {
                        'C': hp.loguniform('C', -4, 4),
                        'penalty': hp.choice('penalty', ['l1', 'l2', 'elasticnet']),
                        'solver': hp.choice('solver', ['liblinear', 'saga']),
                        'max_iter': hp.choice('max_iter', [100, 500, 1000])
                    }
                },
                'random_forest': {
                    'class': RandomForestClassifier,
                    'param_space': {
                        'n_estimators': hp.choice('n_estimators', [50, 100, 200, 300]),
                        'max_depth': hp.choice('max_depth', [None, 10, 20, 30, 50]),
                        'min_samples_split': hp.choice('min_samples_split', [2, 5, 10, 20]),
                        'min_samples_leaf': hp.choice('min_samples_leaf', [1, 2, 4, 8]),
                        'max_features': hp.choice('max_features', ['sqrt', 'log2', None])
                    }
                },
                'xgboost': {
                    'class': xgb.XGBClassifier,
                    'param_space': {
                        'n_estimators': hp.choice('n_estimators', [50, 100, 200, 300]),
                        'max_depth': hp.choice('max_depth', [3, 6, 9, 12]),
                        'learning_rate': hp.uniform('learning_rate', 0.01, 0.3),
                        'subsample': hp.uniform('subsample', 0.6, 1.0),
                        'colsample_bytree': hp.uniform('colsample_bytree', 0.6, 1.0),
                        'reg_alpha': hp.uniform('reg_alpha', 0, 1),
                        'reg_lambda': hp.uniform('reg_lambda', 0, 1)
                    }
                },
                'lightgbm': {
                    'class': lgb.LGBMClassifier,
                    'param_space': {
                        'n_estimators': hp.choice('n_estimators', [50, 100, 200, 300]),
                        'max_depth': hp.choice('max_depth', [3, 6, 9, 12, -1]),
                        'learning_rate': hp.uniform('learning_rate', 0.01, 0.3),
                        'num_leaves': hp.choice('num_leaves', [31, 50, 100, 200]),
                        'subsample': hp.uniform('subsample', 0.6, 1.0),
                        'colsample_bytree': hp.uniform('colsample_bytree', 0.6, 1.0),
                        'reg_alpha': hp.uniform('reg_alpha', 0, 1),
                        'reg_lambda': hp.uniform('reg_lambda', 0, 1)
                    }
                },
                'svm': {
                    'class': SVC,
                    'param_space': {
                        'C': hp.loguniform('C', -4, 4),
                        'kernel': hp.choice('kernel', ['linear', 'rbf', 'poly']),
                        'gamma': hp.choice('gamma', ['scale', 'auto', hp.uniform('gamma', 0.001, 1)]),
                        'degree': hp.choice('degree', [2, 3, 4, 5])
                    }
                },
                'neural_network': {
                    'class': MLPClassifier,
                    'param_space': {
                        'hidden_layer_sizes': hp.choice('hidden_layer_sizes', [
                            (50,), (100,), (50, 50), (100, 50), (100, 100)
                        ]),
                        'activation': hp.choice('activation', ['relu', 'tanh', 'logistic']),
                        'alpha': hp.loguniform('alpha', -6, 0),
                        'learning_rate': hp.choice('learning_rate', ['constant', 'adaptive']),
                        'max_iter': hp.choice('max_iter', [200, 500, 1000])
                    }
                }
            },
            'regression': {
                'linear_regression': {
                    'class': LinearRegression,
                    'param_space': {}
                },
                'ridge': {
                    'class': Ridge,
                    'param_space': {
                        'alpha': hp.loguniform('alpha', -4, 4)
                    }
                },
                'lasso': {
                    'class': Lasso,
                    'param_space': {
                        'alpha': hp.loguniform('alpha', -4, 4)
                    }
                },
                'elastic_net': {
                    'class': ElasticNet,
                    'param_space': {
                        'alpha': hp.loguniform('alpha', -4, 4),
                        'l1_ratio': hp.uniform('l1_ratio', 0, 1)
                    }
                },
                'random_forest': {
                    'class': RandomForestRegressor,
                    'param_space': {
                        'n_estimators': hp.choice('n_estimators', [50, 100, 200, 300]),
                        'max_depth': hp.choice('max_depth', [None, 10, 20, 30, 50]),
                        'min_samples_split': hp.choice('min_samples_split', [2, 5, 10, 20]),
                        'min_samples_leaf': hp.choice('min_samples_leaf', [1, 2, 4, 8]),
                        'max_features': hp.choice('max_features', ['sqrt', 'log2', None])
                    }
                },
                'xgboost': {
                    'class': xgb.XGBRegressor,
                    'param_space': {
                        'n_estimators': hp.choice('n_estimators', [50, 100, 200, 300]),
                        'max_depth': hp.choice('max_depth', [3, 6, 9, 12]),
                        'learning_rate': hp.uniform('learning_rate', 0.01, 0.3),
                        'subsample': hp.uniform('subsample', 0.6, 1.0),
                        'colsample_bytree': hp.uniform('colsample_bytree', 0.6, 1.0),
                        'reg_alpha': hp.uniform('reg_alpha', 0, 1),
                        'reg_lambda': hp.uniform('reg_lambda', 0, 1)
                    }
                },
                'lightgbm': {
                    'class': lgb.LGBMRegressor,
                    'param_space': {
                        'n_estimators': hp.choice('n_estimators', [50, 100, 200, 300]),
                        'max_depth': hp.choice('max_depth', [3, 6, 9, 12, -1]),
                        'learning_rate': hp.uniform('learning_rate', 0.01, 0.3),
                        'num_leaves': hp.choice('num_leaves', [31, 50, 100, 200]),
                        'subsample': hp.uniform('subsample', 0.6, 1.0),
                        'colsample_bytree': hp.uniform('colsample_bytree', 0.6, 1.0),
                        'reg_alpha': hp.uniform('reg_alpha', 0, 1),
                        'reg_lambda': hp.uniform('reg_lambda', 0, 1)
                    }
                },
                'svr': {
                    'class': SVR,
                    'param_space': {
                        'C': hp.loguniform('C', -4, 4),
                        'kernel': hp.choice('kernel', ['linear', 'rbf', 'poly']),
                        'gamma': hp.choice('gamma', ['scale', 'auto', hp.uniform('gamma', 0.001, 1)]),
                        'epsilon': hp.uniform('epsilon', 0.01, 0.2)
                    }
                },
                'neural_network': {
                    'class': MLPRegressor,
                    'param_space': {
                        'hidden_layer_sizes': hp.choice('hidden_layer_sizes', [
                            (50,), (100,), (50, 50), (100, 50), (100, 100)
                        ]),
                        'activation': hp.choice('activation', ['relu', 'tanh', 'logistic']),
                        'alpha': hp.loguniform('alpha', -6, 0),
                        'learning_rate': hp.choice('learning_rate', ['constant', 'adaptive']),
                        'max_iter': hp.choice('max_iter', [200, 500, 1000])
                    }
                }
            }
        }
    
    def optimize_hyperparameters(self, X: pd.DataFrame, y: pd.Series, 
                                problem_type: str, model_name: str,
                                optimization_method: str = "optuna") -> Dict[str, Any]:
        """Optimize hyperparameters for a specific model"""
        self.logger.info(f"Optimizing hyperparameters for {model_name} using {optimization_method}")
        
        if problem_type not in self.model_registry:
            raise ValueError(f"Unsupported problem type: {problem_type}")
        
        if model_name not in self.model_registry[problem_type]:
            raise ValueError(f"Model {model_name} not found in registry")
        
        model_info = self.model_registry[problem_type][model_name]
        model_class = model_info['class']
        param_space = model_info['param_space']
        
        if optimization_method == "optuna":
            return self._optimize_with_optuna(X, y, model_class, param_space, problem_type)
        elif optimization_method == "hyperopt":
            return self._optimize_with_hyperopt(X, y, model_class, param_space, problem_type)
        else:
            raise ValueError(f"Unsupported optimization method: {optimization_method}")
    
    def _optimize_with_optuna(self, X: pd.DataFrame, y: pd.Series, 
                             model_class: Callable, param_space: Dict[str, Any],
                             problem_type: str) -> Dict[str, Any]:
        """Optimize using Optuna"""
        
        def objective(trial):
            # Convert hyperopt space to optuna suggestions
            params = {}
            for param_name, param_space in param_space.items():
                if isinstance(param_space, hp.choice):
                    params[param_name] = trial.suggest_categorical(param_name, param_space.options)
                elif isinstance(param_space, hp.uniform):
                    params[param_name] = trial.suggest_float(param_name, param_space.lo, param_space.hi)
                elif isinstance(param_space, hp.loguniform):
                    params[param_name] = trial.suggest_float(param_name, param_space.lo, param_space.hi, log=True)
                elif isinstance(param_space, hp.quniform):
                    params[param_name] = trial.suggest_int(param_name, int(param_space.lo), int(param_space.hi))
            
            # Create and train model
            model = model_class(**params, random_state=self.random_state)
            
            # Cross-validation
            if problem_type == 'classification':
                cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
                scoring = 'f1_weighted'
            else:
                cv = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
                scoring = 'r2'
            
            scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=self.n_jobs)
            return scores.mean()
        
        # Create study
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=self.random_state),
            pruner=MedianPruner()
        )
        
        # Optimize
        study.optimize(objective, n_trials=self.optimization_trials)
        
        return {
            'best_params': study.best_params,
            'best_score': study.best_value,
            'n_trials': len(study.trials),
            'optimization_history': [trial.value for trial in study.trials if trial.value is not None]
        }
    
    def _optimize_with_hyperopt(self, X: pd.DataFrame, y: pd.Series,
                               model_class: Callable, param_space: Dict[str, Any],
                               problem_type: str) -> Dict[str, Any]:
        """Optimize using Hyperopt"""
        
        def objective(params):
            try:
                # Create and train model
                model = model_class(**params, random_state=self.random_state)
                
                # Cross-validation
                if problem_type == 'classification':
                    cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
                    scoring = 'f1_weighted'
                else:
                    cv = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
                    scoring = 'r2'
                
                scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=self.n_jobs)
                return {'loss': -scores.mean(), 'status': STATUS_OK}
            except Exception as e:
                return {'loss': 0, 'status': STATUS_FAIL, 'error': str(e)}
        
        # Run optimization
        trials = Trials()
        best = fmin(
            fn=objective,
            space=param_space,
            algo=tpe.suggest,
            max_evals=self.optimization_trials,
            trials=trials,
            rstate=np.random.RandomState(self.random_state)
        )
        
        return {
            'best_params': best,
            'best_score': -min([trial['result']['loss'] for trial in trials.trials if trial['result']['status'] == STATUS_OK]),
            'n_trials': len(trials.trials),
            'optimization_history': [-trial['result']['loss'] for trial in trials.trials if trial['result']['status'] == STATUS_OK]
        }
    
    def create_ensemble(self, X: pd.DataFrame, y: pd.Series, 
                       problem_type: str, ensemble_config: EnsembleConfig) -> Dict[str, Any]:
        """Create ensemble model"""
        self.logger.info(f"Creating {ensemble_config.method} ensemble")
        
        # Get base models
        base_models = []
        for model_name in ensemble_config.base_models:
            if model_name in self.best_models:
                base_models.append((model_name, self.best_models[model_name]))
            else:
                self.logger.warning(f"Model {model_name} not found in best_models")
        
        if not base_models:
            raise ValueError("No base models available for ensemble")
        
        # Create ensemble based on method
        if ensemble_config.method == "voting":
            if problem_type == 'classification':
                ensemble = VotingClassifier(
                    estimators=base_models,
                    voting=ensemble_config.voting_type,
                    n_jobs=self.n_jobs
                )
            else:
                ensemble = VotingRegressor(
                    estimators=base_models,
                    n_jobs=self.n_jobs
                )
        
        elif ensemble_config.method == "stacking":
            if ensemble_config.meta_model:
                meta_model = self._get_model_instance(ensemble_config.meta_model, problem_type)
            else:
                meta_model = LogisticRegression() if problem_type == 'classification' else LinearRegression()
            
            if problem_type == 'classification':
                ensemble = StackingClassifier(
                    estimators=base_models,
                    final_estimator=meta_model,
                    cv=ensemble_config.cv_folds,
                    n_jobs=self.n_jobs
                )
            else:
                ensemble = StackingRegressor(
                    estimators=base_models,
                    final_estimator=meta_model,
                    cv=ensemble_config.cv_folds,
                    n_jobs=self.n_jobs
                )
        
        elif ensemble_config.method == "bagging":
            # Use the best single model for bagging
            best_model_name, best_model = base_models[0]
            if problem_type == 'classification':
                ensemble = BaggingClassifier(
                    base_estimator=best_model,
                    n_estimators=100,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs
                )
            else:
                ensemble = BaggingRegressor(
                    base_estimator=best_model,
                    n_estimators=100,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs
                )
        
        else:
            raise ValueError(f"Unsupported ensemble method: {ensemble_config.method}")
        
        # Train ensemble
        start_time = time.time()
        ensemble.fit(X, y)
        training_time = time.time() - start_time
        
        # Evaluate ensemble
        if problem_type == 'classification':
            cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
            scoring = 'f1_weighted'
        else:
            cv = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
            scoring = 'r2'
        
        cv_scores = cross_val_score(ensemble, X, y, cv=cv, scoring=scoring, n_jobs=self.n_jobs)
        
        # Store ensemble
        ensemble_name = f"{ensemble_config.method}_ensemble"
        self.ensemble_models[ensemble_name] = ensemble
        
        return {
            'ensemble_name': ensemble_name,
            'method': ensemble_config.method,
            'base_models': [name for name, _ in base_models],
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'training_time': training_time
        }
    
    def _get_model_instance(self, model_name: str, problem_type: str):
        """Get model instance by name"""
        if problem_type in self.model_registry and model_name in self.model_registry[problem_type]:
            return self.model_registry[problem_type][model_name]['class']()
        else:
            raise ValueError(f"Model {model_name} not found for problem type {problem_type}")
    
    def comprehensive_model_evaluation(self, X: pd.DataFrame, y: pd.Series, 
                                     problem_type: str) -> Dict[str, Any]:
        """Comprehensive evaluation of all models with optimization"""
        self.logger.info("Starting comprehensive model evaluation")
        
        results = {}
        model_names = list(self.model_registry[problem_type].keys())
        
        for model_name in model_names:
            try:
                self.logger.info(f"Evaluating {model_name}")
                
                # Optimize hyperparameters
                optimization_result = self.optimize_hyperparameters(X, y, problem_type, model_name)
                
                # Train best model
                model_info = self.model_registry[problem_type][model_name]
                model_class = model_info['class']
                best_model = model_class(**optimization_result['best_params'], random_state=self.random_state)
                
                # Train and evaluate
                start_time = time.time()
                best_model.fit(X, y)
                training_time = time.time() - start_time
                
                # Cross-validation
                if problem_type == 'classification':
                    cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
                    scoring = 'f1_weighted'
                else:
                    cv = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
                    scoring = 'r2'
                
                cv_scores = cross_val_score(best_model, X, y, cv=cv, scoring=scoring, n_jobs=self.n_jobs)
                
                # Store best model
                self.best_models[model_name] = best_model
                
                # Create performance record
                performance = ModelPerformance(
                    model_name=model_name,
                    train_score=best_model.score(X, y),
                    val_score=cv_scores.mean(),
                    test_score=cv_scores.mean(),  # Using CV as test proxy
                    cv_mean=cv_scores.mean(),
                    cv_std=cv_scores.std(),
                    training_time=training_time,
                    prediction_time=0,  # Would need separate timing
                    memory_usage=0,  # Would need memory profiling
                    parameters=optimization_result['best_params']
                )
                
                results[model_name] = {
                    'performance': performance,
                    'optimization': optimization_result
                }
                
                self.performance_history.append(performance)
                
            except Exception as e:
                self.logger.error(f"Error evaluating {model_name}: {str(e)}")
                results[model_name] = {'error': str(e)}
        
        return results
    
    def get_model_ranking(self) -> List[ModelPerformance]:
        """Get models ranked by performance"""
        return sorted(self.performance_history, key=lambda x: x.val_score, reverse=True)
    
    def save_models(self, output_dir: str) -> None:
        """Save all trained models"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save individual models
        for model_name, model in self.best_models.items():
            joblib.dump(model, output_path / f"{model_name}.joblib")
        
        # Save ensemble models
        for ensemble_name, model in self.ensemble_models.items():
            joblib.dump(model, output_path / f"{ensemble_name}.joblib")
        
        # Save performance history
        performance_data = [asdict(perf) for perf in self.performance_history]
        with open(output_path / "performance_history.json", 'w') as f:
            json.dump(performance_data, f, indent=2)
        
        self.logger.info(f"Models saved to {output_dir}")
    
    def load_models(self, model_dir: str) -> None:
        """Load previously saved models"""
        model_path = Path(model_dir)
        
        # Load individual models
        for model_file in model_path.glob("*.joblib"):
            if not model_file.name.startswith("ensemble"):
                model_name = model_file.stem
                self.best_models[model_name] = joblib.load(model_file)
        
        # Load ensemble models
        for model_file in model_path.glob("*ensemble*.joblib"):
            ensemble_name = model_file.stem
            self.ensemble_models[ensemble_name] = joblib.load(model_file)
        
        self.logger.info(f"Models loaded from {model_dir}")

# Import time for timing measurements
import time
