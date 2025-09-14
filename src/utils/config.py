"""
Configuration Management System
Centralized configuration for the Zero-Human ML Agent
"""

import os
import json
import yaml
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, asdict
from pathlib import Path
import logging

@dataclass
class DataConfig:
    """Data processing configuration"""
    max_missing_threshold: float = 0.5
    outlier_method: str = "iqr"  # iqr, isolation_forest, zscore
    outlier_threshold: float = 1.5
    min_variance_threshold: float = 0.01
    correlation_threshold: float = 0.95
    max_categories: int = 50
    encoding_strategy: str = "auto"  # auto, onehot, target, frequency
    scaling_method: str = "standard"  # standard, minmax, robust, quantile

@dataclass
class FeatureConfig:
    """Feature engineering configuration"""
    enable_polynomial_features: bool = True
    polynomial_degree: int = 2
    enable_interaction_features: bool = True
    enable_ratio_features: bool = True
    enable_rolling_features: bool = True
    rolling_window: int = 5
    enable_date_features: bool = True
    enable_text_features: bool = True
    max_features: int = 100
    feature_selection_method: str = "mutual_info"  # mutual_info, f_score, chi2, rfe

@dataclass
class ModelConfig:
    """Model training configuration"""
    enable_hyperparameter_optimization: bool = True
    optimization_trials: int = 100
    cv_folds: int = 5
    test_size: float = 0.2
    random_state: int = 42
    n_jobs: int = -1
    early_stopping_rounds: int = 10
    enable_ensemble: bool = True
    ensemble_method: str = "voting"  # voting, stacking, bagging

@dataclass
class ExplainabilityConfig:
    """Explainability configuration"""
    enable_shap: bool = True
    enable_lime: bool = True
    enable_eli5: bool = True
    enable_partial_dependence: bool = True
    shap_sample_size: int = 100
    lime_sample_size: int = 100
    max_features_explain: int = 20

@dataclass
class DashboardConfig:
    """Dashboard configuration"""
    theme: str = "light"  # light, dark
    color_palette: str = "viridis"
    max_rows_display: int = 1000
    enable_animations: bool = True
    chart_height: int = 400
    enable_export: bool = True

@dataclass
class SystemConfig:
    """System configuration"""
    log_level: str = "INFO"
    cache_dir: str = "./cache"
    output_dir: str = "./outputs"
    max_memory_usage: float = 0.8
    enable_profiling: bool = False
    parallel_processing: bool = True
    gpu_acceleration: bool = False

@dataclass
class MLPipelineConfig:
    """Complete ML pipeline configuration"""
    data: DataConfig
    features: FeatureConfig
    models: ModelConfig
    explainability: ExplainabilityConfig
    dashboard: DashboardConfig
    system: SystemConfig
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'MLPipelineConfig':
        """Create configuration from dictionary"""
        return cls(
            data=DataConfig(**config_dict.get('data', {})),
            features=FeatureConfig(**config_dict.get('features', {})),
            models=ModelConfig(**config_dict.get('models', {})),
            explainability=ExplainabilityConfig(**config_dict.get('explainability', {})),
            dashboard=DashboardConfig(**config_dict.get('dashboard', {})),
            system=SystemConfig(**config_dict.get('system', {}))
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return asdict(self)
    
    def save(self, filepath: str) -> None:
        """Save configuration to file"""
        config_dict = self.to_dict()
        filepath = Path(filepath)
        
        if filepath.suffix.lower() == '.json':
            with open(filepath, 'w') as f:
                json.dump(config_dict, f, indent=2)
        elif filepath.suffix.lower() in ['.yml', '.yaml']:
            with open(filepath, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")
    
    @classmethod
    def load(cls, filepath: str) -> 'MLPipelineConfig':
        """Load configuration from file"""
        filepath = Path(filepath)
        
        if filepath.suffix.lower() == '.json':
            with open(filepath, 'r') as f:
                config_dict = json.load(f)
        elif filepath.suffix.lower() in ['.yml', '.yaml']:
            with open(filepath, 'r') as f:
                config_dict = yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")
        
        return cls.from_dict(config_dict)

class ConfigManager:
    """Configuration manager with validation and environment support"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path
        self.config = self._load_default_config()
        
        if config_path and os.path.exists(config_path):
            self.load_config(config_path)
        
        self._setup_logging()
    
    def _load_default_config(self) -> MLPipelineConfig:
        """Load default configuration"""
        return MLPipelineConfig(
            data=DataConfig(),
            features=FeatureConfig(),
            models=ModelConfig(),
            explainability=ExplainabilityConfig(),
            dashboard=DashboardConfig(),
            system=SystemConfig()
        )
    
    def _setup_logging(self):
        """Setup logging configuration"""
        log_level = getattr(logging, self.config.system.log_level.upper())
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('ml_agent.log')
            ]
        )
    
    def load_config(self, filepath: str) -> None:
        """Load configuration from file"""
        self.config = MLPipelineConfig.load(filepath)
        self.config_path = filepath
        self._setup_logging()
    
    def save_config(self, filepath: str) -> None:
        """Save current configuration to file"""
        self.config.save(filepath)
        self.config_path = filepath
    
    def get_config(self) -> MLPipelineConfig:
        """Get current configuration"""
        return self.config
    
    def update_config(self, section: str, **kwargs) -> None:
        """Update configuration section"""
        if hasattr(self.config, section):
            section_config = getattr(self.config, section)
            for key, value in kwargs.items():
                if hasattr(section_config, key):
                    setattr(section_config, key, value)
                else:
                    logging.warning(f"Unknown configuration key: {section}.{key}")
        else:
            logging.warning(f"Unknown configuration section: {section}")
    
    def validate_config(self) -> List[str]:
        """Validate configuration and return list of issues"""
        issues = []
        
        # Validate data configuration
        if not 0 <= self.config.data.max_missing_threshold <= 1:
            issues.append("max_missing_threshold must be between 0 and 1")
        
        if self.config.data.outlier_method not in ["iqr", "isolation_forest", "zscore"]:
            issues.append("outlier_method must be one of: iqr, isolation_forest, zscore")
        
        # Validate feature configuration
        if self.config.features.polynomial_degree < 1:
            issues.append("polynomial_degree must be at least 1")
        
        if self.config.features.max_features < 1:
            issues.append("max_features must be at least 1")
        
        # Validate model configuration
        if not 0 < self.config.models.test_size < 1:
            issues.append("test_size must be between 0 and 1")
        
        if self.config.models.cv_folds < 2:
            issues.append("cv_folds must be at least 2")
        
        # Validate system configuration
        if not 0 < self.config.system.max_memory_usage <= 1:
            issues.append("max_memory_usage must be between 0 and 1")
        
        return issues
    
    def get_environment_config(self) -> Dict[str, str]:
        """Get configuration from environment variables"""
        env_config = {}
        
        # Map environment variables to configuration keys
        env_mapping = {
            'ML_AGENT_LOG_LEVEL': 'system.log_level',
            'ML_AGENT_CACHE_DIR': 'system.cache_dir',
            'ML_AGENT_OUTPUT_DIR': 'system.output_dir',
            'ML_AGENT_MAX_MEMORY': 'system.max_memory_usage',
            'ML_AGENT_RANDOM_STATE': 'models.random_state',
            'ML_AGENT_CV_FOLDS': 'models.cv_folds',
            'ML_AGENT_TEST_SIZE': 'models.test_size'
        }
        
        for env_var, config_path in env_mapping.items():
            value = os.getenv(env_var)
            if value:
                env_config[config_path] = value
        
        return env_config
    
    def apply_environment_config(self) -> None:
        """Apply environment variable overrides"""
        env_config = self.get_environment_config()
        
        for config_path, value in env_config.items():
            section, key = config_path.split('.', 1)
            self.update_config(section, **{key: value})

# Global configuration instance
config_manager = ConfigManager()

def get_config() -> MLPipelineConfig:
    """Get the global configuration instance"""
    return config_manager.get_config()

def update_config(section: str, **kwargs) -> None:
    """Update global configuration"""
    config_manager.update_config(section, **kwargs)

def load_config(filepath: str) -> None:
    """Load configuration from file"""
    config_manager.load_config(filepath)

def save_config(filepath: str) -> None:
    """Save configuration to file"""
    config_manager.save_config(filepath)
