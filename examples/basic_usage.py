"""
Basic usage example for Zero-Human ML Agent
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.core import DataHandler, DataCleaner, DataValidator
from src.features import FeatureEngineer
from src.models import ModelSelector, AdvancedModelSelector
from src.visualization import AdvancedVisualizer
from src.utils import ReportGenerator

def main():
    """Basic workflow example"""
    print("🤖 Zero-Human ML Agent - Basic Usage Example")
    
    # 1. Load data
    print("📊 Loading data...")
    data_handler = DataHandler()
    data = data_handler.load_sample_data("loan_default")
    
    # 2. Validate data
    print("🔍 Validating data...")
    validator = DataValidator()
    validation_result = validator.validate_dataset(data)
    print(f"Validation Score: {validation_result.score:.2f}")
    
    # 3. Clean data
    print("🧹 Cleaning data...")
    cleaner = DataCleaner()
    cleaned_data = cleaner.clean_data(data)
    
    # 4. Engineer features
    print("🔧 Engineering features...")
    engineer = FeatureEngineer()
    features = engineer.engineer_features(cleaned_data)
    
    # 5. Train models
    print("🤖 Training models...")
    selector = AdvancedModelSelector()
    results = selector.comprehensive_model_evaluation(
        features['data'],
        features['data']['target'],
        'classification'
    )
    
    # 6. Generate report
    print("📊 Generating report...")
    reporter = ReportGenerator()
    report = reporter.generate_comprehensive_report(results)
    
    print("✅ Analysis complete!")
    print(f"Best model: {results['best_model']['name']}")
    print(f"Best score: {results['best_model']['score']:.4f}")

if __name__ == "__main__":
    main()
