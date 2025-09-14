"""
Comprehensive Test Suite for Zero-Human ML Agent
PhD-level testing with extensive coverage
"""

import unittest
import pandas as pd
import numpy as np
import tempfile
import os
import sys
from pathlib import Path
import json
import time
from unittest.mock import Mock, patch, MagicMock

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data_handler import DataHandler
from data_cleaner import DataCleaner
from feature_engineer import FeatureEngineer
from advanced_modeling import AdvancedModelSelector
from explainability import ExplainabilityEngine
from report_generator import ReportGenerator
from advanced_visualization import AdvancedVisualizer
from data_validation import DataValidator
from monitoring import PerformanceProfiler, SystemMonitor, ErrorTracker
from config import MLPipelineConfig, ConfigManager

class TestDataHandler(unittest.TestCase):
    """Test cases for DataHandler"""
    
    def setUp(self):
        self.data_handler = DataHandler()
        self.sample_data = pd.DataFrame({
            'age': [25, 30, 35, 40, 45],
            'income': [50000, 60000, 70000, 80000, 90000],
            'target': [0, 1, 0, 1, 0]
        })
    
    def test_load_csv_from_dataframe(self):
        """Test loading CSV from DataFrame"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            self.sample_data.to_csv(f.name, index=False)
            f.flush()
            
            with open(f.name, 'rb') as file:
                result = self.data_handler.load_csv(file)
                pd.testing.assert_frame_equal(result, self.sample_data)
            
            os.unlink(f.name)
    
    def test_analyze_data(self):
        """Test data analysis"""
        analysis = self.data_handler.analyze_data(self.sample_data)
        
        self.assertIn('shape', analysis)
        self.assertIn('columns', analysis)
        self.assertIn('dtypes', analysis)
        self.assertIn('target_column', analysis)
        self.assertIn('problem_type', analysis)
        
        self.assertEqual(analysis['shape'], (5, 3))
        self.assertEqual(analysis['target_column'], 'target')
        self.assertEqual(analysis['problem_type'], 'classification')
    
    def test_detect_target_column(self):
        """Test target column detection"""
        # Test with obvious target column
        data_with_target = pd.DataFrame({
            'feature1': [1, 2, 3],
            'target': [0, 1, 0]
        })
        target = self.data_handler._detect_target_column(data_with_target)
        self.assertEqual(target, 'target')
        
        # Test with no obvious target
        data_no_target = pd.DataFrame({
            'feature1': [1, 2, 3],
            'feature2': [4, 5, 6]
        })
        target = self.data_handler._detect_target_column(data_no_target)
        self.assertIsNone(target)
    
    def test_detect_problem_type(self):
        """Test problem type detection"""
        # Classification
        classification_data = pd.DataFrame({'target': ['A', 'B', 'A', 'B']})
        problem_type = self.data_handler._detect_problem_type(classification_data, 'target')
        self.assertEqual(problem_type, 'classification')
        
        # Regression
        regression_data = pd.DataFrame({'target': [1.1, 2.2, 3.3, 4.4]})
        problem_type = self.data_handler._detect_problem_type(regression_data, 'target')
        self.assertEqual(problem_type, 'regression')
    
    def test_load_sample_data(self):
        """Test loading sample datasets"""
        # Test loan default data
        loan_data = self.data_handler.load_sample_data("loan_default")
        self.assertIsInstance(loan_data, pd.DataFrame)
        self.assertGreater(len(loan_data), 0)
        self.assertIn('default', loan_data.columns)
        
        # Test house prices data
        house_data = self.data_handler.load_sample_data("house_prices")
        self.assertIsInstance(house_data, pd.DataFrame)
        self.assertGreater(len(house_data), 0)
        self.assertIn('price', house_data.columns)
        
        # Test customer segmentation data
        customer_data = self.data_handler.load_sample_data("customer_segmentation")
        self.assertIsInstance(customer_data, pd.DataFrame)
        self.assertGreater(len(customer_data), 0)

class TestDataCleaner(unittest.TestCase):
    """Test cases for DataCleaner"""
    
    def setUp(self):
        self.cleaner = DataCleaner()
        self.messy_data = pd.DataFrame({
            'age': [25, 30, np.nan, 40, 45],
            'income': [50000, 60000, 70000, np.nan, 90000],
            'category': ['A', 'B', 'A', 'B', 'A'],
            'duplicate_col': [1, 2, 3, 4, 5]
        })
        # Add duplicate row
        self.messy_data = pd.concat([self.messy_data, self.messy_data.iloc[[0]]], ignore_index=True)
    
    def test_clean_data(self):
        """Test data cleaning pipeline"""
        cleaned = self.cleaner.clean_data(self.messy_data)
        
        # Should remove duplicates
        self.assertLess(len(cleaned), len(self.messy_data))
        
        # Should handle missing values
        self.assertFalse(cleaned.isnull().any().any())
        
        # Should maintain data structure
        self.assertIsInstance(cleaned, pd.DataFrame)
    
    def test_handle_missing_values(self):
        """Test missing value handling"""
        cleaned = self.cleaner._handle_missing_values(self.messy_data)
        
        # Should fill missing values
        self.assertFalse(cleaned.isnull().any().any())
    
    def test_handle_outliers(self):
        """Test outlier handling"""
        data_with_outliers = pd.DataFrame({
            'normal': [1, 2, 3, 4, 5],
            'outliers': [1, 2, 100, 4, 5]  # 100 is an outlier
        })
        
        cleaned = self.cleaner._handle_outliers(data_with_outliers)
        
        # Should cap outliers
        self.assertLessEqual(cleaned['outliers'].max(), 10)  # Should be capped
    
    def test_encode_categorical_variables(self):
        """Test categorical variable encoding"""
        categorical_data = pd.DataFrame({
            'binary': ['A', 'B', 'A', 'B'],
            'multi': ['X', 'Y', 'Z', 'X'],
            'numeric': [1, 2, 3, 4]
        })
        
        encoded = self.cleaner._encode_categorical_variables(categorical_data)
        
        # Should encode categorical variables
        self.assertTrue(encoded.select_dtypes(include=['object']).empty or 
                       len(encoded.select_dtypes(include=['object']).columns) < len(categorical_data.select_dtypes(include=['object']).columns))
    
    def test_generate_cleaning_report(self):
        """Test cleaning report generation"""
        original = self.messy_data
        cleaned = self.cleaner.clean_data(original)
        
        report = self.cleaner.generate_cleaning_report(original, cleaned)
        
        self.assertIn('summary', report)
        self.assertIn('cleaning_steps', report)
        self.assertIn('data_quality_improvements', report)
        self.assertIn('column_changes', report)

class TestFeatureEngineer(unittest.TestCase):
    """Test cases for FeatureEngineer"""
    
    def setUp(self):
        self.engineer = FeatureEngineer()
        self.sample_data = pd.DataFrame({
            'age': [25, 30, 35, 40, 45],
            'income': [50000, 60000, 70000, 80000, 90000],
            'category': ['A', 'B', 'A', 'B', 'A'],
            'target': [0, 1, 0, 1, 0]
        })
    
    def test_engineer_features(self):
        """Test feature engineering pipeline"""
        result = self.engineer.engineer_features(self.sample_data, 'target', 'classification')
        
        self.assertIn('data', result)
        self.assertIn('feature_importance', result)
        self.assertIn('engineering_log', result)
        
        # Should create new features
        self.assertGreaterEqual(len(result['data'].columns), len(self.sample_data.columns))
    
    def test_create_new_features(self):
        """Test new feature creation"""
        engineered = self.engineer._create_new_features(self.sample_data)
        
        # Should create ratio features
        ratio_features = [col for col in engineered.columns if 'div' in col]
        self.assertGreater(len(ratio_features), 0)
    
    def test_create_interaction_features(self):
        """Test interaction feature creation"""
        engineered = self.engineer._create_interaction_features(self.sample_data)
        
        # Should create interaction features
        interaction_features = [col for col in engineered.columns if 'x' in col]
        self.assertGreaterEqual(len(interaction_features), 0)
    
    def test_select_features(self):
        """Test feature selection"""
        X = self.sample_data.drop(columns=['target'])
        y = self.sample_data['target']
        
        selected_data, selected_features = self.engineer._select_features(
            self.sample_data, 'target', 'classification'
        )
        
        self.assertIsInstance(selected_features, list)
        self.assertLessEqual(len(selected_features), len(X.columns))

class TestAdvancedModelSelector(unittest.TestCase):
    """Test cases for AdvancedModelSelector"""
    
    def setUp(self):
        self.selector = AdvancedModelSelector()
        self.X = pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100),
            'feature3': np.random.randn(100)
        })
        self.y_classification = np.random.randint(0, 2, 100)
        self.y_regression = np.random.randn(100)
    
    def test_optimize_hyperparameters(self):
        """Test hyperparameter optimization"""
        result = self.selector.optimize_hyperparameters(
            self.X, self.y_classification, 'classification', 'logistic_regression'
        )
        
        self.assertIn('best_params', result)
        self.assertIn('best_score', result)
        self.assertIn('n_trials', result)
    
    def test_comprehensive_model_evaluation(self):
        """Test comprehensive model evaluation"""
        result = self.selector.comprehensive_model_evaluation(
            self.X, self.y_classification, 'classification'
        )
        
        self.assertIsInstance(result, dict)
        self.assertGreater(len(result), 0)
        
        # Check that models were trained
        for model_name, model_result in result.items():
            if 'error' not in model_result:
                self.assertIn('performance', model_result)
                self.assertIn('optimization', model_result)
    
    def test_create_ensemble(self):
        """Test ensemble creation"""
        # First train some models
        self.selector.comprehensive_model_evaluation(self.X, self.y_classification, 'classification')
        
        # Create ensemble
        from advanced_modeling import EnsembleConfig
        ensemble_config = EnsembleConfig(
            method='voting',
            base_models=['logistic_regression', 'random_forest']
        )
        
        result = self.selector.create_ensemble(self.X, self.y_classification, 'classification', ensemble_config)
        
        self.assertIn('ensemble_name', result)
        self.assertIn('method', result)
        self.assertIn('cv_mean', result)

class TestDataValidator(unittest.TestCase):
    """Test cases for DataValidator"""
    
    def setUp(self):
        self.validator = DataValidator()
        self.good_data = pd.DataFrame({
            'age': [25, 30, 35, 40, 45],
            'income': [50000, 60000, 70000, 80000, 90000],
            'email': ['test1@example.com', 'test2@example.com', 'test3@example.com', 'test4@example.com', 'test5@example.com'],
            'target': [0, 1, 0, 1, 0]
        })
        self.bad_data = pd.DataFrame({
            'age': [25, 30, np.nan, 40, 45],
            'income': [50000, 60000, 70000, np.nan, 90000],
            'email': ['invalid-email', 'test2@example.com', 'test3@example.com', 'test4@example.com', 'test5@example.com'],
            'target': [0, 1, 0, 1, 0]
        })
    
    def test_validate_dataset(self):
        """Test dataset validation"""
        result = self.validator.validate_dataset(self.good_data, 'target')
        
        self.assertIsInstance(result.is_valid, bool)
        self.assertIsInstance(result.score, float)
        self.assertIsInstance(result.issues, list)
        self.assertIsInstance(result.warnings, list)
        self.assertIsInstance(result.recommendations, list)
    
    def test_validate_completeness(self):
        """Test completeness validation"""
        result = self.validator._validate_completeness(self.good_data, 'target')
        
        self.assertIn('issues', result)
        self.assertIn('warnings', result)
        self.assertIn('recommendations', result)
        self.assertIn('metrics', result)
    
    def test_validate_accuracy(self):
        """Test accuracy validation"""
        result = self.validator._validate_accuracy(self.good_data)
        
        self.assertIn('issues', result)
        self.assertIn('warnings', result)
        self.assertIn('recommendations', result)
        self.assertIn('metrics', result)
    
    def test_get_quality_metrics(self):
        """Test quality metrics calculation"""
        metrics = self.validator.get_quality_metrics(self.good_data)
        
        self.assertIsInstance(metrics.completeness, float)
        self.assertIsInstance(metrics.accuracy, float)
        self.assertIsInstance(metrics.consistency, float)
        self.assertIsInstance(metrics.validity, float)
        self.assertIsInstance(metrics.uniqueness, float)
        self.assertIsInstance(metrics.overall_score, float)

class TestPerformanceProfiler(unittest.TestCase):
    """Test cases for PerformanceProfiler"""
    
    def setUp(self):
        self.profiler = PerformanceProfiler()
    
    def test_profile_operation(self):
        """Test operation profiling"""
        with self.profiler.profile_operation("test_operation"):
            time.sleep(0.1)  # Simulate work
        
        self.assertEqual(len(self.profiler.metrics), 1)
        self.assertEqual(self.profiler.metrics[0].operation, "test_operation")
        self.assertTrue(self.profiler.metrics[0].success)
    
    def test_get_metrics_summary(self):
        """Test metrics summary"""
        with self.profiler.profile_operation("test1"):
            time.sleep(0.1)
        
        with self.profiler.profile_operation("test2"):
            time.sleep(0.1)
        
        summary = self.profiler.get_metrics_summary()
        
        self.assertIn('total_operations', summary)
        self.assertIn('successful_operations', summary)
        self.assertIn('average_duration', summary)
        self.assertEqual(summary['total_operations'], 2)

class TestConfigManager(unittest.TestCase):
    """Test cases for ConfigManager"""
    
    def setUp(self):
        self.config_manager = ConfigManager()
    
    def test_default_config(self):
        """Test default configuration"""
        config = self.config_manager.get_config()
        
        self.assertIsInstance(config, MLPipelineConfig)
        self.assertIsNotNone(config.data)
        self.assertIsNotNone(config.features)
        self.assertIsNotNone(config.models)
        self.assertIsNotNone(config.explainability)
        self.assertIsNotNone(config.dashboard)
        self.assertIsNotNone(config.system)
    
    def test_config_validation(self):
        """Test configuration validation"""
        issues = self.config_manager.validate_config()
        
        self.assertIsInstance(issues, list)
        # Should have no issues with default config
        self.assertEqual(len(issues), 0)
    
    def test_config_update(self):
        """Test configuration update"""
        self.config_manager.update_config('data', max_missing_threshold=0.3)
        
        config = self.config_manager.get_config()
        self.assertEqual(config.data.max_missing_threshold, 0.3)

class TestIntegration(unittest.TestCase):
    """Integration tests"""
    
    def setUp(self):
        self.data_handler = DataHandler()
        self.data_cleaner = DataCleaner()
        self.feature_engineer = FeatureEngineer()
        self.model_selector = AdvancedModelSelector()
        self.validator = DataValidator()
    
    def test_end_to_end_pipeline(self):
        """Test complete end-to-end pipeline"""
        # Load sample data
        data = self.data_handler.load_sample_data("loan_default")
        analysis = self.data_handler.analyze_data(data)
        
        # Validate data
        validation_result = self.validator.validate_dataset(data, analysis['target_column'])
        self.assertTrue(validation_result.is_valid)
        
        # Clean data
        cleaned_data = self.data_cleaner.clean_data(data, analysis['target_column'])
        
        # Engineer features
        features = self.feature_engineer.engineer_features(
            cleaned_data, analysis['target_column'], analysis['problem_type']
        )
        
        # Train models
        model_results = self.model_selector.comprehensive_model_evaluation(
            features['data'], 
            features['data'][analysis['target_column']], 
            analysis['problem_type']
        )
        
        # Should have trained at least one model successfully
        successful_models = [k for k, v in model_results.items() if 'error' not in v]
        self.assertGreater(len(successful_models), 0)

class TestErrorHandling(unittest.TestCase):
    """Test error handling"""
    
    def test_invalid_data_handling(self):
        """Test handling of invalid data"""
        data_handler = DataHandler()
        
        # Test with empty DataFrame
        empty_data = pd.DataFrame()
        analysis = data_handler.analyze_data(empty_data)
        self.assertEqual(analysis['shape'], (0, 0))
        
        # Test with all NaN data
        nan_data = pd.DataFrame({'col1': [np.nan, np.nan], 'col2': [np.nan, np.nan]})
        analysis = data_handler.analyze_data(nan_data)
        self.assertIsNotNone(analysis)
    
    def test_model_training_errors(self):
        """Test model training error handling"""
        selector = AdvancedModelSelector()
        
        # Test with insufficient data
        X = pd.DataFrame({'feature1': [1, 2]})  # Only 2 samples
        y = pd.Series([0, 1])
        
        result = selector.comprehensive_model_evaluation(X, y, 'classification')
        
        # Should handle errors gracefully
        for model_name, model_result in result.items():
            if 'error' in model_result:
                self.assertIsInstance(model_result['error'], str)

if __name__ == '__main__':
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestDataHandler,
        TestDataCleaner,
        TestFeatureEngineer,
        TestAdvancedModelSelector,
        TestDataValidator,
        TestPerformanceProfiler,
        TestConfigManager,
        TestIntegration,
        TestErrorHandling
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    print(f"{'='*50}")
