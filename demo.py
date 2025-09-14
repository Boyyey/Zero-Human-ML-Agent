"""
Demo script for Zero-Human ML Agent
Run this to test the system with sample data
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_handler import DataHandler
from data_cleaner import DataCleaner
from feature_engineer import FeatureEngineer
from model_selector import ModelSelector
from explainability import ExplainabilityEngine
from report_generator import ReportGenerator

def run_demo():
    """Run a complete demo of the Zero-Human ML Agent"""
    print("🤖 Zero-Human ML Agent Demo")
    print("=" * 50)
    
    # Step 1: Load sample data
    print("\n📊 Step 1: Loading sample data...")
    data_handler = DataHandler()
    data = data_handler.load_sample_data("loan_default")
    print(f"✅ Loaded {len(data)} rows and {len(data.columns)} columns")
    
    # Step 2: Analyze data
    print("\n🔍 Step 2: Analyzing data...")
    analysis = data_handler.analyze_data(data)
    print(f"✅ Problem type: {analysis['problem_type']}")
    print(f"✅ Target column: {analysis['target_column']}")
    
    # Step 3: Clean data
    print("\n🧹 Step 3: Cleaning data...")
    cleaner = DataCleaner()
    cleaned_data = cleaner.clean_data(data, analysis['target_column'])
    print(f"✅ Cleaned data: {len(cleaned_data)} rows and {len(cleaned_data.columns)} columns")
    
    # Step 4: Engineer features
    print("\n🔧 Step 4: Engineering features...")
    engineer = FeatureEngineer()
    features = engineer.engineer_features(cleaned_data, analysis['target_column'], analysis['problem_type'])
    print(f"✅ Engineered features: {len(features['data'].columns)} total features")
    
    # Step 5: Train models
    print("\n🤖 Step 5: Training models...")
    selector = ModelSelector()
    model_results = selector.train_and_evaluate(features, analysis['target_column'], analysis['problem_type'])
    print(f"✅ Trained {len(model_results['leaderboard'])} models")
    print(f"✅ Best model: {model_results['best_model']['model']} (score: {model_results['best_model']['score']:.4f})")
    
    # Step 6: Generate explanations
    print("\n💡 Step 6: Generating explanations...")
    explainer = ExplainabilityEngine()
    
    # Get the best model
    best_model_name = model_results['best_model']['model']
    best_model = selector.models[best_model_name]
    
    # Prepare data for explanation
    X = features['data'].drop(columns=[analysis['target_column']])
    y = features['data'][analysis['target_column']]
    
    explanations = explainer.explain_model(best_model, X, y, best_model_name)
    print("✅ Generated SHAP explanations and feature importance")
    
    # Step 7: Generate report
    print("\n📝 Step 7: Generating report...")
    report_generator = ReportGenerator()
    
    # Create session state for report generation
    session_state = {
        'data': data,
        'cleaned_data': cleaned_data,
        'features': features,
        'model_results': model_results,
        'explanations': explanations
    }
    
    report = report_generator.generate_comprehensive_report(session_state)
    print("✅ Generated comprehensive report")
    
    # Display summary
    print("\n📊 DEMO SUMMARY")
    print("=" * 50)
    print(f"📈 Data: {len(data):,} rows, {len(data.columns)} columns")
    print(f"🎯 Problem: {analysis['problem_type']}")
    print(f"🏆 Best Model: {model_results['best_model']['model']}")
    print(f"📊 Score: {model_results['best_model']['score']:.4f}")
    
    if 'feature_importance' in explanations and 'shap' in explanations['feature_importance']:
        top_feature = explanations['feature_importance']['shap'].index[0]
        print(f"🔍 Most Important Feature: {top_feature}")
    
    print("\n✅ Demo completed successfully!")
    print("🚀 Run 'streamlit run main.py' to see the full interactive dashboard!")

if __name__ == "__main__":
    run_demo()
