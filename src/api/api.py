"""
API and Deployment System
RESTful API for the Zero-Human ML Agent
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import numpy as np
import json
import joblib
import os
import logging
from datetime import datetime
from typing import Dict, Any, List, Optional
import traceback
from pathlib import Path
import uuid
import threading
import time

# Import our modules
from data_handler import DataHandler
from data_cleaner import DataCleaner
from feature_engineer import FeatureEngineer
from advanced_modeling import AdvancedModelSelector
from explainability import ExplainabilityEngine
from report_generator import ReportGenerator
from advanced_visualization import AdvancedVisualizer
from monitoring import ml_agent_monitor
from config import get_config

class MLAgentAPI:
    """RESTful API for the Zero-Human ML Agent"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.app = Flask(__name__)
        CORS(self.app)
        
        # Setup logging
        self.logger = logging.getLogger("MLAgentAPI")
        self.logger.setLevel(logging.INFO)
        
        # Initialize components
        self.data_handler = DataHandler()
        self.data_cleaner = DataCleaner()
        self.feature_engineer = FeatureEngineer()
        self.model_selector = AdvancedModelSelector()
        self.explainability_engine = ExplainabilityEngine()
        self.report_generator = ReportGenerator()
        self.visualizer = AdvancedVisualizer()
        
        # Job tracking
        self.jobs = {}
        self.job_lock = threading.Lock()
        
        # Setup routes
        self._setup_routes()
        
        # Create output directories
        self._setup_directories()
    
    def _setup_directories(self) -> None:
        """Setup necessary directories"""
        directories = ['uploads', 'outputs', 'models', 'reports', 'cache']
        for directory in directories:
            Path(directory).mkdir(exist_ok=True)
    
    def _setup_routes(self) -> None:
        """Setup API routes"""
        
        @self.app.route('/health', methods=['GET'])
        def health_check():
            """Health check endpoint"""
            return jsonify({
                'status': 'healthy',
                'timestamp': datetime.now().isoformat(),
                'version': '1.0.0'
            })
        
        @self.app.route('/upload', methods=['POST'])
        def upload_data():
            """Upload data file"""
            try:
                if 'file' not in request.files:
                    return jsonify({'error': 'No file provided'}), 400
                
                file = request.files['file']
                if file.filename == '':
                    return jsonify({'error': 'No file selected'}), 400
                
                # Save uploaded file
                filename = f"{uuid.uuid4()}_{file.filename}"
                filepath = os.path.join('uploads', filename)
                file.save(filepath)
                
                # Load and analyze data
                data = self.data_handler.load_csv(file)
                analysis = self.data_handler.analyze_data(data)
                
                # Store job info
                job_id = str(uuid.uuid4())
                with self.job_lock:
                    self.jobs[job_id] = {
                        'status': 'uploaded',
                        'data_file': filepath,
                        'analysis': analysis,
                        'created_at': datetime.now().isoformat()
                    }
                
                return jsonify({
                    'job_id': job_id,
                    'status': 'uploaded',
                    'analysis': analysis
                })
                
            except Exception as e:
                self.logger.error(f"Upload error: {str(e)}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/analyze/<job_id>', methods=['POST'])
        def analyze_data(job_id: str):
            """Start data analysis pipeline"""
            try:
                with self.job_lock:
                    if job_id not in self.jobs:
                        return jsonify({'error': 'Job not found'}), 404
                    
                    job = self.jobs[job_id]
                    if job['status'] != 'uploaded':
                        return jsonify({'error': 'Job already processed'}), 400
                    
                    job['status'] = 'processing'
                
                # Start analysis in background thread
                thread = threading.Thread(
                    target=self._run_analysis_pipeline,
                    args=(job_id,)
                )
                thread.daemon = True
                thread.start()
                
                return jsonify({
                    'job_id': job_id,
                    'status': 'processing',
                    'message': 'Analysis started'
                })
                
            except Exception as e:
                self.logger.error(f"Analysis error: {str(e)}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/status/<job_id>', methods=['GET'])
        def get_job_status(job_id: str):
            """Get job status"""
            try:
                with self.job_lock:
                    if job_id not in self.jobs:
                        return jsonify({'error': 'Job not found'}), 404
                    
                    job = self.jobs[job_id]
                    return jsonify({
                        'job_id': job_id,
                        'status': job['status'],
                        'progress': job.get('progress', 0),
                        'message': job.get('message', ''),
                        'created_at': job['created_at'],
                        'updated_at': job.get('updated_at', job['created_at'])
                    })
                
            except Exception as e:
                self.logger.error(f"Status error: {str(e)}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/results/<job_id>', methods=['GET'])
        def get_results(job_id: str):
            """Get analysis results"""
            try:
                with self.job_lock:
                    if job_id not in self.jobs:
                        return jsonify({'error': 'Job not found'}), 404
                    
                    job = self.jobs[job_id]
                    if job['status'] != 'completed':
                        return jsonify({'error': 'Analysis not completed'}), 400
                    
                    return jsonify({
                        'job_id': job_id,
                        'status': job['status'],
                        'results': job.get('results', {}),
                        'created_at': job['created_at'],
                        'completed_at': job.get('completed_at')
                    })
                
            except Exception as e:
                self.logger.error(f"Results error: {str(e)}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/predict/<job_id>', methods=['POST'])
        def make_prediction(job_id: str):
            """Make predictions using trained model"""
            try:
                data = request.get_json()
                if not data or 'features' not in data:
                    return jsonify({'error': 'Features not provided'}), 400
                
                with self.job_lock:
                    if job_id not in self.jobs:
                        return jsonify({'error': 'Job not found'}), 404
                    
                    job = self.jobs[job_id]
                    if job['status'] != 'completed':
                        return jsonify({'error': 'Model not trained'}), 400
                
                # Load trained model
                model_path = job['results']['model_path']
                model = joblib.load(model_path)
                
                # Prepare features
                features_df = pd.DataFrame([data['features']])
                
                # Make prediction
                prediction = model.predict(features_df)[0]
                
                # Get prediction probability if available
                probability = None
                if hasattr(model, 'predict_proba'):
                    probability = model.predict_proba(features_df)[0].tolist()
                
                return jsonify({
                    'prediction': float(prediction),
                    'probability': probability,
                    'timestamp': datetime.now().isoformat()
                })
                
            except Exception as e:
                self.logger.error(f"Prediction error: {str(e)}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/download/<job_id>/<file_type>', methods=['GET'])
        def download_file(job_id: str, file_type: str):
            """Download analysis files"""
            try:
                with self.job_lock:
                    if job_id not in self.jobs:
                        return jsonify({'error': 'Job not found'}), 404
                    
                    job = self.jobs[job_id]
                    if job['status'] != 'completed':
                        return jsonify({'error': 'Analysis not completed'}), 400
                
                # Determine file path based on type
                if file_type == 'report':
                    file_path = job['results'].get('report_path')
                elif file_type == 'model':
                    file_path = job['results'].get('model_path')
                elif file_type == 'data':
                    file_path = job['results'].get('cleaned_data_path')
                else:
                    return jsonify({'error': 'Invalid file type'}), 400
                
                if not file_path or not os.path.exists(file_path):
                    return jsonify({'error': 'File not found'}), 404
                
                return send_file(file_path, as_attachment=True)
                
            except Exception as e:
                self.logger.error(f"Download error: {str(e)}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/models', methods=['GET'])
        def list_models():
            """List available models"""
            try:
                models_dir = Path('models')
                if not models_dir.exists():
                    return jsonify({'models': []})
                
                models = []
                for model_file in models_dir.glob('*.joblib'):
                    models.append({
                        'name': model_file.stem,
                        'path': str(model_file),
                        'size': model_file.stat().st_size,
                        'created': datetime.fromtimestamp(model_file.stat().st_ctime).isoformat()
                    })
                
                return jsonify({'models': models})
                
            except Exception as e:
                self.logger.error(f"List models error: {str(e)}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/metrics', methods=['GET'])
        def get_metrics():
            """Get system metrics"""
            try:
                metrics = ml_agent_monitor.get_comprehensive_report()
                return jsonify(metrics)
                
            except Exception as e:
                self.logger.error(f"Metrics error: {str(e)}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/jobs', methods=['GET'])
        def list_jobs():
            """List all jobs"""
            try:
                with self.job_lock:
                    job_list = []
                    for job_id, job in self.jobs.items():
                        job_list.append({
                            'job_id': job_id,
                            'status': job['status'],
                            'created_at': job['created_at'],
                            'updated_at': job.get('updated_at', job['created_at'])
                        })
                    
                    return jsonify({'jobs': job_list})
                
            except Exception as e:
                self.logger.error(f"List jobs error: {str(e)}")
                return jsonify({'error': str(e)}), 500
    
    def _run_analysis_pipeline(self, job_id: str) -> None:
        """Run the complete analysis pipeline"""
        try:
            with self.job_lock:
                job = self.jobs[job_id]
                job['status'] = 'processing'
                job['progress'] = 0
                job['message'] = 'Starting analysis...'
                job['updated_at'] = datetime.now().isoformat()
            
            # Step 1: Load data
            self._update_job_status(job_id, 10, 'Loading data...')
            data = pd.read_csv(job['data_file'])
            analysis = job['analysis']
            
            # Step 2: Clean data
            self._update_job_status(job_id, 20, 'Cleaning data...')
            cleaned_data = self.data_cleaner.clean_data(data, analysis.get('target_column'))
            
            # Step 3: Feature engineering
            self._update_job_status(job_id, 40, 'Engineering features...')
            features = self.feature_engineer.engineer_features(
                cleaned_data, 
                analysis.get('target_column'), 
                analysis.get('problem_type')
            )
            
            # Step 4: Model training
            self._update_job_status(job_id, 60, 'Training models...')
            model_results = self.model_selector.comprehensive_model_evaluation(
                features['data'], 
                features['data'][analysis['target_column']], 
                analysis['problem_type']
            )
            
            # Step 5: Generate explanations
            self._update_job_status(job_id, 80, 'Generating explanations...')
            best_model_name = max(model_results.keys(), key=lambda k: model_results[k]['performance'].val_score)
            best_model = self.model_selector.best_models[best_model_name]
            
            X = features['data'].drop(columns=[analysis['target_column']])
            y = features['data'][analysis['target_column']]
            
            explanations = self.explainability_engine.explain_model(
                best_model, X, y, best_model_name
            )
            
            # Step 6: Generate report
            self._update_job_status(job_id, 90, 'Generating report...')
            session_state = {
                'data': data,
                'cleaned_data': cleaned_data,
                'features': features,
                'model_results': model_results,
                'explanations': explanations
            }
            
            report = self.report_generator.generate_comprehensive_report(session_state)
            
            # Step 7: Save results
            self._update_job_status(job_id, 95, 'Saving results...')
            
            # Save model
            model_path = f"models/{job_id}_model.joblib"
            joblib.dump(best_model, model_path)
            
            # Save cleaned data
            cleaned_data_path = f"outputs/{job_id}_cleaned_data.csv"
            cleaned_data.to_csv(cleaned_data_path, index=False)
            
            # Save report
            report_path = f"reports/{job_id}_report.txt"
            with open(report_path, 'w') as f:
                f.write(self.report_generator.format_report_for_display(report))
            
            # Update job with results
            with self.job_lock:
                self.jobs[job_id].update({
                    'status': 'completed',
                    'progress': 100,
                    'message': 'Analysis completed successfully',
                    'completed_at': datetime.now().isoformat(),
                    'results': {
                        'model_path': model_path,
                        'cleaned_data_path': cleaned_data_path,
                        'report_path': report_path,
                        'model_results': {k: {
                            'performance': {
                                'model_name': v['performance'].model_name,
                                'val_score': v['performance'].val_score,
                                'cv_std': v['performance'].cv_std,
                                'training_time': v['performance'].training_time
                            }
                        } for k, v in model_results.items()},
                        'explanations': explanations,
                        'report': report
                    }
                })
            
        except Exception as e:
            self.logger.error(f"Analysis pipeline error: {str(e)}")
            with self.job_lock:
                self.jobs[job_id].update({
                    'status': 'failed',
                    'message': f'Analysis failed: {str(e)}',
                    'error': str(e),
                    'updated_at': datetime.now().isoformat()
                })
    
    def _update_job_status(self, job_id: str, progress: int, message: str) -> None:
        """Update job status"""
        with self.job_lock:
            if job_id in self.jobs:
                self.jobs[job_id].update({
                    'progress': progress,
                    'message': message,
                    'updated_at': datetime.now().isoformat()
                })
    
    def run(self, host: str = '0.0.0.0', port: int = 5000, debug: bool = False) -> None:
        """Run the API server"""
        self.logger.info(f"Starting ML Agent API on {host}:{port}")
        self.app.run(host=host, port=port, debug=debug)

# Create API instance
api = MLAgentAPI()

if __name__ == '__main__':
    api.run(debug=True)
