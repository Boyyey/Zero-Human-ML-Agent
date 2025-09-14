"""
Data Handler Module
Handles data loading from various sources (CSV, API, sample data)
"""

import pandas as pd
import numpy as np
import requests
import io
from typing import Dict, Any, Optional, Tuple
import re
from sklearn.datasets import make_classification, make_regression
from sklearn.datasets import make_blobs

class DataHandler:
    """Handles data loading and initial analysis"""
    
    def __init__(self):
        self.supported_formats = ['.csv', '.xlsx', '.json']
        self.target_keywords = [
            'target', 'label', 'y', 'class', 'category', 'outcome',
            'price', 'value', 'amount', 'score', 'rating', 'default',
            'churn', 'conversion', 'success', 'failure'
        ]
    
    def load_csv(self, file) -> pd.DataFrame:
        """Load CSV file from uploaded file object"""
        try:
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            
            for encoding in encodings:
                try:
                    file.seek(0)  # Reset file pointer
                    df = pd.read_csv(file, encoding=encoding)
                    return df
                except UnicodeDecodeError:
                    continue
            
            # If all encodings fail, use utf-8 with errors='replace'
            file.seek(0)
            df = pd.read_csv(file, encoding='utf-8', errors='replace')
            return df
            
        except Exception as e:
            raise Exception(f"Error loading CSV: {str(e)}")
    
    def load_from_api(self, url: str, api_key: Optional[str] = None) -> pd.DataFrame:
        """Load data from API endpoint"""
        try:
            headers = {}
            if api_key:
                headers['Authorization'] = f'Bearer {api_key}'
            
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            # Try to parse as JSON first
            try:
                data = response.json()
                if isinstance(data, list):
                    df = pd.DataFrame(data)
                elif isinstance(data, dict) and 'data' in data:
                    df = pd.DataFrame(data['data'])
                else:
                    df = pd.DataFrame([data])
                return df
            except:
                # Try CSV parsing
                csv_data = io.StringIO(response.text)
                df = pd.read_csv(csv_data)
                return df
                
        except Exception as e:
            raise Exception(f"Error loading from API: {str(e)}")
    
    def load_sample_data(self, dataset_type: str) -> pd.DataFrame:
        """Load sample datasets for demonstration"""
        if dataset_type == "loan_default":
            return self._generate_loan_default_data()
        elif dataset_type == "house_prices":
            return self._generate_house_prices_data()
        elif dataset_type == "customer_segmentation":
            return self._generate_customer_segmentation_data()
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    def _generate_loan_default_data(self) -> pd.DataFrame:
        """Generate sample loan default dataset"""
        np.random.seed(42)
        n_samples = 1000
        
        # Generate features
        age = np.random.normal(35, 10, n_samples).astype(int)
        age = np.clip(age, 18, 80)
        
        income = np.random.lognormal(10, 0.5, n_samples)
        income = np.clip(income, 20000, 200000)
        
        loan_amount = np.random.lognormal(9, 0.8, n_samples)
        loan_amount = np.clip(loan_amount, 5000, 500000)
        
        credit_score = np.random.normal(650, 100, n_samples).astype(int)
        credit_score = np.clip(credit_score, 300, 850)
        
        employment_years = np.random.exponential(5, n_samples).astype(int)
        employment_years = np.clip(employment_years, 0, 40)
        
        # Generate categorical features
        education = np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], 
                                   n_samples, p=[0.3, 0.4, 0.25, 0.05])
        
        employment_type = np.random.choice(['Full-time', 'Part-time', 'Self-employed', 'Unemployed'], 
                                        n_samples, p=[0.6, 0.2, 0.15, 0.05])
        
        # Generate target (default) based on features
        default_prob = (
            0.1 + 
            0.3 * (age < 25) + 
            0.2 * (income < 30000) + 
            0.4 * (loan_amount / income > 0.3) + 
            0.3 * (credit_score < 600) + 
            0.2 * (employment_years < 2) +
            0.1 * (education == 'High School') +
            0.3 * (employment_type == 'Unemployed')
        )
        
        default = np.random.binomial(1, np.clip(default_prob, 0, 1), n_samples)
        
        # Add some missing values
        missing_indices = np.random.choice(n_samples, size=int(0.05 * n_samples), replace=False)
        income[missing_indices] = np.nan
        
        # Create DataFrame
        data = pd.DataFrame({
            'age': age,
            'income': income,
            'loan_amount': loan_amount,
            'credit_score': credit_score,
            'employment_years': employment_years,
            'education': education,
            'employment_type': employment_type,
            'default': default
        })
        
        return data
    
    def _generate_house_prices_data(self) -> pd.DataFrame:
        """Generate sample house prices dataset"""
        np.random.seed(42)
        n_samples = 800
        
        # Generate features
        size_sqft = np.random.normal(2000, 500, n_samples).astype(int)
        size_sqft = np.clip(size_sqft, 800, 5000)
        
        bedrooms = np.random.poisson(3, n_samples)
        bedrooms = np.clip(bedrooms, 1, 6)
        
        bathrooms = np.random.poisson(2, n_samples)
        bathrooms = np.clip(bathrooms, 1, 4)
        
        age_years = np.random.exponential(15, n_samples).astype(int)
        age_years = np.clip(age_years, 0, 100)
        
        distance_to_city = np.random.exponential(10, n_samples)
        distance_to_city = np.clip(distance_to_city, 1, 50)
        
        # Generate categorical features
        location = np.random.choice(['Downtown', 'Suburbs', 'Rural'], 
                                  n_samples, p=[0.3, 0.5, 0.2])
        
        condition = np.random.choice(['Excellent', 'Good', 'Fair', 'Poor'], 
                                   n_samples, p=[0.2, 0.4, 0.3, 0.1])
        
        # Generate target (price) based on features
        base_price = 200000
        price = (
            base_price +
            size_sqft * 100 +
            bedrooms * 15000 +
            bathrooms * 20000 -
            age_years * 2000 -
            distance_to_city * 1000 +
            np.random.normal(0, 50000, n_samples)
        )
        
        # Location multiplier
        location_multiplier = {'Downtown': 1.3, 'Suburbs': 1.0, 'Rural': 0.8}
        price = price * [location_multiplier[loc] for loc in location]
        
        # Condition multiplier
        condition_multiplier = {'Excellent': 1.2, 'Good': 1.0, 'Fair': 0.9, 'Poor': 0.8}
        price = price * [condition_multiplier[cond] for cond in condition]
        
        price = np.clip(price, 50000, 1000000)
        
        # Add some missing values
        missing_indices = np.random.choice(n_samples, size=int(0.03 * n_samples), replace=False)
        age_years[missing_indices] = np.nan
        
        # Create DataFrame
        data = pd.DataFrame({
            'size_sqft': size_sqft,
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'age_years': age_years,
            'distance_to_city': distance_to_city,
            'location': location,
            'condition': condition,
            'price': price
        })
        
        return data
    
    def _generate_customer_segmentation_data(self) -> pd.DataFrame:
        """Generate sample customer segmentation dataset"""
        np.random.seed(42)
        n_samples = 1200
        
        # Generate features
        age = np.random.normal(40, 15, n_samples).astype(int)
        age = np.clip(age, 18, 80)
        
        annual_income = np.random.lognormal(10.5, 0.6, n_samples)
        annual_income = np.clip(annual_income, 20000, 300000)
        
        spending_score = np.random.uniform(1, 100, n_samples)
        
        years_customer = np.random.exponential(3, n_samples)
        years_customer = np.clip(years_customer, 0, 20)
        
        purchases_last_year = np.random.poisson(12, n_samples)
        purchases_last_year = np.clip(purchases_last_year, 0, 50)
        
        avg_order_value = np.random.lognormal(5, 0.8, n_samples)
        avg_order_value = np.clip(avg_order_value, 10, 1000)
        
        # Generate categorical features
        gender = np.random.choice(['Male', 'Female'], n_samples, p=[0.5, 0.5])
        
        education = np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], 
                                   n_samples, p=[0.25, 0.45, 0.25, 0.05])
        
        # Create DataFrame
        data = pd.DataFrame({
            'age': age,
            'annual_income': annual_income,
            'spending_score': spending_score,
            'years_customer': years_customer,
            'purchases_last_year': purchases_last_year,
            'avg_order_value': avg_order_value,
            'gender': gender,
            'education': education
        })
        
        return data
    
    def analyze_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze data and return insights"""
        analysis = {
            'shape': data.shape,
            'columns': list(data.columns),
            'dtypes': data.dtypes.to_dict(),
            'missing_values': data.isnull().sum().to_dict(),
            'missing_percentage': (data.isnull().sum() / len(data) * 100).to_dict(),
            'numeric_columns': data.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': data.select_dtypes(include=['object']).columns.tolist(),
            'datetime_columns': data.select_dtypes(include=['datetime64']).columns.tolist(),
            'target_column': self._detect_target_column(data),
            'problem_type': self._detect_problem_type(data),
            'basic_stats': data.describe().to_dict() if len(data.select_dtypes(include=[np.number]).columns) > 0 else {}
        }
        
        return analysis
    
    def _detect_target_column(self, data: pd.DataFrame) -> Optional[str]:
        """Detect potential target column"""
        # Check for common target column names
        for col in data.columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in self.target_keywords):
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
    
    def _detect_problem_type(self, data: pd.DataFrame) -> str:
        """Detect the type of ML problem"""
        target_col = self._detect_target_column(data)
        
        if target_col is None:
            return "clustering"  # No target column, likely unsupervised
        
        target_data = data[target_col].dropna()
        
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
    
    def get_data_summary(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Get comprehensive data summary"""
        summary = {
            'basic_info': {
                'rows': len(data),
                'columns': len(data.columns),
                'memory_usage': data.memory_usage(deep=True).sum(),
                'duplicate_rows': data.duplicated().sum()
            },
            'data_quality': {
                'missing_values': data.isnull().sum().sum(),
                'missing_percentage': (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100,
                'infinite_values': np.isinf(data.select_dtypes(include=[np.number])).sum().sum()
            },
            'column_info': {}
        }
        
        for col in data.columns:
            col_info = {
                'dtype': str(data[col].dtype),
                'non_null_count': data[col].count(),
                'null_count': data[col].isnull().sum(),
                'unique_count': data[col].nunique(),
                'memory_usage': data[col].memory_usage(deep=True)
            }
            
            if data[col].dtype in ['int64', 'float64']:
                col_info.update({
                    'min': data[col].min(),
                    'max': data[col].max(),
                    'mean': data[col].mean(),
                    'std': data[col].std(),
                    'zeros': (data[col] == 0).sum(),
                    'negatives': (data[col] < 0).sum()
                })
            
            summary['column_info'][col] = col_info
        
        return summary
