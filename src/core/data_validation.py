"""
Advanced Data Validation and Quality Assessment System
Comprehensive data quality analysis and validation framework
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Union, Callable
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import warnings
from scipy import stats
from sklearn.preprocessing import LabelEncoder
import logging

@dataclass
class ValidationResult:
    """Data validation result structure"""
    is_valid: bool
    score: float
    issues: List[str]
    warnings: List[str]
    recommendations: List[str]
    metadata: Dict[str, Any]

@dataclass
class QualityMetrics:
    """Data quality metrics"""
    completeness: float
    accuracy: float
    consistency: float
    validity: float
    uniqueness: float
    timeliness: float
    overall_score: float

class DataValidator:
    """Advanced data validation system"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = logging.getLogger("DataValidator")
        self.validation_rules = {}
        self.custom_validators = {}
        
        # Setup default validation rules
        self._setup_default_rules()
    
    def _setup_default_rules(self) -> None:
        """Setup default validation rules"""
        self.validation_rules = {
            'completeness': {
                'max_missing_percentage': 0.3,
                'critical_columns_max_missing': 0.1
            },
            'accuracy': {
                'outlier_threshold': 3.0,  # Z-score threshold
                'duplicate_threshold': 0.05  # Max 5% duplicates
            },
            'consistency': {
                'data_type_consistency': True,
                'format_consistency': True,
                'range_consistency': True
            },
            'validity': {
                'email_pattern': r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$',
                'phone_pattern': r'^\+?1?\d{9,15}$',
                'date_formats': ['%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y', '%Y-%m-%d %H:%M:%S']
            },
            'uniqueness': {
                'primary_key_columns': [],
                'max_duplicate_percentage': 0.1
            }
        }
    
    def validate_dataset(self, data: pd.DataFrame, 
                        target_column: Optional[str] = None) -> ValidationResult:
        """Comprehensive dataset validation"""
        self.logger.info("Starting comprehensive dataset validation")
        
        issues = []
        warnings = []
        recommendations = []
        metadata = {}
        
        # 1. Basic structure validation
        structure_issues = self._validate_structure(data)
        issues.extend(structure_issues)
        
        # 2. Completeness validation
        completeness_result = self._validate_completeness(data, target_column)
        issues.extend(completeness_result['issues'])
        warnings.extend(completeness_result['warnings'])
        recommendations.extend(completeness_result['recommendations'])
        metadata['completeness'] = completeness_result['metrics']
        
        # 3. Accuracy validation
        accuracy_result = self._validate_accuracy(data)
        issues.extend(accuracy_result['issues'])
        warnings.extend(accuracy_result['warnings'])
        recommendations.extend(accuracy_result['recommendations'])
        metadata['accuracy'] = accuracy_result['metrics']
        
        # 4. Consistency validation
        consistency_result = self._validate_consistency(data)
        issues.extend(consistency_result['issues'])
        warnings.extend(consistency_result['warnings'])
        recommendations.extend(consistency_result['recommendations'])
        metadata['consistency'] = consistency_result['metrics']
        
        # 5. Validity validation
        validity_result = self._validate_validity(data)
        issues.extend(validity_result['issues'])
        warnings.extend(validity_result['warnings'])
        recommendations.extend(validity_result['recommendations'])
        metadata['validity'] = validity_result['metrics']
        
        # 6. Uniqueness validation
        uniqueness_result = self._validate_uniqueness(data)
        issues.extend(uniqueness_result['issues'])
        warnings.extend(uniqueness_result['warnings'])
        recommendations.extend(uniqueness_result['recommendations'])
        metadata['uniqueness'] = uniqueness_result['metrics']
        
        # 7. Business logic validation
        if target_column:
            business_result = self._validate_business_logic(data, target_column)
            issues.extend(business_result['issues'])
            warnings.extend(business_result['warnings'])
            recommendations.extend(business_result['recommendations'])
            metadata['business_logic'] = business_result['metrics']
        
        # Calculate overall validation score
        score = self._calculate_validation_score(metadata)
        is_valid = len(issues) == 0 and score >= 0.7
        
        result = ValidationResult(
            is_valid=is_valid,
            score=score,
            issues=issues,
            warnings=warnings,
            recommendations=recommendations,
            metadata=metadata
        )
        
        self.logger.info(f"Validation completed. Score: {score:.2f}, Valid: {is_valid}")
        return result
    
    def _validate_structure(self, data: pd.DataFrame) -> List[str]:
        """Validate basic data structure"""
        issues = []
        
        if data.empty:
            issues.append("Dataset is empty")
        
        if len(data.columns) == 0:
            issues.append("Dataset has no columns")
        
        if len(data) < 10:
            issues.append("Dataset has very few rows (< 10)")
        
        # Check for completely empty columns
        empty_columns = data.columns[data.isnull().all()].tolist()
        if empty_columns:
            issues.append(f"Columns with all missing values: {empty_columns}")
        
        return issues
    
    def _validate_completeness(self, data: pd.DataFrame, 
                              target_column: Optional[str] = None) -> Dict[str, Any]:
        """Validate data completeness"""
        issues = []
        warnings = []
        recommendations = []
        metrics = {}
        
        total_cells = data.shape[0] * data.shape[1]
        missing_cells = data.isnull().sum().sum()
        missing_percentage = missing_cells / total_cells
        
        metrics['missing_percentage'] = missing_percentage
        metrics['missing_cells'] = missing_cells
        metrics['total_cells'] = total_cells
        
        # Check overall missing data
        max_missing = self.validation_rules['completeness']['max_missing_percentage']
        if missing_percentage > max_missing:
            issues.append(f"High missing data percentage: {missing_percentage:.1%} (max: {max_missing:.1%})")
        elif missing_percentage > max_missing * 0.5:
            warnings.append(f"Moderate missing data percentage: {missing_percentage:.1%}")
        
        # Check critical columns (target column)
        if target_column and target_column in data.columns:
            target_missing = data[target_column].isnull().sum()
            target_missing_pct = target_missing / len(data)
            critical_max = self.validation_rules['completeness']['critical_columns_max_missing']
            
            metrics['target_missing_percentage'] = target_missing_pct
            
            if target_missing_pct > critical_max:
                issues.append(f"Target column has high missing data: {target_missing_pct:.1%}")
            elif target_missing_pct > 0:
                warnings.append(f"Target column has some missing data: {target_missing_pct:.1%}")
        
        # Check individual column completeness
        column_missing = data.isnull().sum() / len(data)
        high_missing_cols = column_missing[column_missing > 0.5].index.tolist()
        
        if high_missing_cols:
            issues.append(f"Columns with >50% missing data: {high_missing_cols}")
        
        # Generate recommendations
        if missing_percentage > 0.1:
            recommendations.append("Consider imputation strategies for missing values")
        
        if target_column and data[target_column].isnull().any():
            recommendations.append("Address missing values in target column before modeling")
        
        return {
            'issues': issues,
            'warnings': warnings,
            'recommendations': recommendations,
            'metrics': metrics
        }
    
    def _validate_accuracy(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Validate data accuracy"""
        issues = []
        warnings = []
        recommendations = []
        metrics = {}
        
        # Check for outliers in numerical columns
        numerical_cols = data.select_dtypes(include=[np.number]).columns
        outlier_counts = {}
        
        for col in numerical_cols:
            if data[col].nunique() > 10:  # Only check columns with sufficient variance
                z_scores = np.abs(stats.zscore(data[col].dropna()))
                outliers = (z_scores > self.validation_rules['accuracy']['outlier_threshold']).sum()
                outlier_counts[col] = outliers
                
                if outliers > len(data) * 0.05:  # More than 5% outliers
                    issues.append(f"Column '{col}' has {outliers} potential outliers")
                elif outliers > 0:
                    warnings.append(f"Column '{col}' has {outliers} potential outliers")
        
        metrics['outlier_counts'] = outlier_counts
        
        # Check for duplicate rows
        duplicate_count = data.duplicated().sum()
        duplicate_percentage = duplicate_count / len(data)
        
        metrics['duplicate_count'] = duplicate_count
        metrics['duplicate_percentage'] = duplicate_percentage
        
        if duplicate_percentage > self.validation_rules['accuracy']['duplicate_threshold']:
            issues.append(f"High duplicate percentage: {duplicate_percentage:.1%}")
        elif duplicate_count > 0:
            warnings.append(f"Dataset has {duplicate_count} duplicate rows")
        
        # Check for impossible values
        for col in numerical_cols:
            if data[col].min() < 0 and col.lower() in ['age', 'height', 'weight', 'price']:
                warnings.append(f"Column '{col}' has negative values which may be invalid")
        
        # Generate recommendations
        if any(count > 0 for count in outlier_counts.values()):
            recommendations.append("Review and handle outliers appropriately")
        
        if duplicate_count > 0:
            recommendations.append("Consider removing duplicate rows")
        
        return {
            'issues': issues,
            'warnings': warnings,
            'recommendations': recommendations,
            'metrics': metrics
        }
    
    def _validate_consistency(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Validate data consistency"""
        issues = []
        warnings = []
        recommendations = []
        metrics = {}
        
        # Check data type consistency
        type_issues = []
        for col in data.columns:
            if data[col].dtype == 'object':
                # Check if object column should be numeric
                try:
                    pd.to_numeric(data[col], errors='raise')
                    type_issues.append(f"Column '{col}' appears numeric but stored as object")
                except:
                    pass
        
        if type_issues:
            warnings.extend(type_issues)
        
        # Check format consistency for categorical columns
        categorical_cols = data.select_dtypes(include=['object']).columns
        format_issues = []
        
        for col in categorical_cols:
            if data[col].nunique() < 50:  # Only check low-cardinality categorical columns
                # Check for inconsistent formatting
                values = data[col].dropna().astype(str)
                if len(values) > 0:
                    # Check for case inconsistencies
                    unique_lower = values.str.lower().nunique()
                    if unique_lower < len(values.unique()):
                        format_issues.append(f"Column '{col}' has case inconsistencies")
                    
                    # Check for whitespace issues
                    if not values.str.strip().equals(values):
                        format_issues.append(f"Column '{col}' has whitespace issues")
        
        if format_issues:
            warnings.extend(format_issues)
        
        # Check range consistency
        range_issues = []
        for col in data.select_dtypes(include=[np.number]).columns:
            if col.lower() in ['age'] and (data[col] < 0).any():
                range_issues.append(f"Column '{col}' has negative ages")
            elif col.lower() in ['height', 'weight'] and (data[col] < 0).any():
                range_issues.append(f"Column '{col}' has negative values")
        
        if range_issues:
            issues.extend(range_issues)
        
        metrics['type_issues'] = len(type_issues)
        metrics['format_issues'] = len(format_issues)
        metrics['range_issues'] = len(range_issues)
        
        # Generate recommendations
        if type_issues:
            recommendations.append("Convert object columns to appropriate data types")
        
        if format_issues:
            recommendations.append("Standardize formatting in categorical columns")
        
        return {
            'issues': issues,
            'warnings': warnings,
            'recommendations': recommendations,
            'metrics': metrics
        }
    
    def _validate_validity(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Validate data validity"""
        issues = []
        warnings = []
        recommendations = []
        metrics = {}
        
        # Check email validity
        email_cols = [col for col in data.columns if 'email' in col.lower()]
        email_issues = 0
        
        for col in email_cols:
            if data[col].dtype == 'object':
                email_pattern = self.validation_rules['validity']['email_pattern']
                valid_emails = data[col].str.match(email_pattern, na=False).sum()
                total_emails = data[col].notna().sum()
                
                if total_emails > 0:
                    validity_rate = valid_emails / total_emails
                    if validity_rate < 0.8:
                        issues.append(f"Column '{col}' has low email validity: {validity_rate:.1%}")
                    elif validity_rate < 0.95:
                        warnings.append(f"Column '{col}' has moderate email validity: {validity_rate:.1%}")
                
                email_issues += total_emails - valid_emails
        
        # Check date validity
        date_cols = [col for col in data.columns if 'date' in col.lower() or 'time' in col.lower()]
        date_issues = 0
        
        for col in date_cols:
            if data[col].dtype == 'object':
                valid_dates = 0
                total_dates = data[col].notna().sum()
                
                if total_dates > 0:
                    for date_format in self.validation_rules['validity']['date_formats']:
                        try:
                            pd.to_datetime(data[col], format=date_format, errors='raise')
                            valid_dates = total_dates
                            break
                        except:
                            continue
                    
                    if valid_dates < total_dates:
                        date_issues += total_dates - valid_dates
                        warnings.append(f"Column '{col}' has invalid date formats")
        
        metrics['email_issues'] = email_issues
        metrics['date_issues'] = date_issues
        
        # Generate recommendations
        if email_issues > 0:
            recommendations.append("Validate and clean email addresses")
        
        if date_issues > 0:
            recommendations.append("Standardize date formats")
        
        return {
            'issues': issues,
            'warnings': warnings,
            'recommendations': recommendations,
            'metrics': metrics
        }
    
    def _validate_uniqueness(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Validate data uniqueness"""
        issues = []
        warnings = []
        recommendations = []
        metrics = {}
        
        # Check for primary key uniqueness
        pk_columns = self.validation_rules['uniqueness']['primary_key_columns']
        
        for col in pk_columns:
            if col in data.columns:
                unique_count = data[col].nunique()
                total_count = len(data)
                
                if unique_count < total_count:
                    issues.append(f"Primary key column '{col}' is not unique")
                elif unique_count == total_count:
                    metrics[f'{col}_unique'] = True
                else:
                    metrics[f'{col}_unique'] = False
        
        # Check for unexpected duplicates
        duplicate_percentage = data.duplicated().sum() / len(data)
        max_duplicates = self.validation_rules['uniqueness']['max_duplicate_percentage']
        
        if duplicate_percentage > max_duplicates:
            issues.append(f"High duplicate percentage: {duplicate_percentage:.1%}")
        elif duplicate_percentage > 0:
            warnings.append(f"Dataset has {data.duplicated().sum()} duplicate rows")
        
        metrics['duplicate_percentage'] = duplicate_percentage
        
        # Generate recommendations
        if duplicate_percentage > 0:
            recommendations.append("Review and handle duplicate rows")
        
        return {
            'issues': issues,
            'warnings': warnings,
            'recommendations': recommendations,
            'metrics': metrics
        }
    
    def _validate_business_logic(self, data: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """Validate business logic rules"""
        issues = []
        warnings = []
        recommendations = []
        metrics = {}
        
        # Check target column distribution
        if target_column in data.columns:
            target_data = data[target_column].dropna()
            
            if target_data.dtype in ['int64', 'float64']:
                # Check for extreme values
                if target_data.min() < 0 and 'price' in target_column.lower():
                    warnings.append("Target column has negative values")
                
                # Check for reasonable ranges
                if 'age' in target_column.lower() and target_data.max() > 120:
                    warnings.append("Target column has unrealistic age values")
            
            # Check class balance for classification
            if target_data.dtype == 'object' or target_data.nunique() < 20:
                value_counts = target_data.value_counts()
                min_class_size = value_counts.min()
                max_class_size = value_counts.max()
                
                if min_class_size < 10:
                    warnings.append("Some classes have very few samples")
                
                imbalance_ratio = max_class_size / min_class_size
                if imbalance_ratio > 10:
                    warnings.append(f"Severe class imbalance: {imbalance_ratio:.1f}:1")
                    recommendations.append("Consider class balancing techniques")
                
                metrics['class_balance_ratio'] = imbalance_ratio
                metrics['min_class_size'] = min_class_size
        
        return {
            'issues': issues,
            'warnings': warnings,
            'recommendations': recommendations,
            'metrics': metrics
        }
    
    def _calculate_validation_score(self, metadata: Dict[str, Any]) -> float:
        """Calculate overall validation score"""
        scores = []
        
        # Completeness score
        if 'completeness' in metadata:
            missing_pct = metadata['completeness'].get('missing_percentage', 0)
            completeness_score = max(0, 1 - missing_pct * 2)  # Penalize missing data
            scores.append(completeness_score)
        
        # Accuracy score
        if 'accuracy' in metadata:
            duplicate_pct = metadata['accuracy'].get('duplicate_percentage', 0)
            outlier_penalty = sum(metadata['accuracy'].get('outlier_counts', {}).values()) / len(metadata['accuracy'].get('outlier_counts', {})) if metadata['accuracy'].get('outlier_counts') else 0
            accuracy_score = max(0, 1 - duplicate_pct - outlier_penalty * 0.01)
            scores.append(accuracy_score)
        
        # Consistency score
        if 'consistency' in metadata:
            total_issues = (metadata['consistency'].get('type_issues', 0) + 
                           metadata['consistency'].get('format_issues', 0) + 
                           metadata['consistency'].get('range_issues', 0))
            consistency_score = max(0, 1 - total_issues * 0.1)
            scores.append(consistency_score)
        
        # Validity score
        if 'validity' in metadata:
            total_issues = metadata['validity'].get('email_issues', 0) + metadata['validity'].get('date_issues', 0)
            validity_score = max(0, 1 - total_issues * 0.01)
            scores.append(validity_score)
        
        # Uniqueness score
        if 'uniqueness' in metadata:
            duplicate_pct = metadata['uniqueness'].get('duplicate_percentage', 0)
            uniqueness_score = max(0, 1 - duplicate_pct)
            scores.append(uniqueness_score)
        
        return np.mean(scores) if scores else 0.0
    
    def add_custom_validator(self, name: str, validator_func: Callable) -> None:
        """Add custom validation function"""
        self.custom_validators[name] = validator_func
        self.logger.info(f"Added custom validator: {name}")
    
    def get_quality_metrics(self, data: pd.DataFrame) -> QualityMetrics:
        """Calculate comprehensive quality metrics"""
        validation_result = self.validate_dataset(data)
        
        # Extract individual scores
        completeness = validation_result.metadata.get('completeness', {}).get('missing_percentage', 0)
        completeness_score = max(0, 1 - completeness)
        
        accuracy = validation_result.metadata.get('accuracy', {})
        duplicate_pct = accuracy.get('duplicate_percentage', 0)
        accuracy_score = max(0, 1 - duplicate_pct)
        
        consistency = validation_result.metadata.get('consistency', {})
        consistency_score = max(0, 1 - (consistency.get('type_issues', 0) + 
                                      consistency.get('format_issues', 0) + 
                                      consistency.get('range_issues', 0)) * 0.1)
        
        validity = validation_result.metadata.get('validity', {})
        validity_score = max(0, 1 - (validity.get('email_issues', 0) + 
                                   validity.get('date_issues', 0)) * 0.01)
        
        uniqueness = validation_result.metadata.get('uniqueness', {})
        uniqueness_score = max(0, 1 - uniqueness.get('duplicate_percentage', 0))
        
        # Timeliness (placeholder - would need timestamp data)
        timeliness = 1.0
        
        overall_score = np.mean([completeness_score, accuracy_score, consistency_score, 
                               validity_score, uniqueness_score, timeliness])
        
        return QualityMetrics(
            completeness=completeness_score,
            accuracy=accuracy_score,
            consistency=consistency_score,
            validity=validity_score,
            uniqueness=uniqueness_score,
            timeliness=timeliness,
            overall_score=overall_score
        )
