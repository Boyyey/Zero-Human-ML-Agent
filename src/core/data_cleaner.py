"""
Data Cleaner Module
Handles automated data cleaning and preprocessing
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, List
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.ensemble import IsolationForest
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class DataCleaner:
    """Handles automated data cleaning and preprocessing"""
    
    def __init__(self):
        self.imputers = {}
        self.encoders = {}
        self.scalers = {}
        self.outlier_detector = None
        self.cleaning_log = []
    
    def clean_data(self, data: pd.DataFrame, target_column: str = None) -> pd.DataFrame:
        """Main data cleaning pipeline"""
        self.cleaning_log = []
        cleaned_data = data.copy()
        
        # Step 1: Handle duplicates
        cleaned_data = self._handle_duplicates(cleaned_data)
        
        # Step 2: Fix data types
        cleaned_data = self._fix_data_types(cleaned_data)
        
        # Step 3: Handle missing values
        cleaned_data = self._handle_missing_values(cleaned_data, target_column)
        
        # Step 4: Handle outliers
        cleaned_data = self._handle_outliers(cleaned_data, target_column)
        
        # Step 5: Encode categorical variables
        cleaned_data = self._encode_categorical_variables(cleaned_data)
        
        # Step 6: Normalize numerical variables
        cleaned_data = self._normalize_numerical_variables(cleaned_data)
        
        return cleaned_data
    
    def _handle_duplicates(self, data: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate rows"""
        initial_rows = len(data)
        data = data.drop_duplicates()
        removed_rows = initial_rows - len(data)
        
        if removed_rows > 0:
            self.cleaning_log.append(f"Removed {removed_rows} duplicate rows")
        
        return data
    
    def _fix_data_types(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fix common data type issues"""
        for col in data.columns:
            # Try to convert to numeric if possible
            if data[col].dtype == 'object':
                # Check if it's actually numeric
                numeric_data = pd.to_numeric(data[col], errors='coerce')
                if not numeric_data.isna().all():
                    # If most values are numeric, convert
                    if numeric_data.isna().sum() / len(data) < 0.5:
                        data[col] = numeric_data
                        self.cleaning_log.append(f"Converted {col} to numeric")
                
                # Check for date columns
                elif self._is_date_column(data[col]):
                    data[col] = pd.to_datetime(data[col], errors='coerce')
                    self.cleaning_log.append(f"Converted {col} to datetime")
        
        return data
    
    def _is_date_column(self, series: pd.Series) -> bool:
        """Check if a column contains date-like data"""
        sample = series.dropna().head(10)
        if len(sample) == 0:
            return False
        
        # Check if any sample looks like a date
        date_patterns = [
            r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
            r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
            r'\d{2}-\d{2}-\d{4}',  # MM-DD-YYYY
            r'\d{1,2}/\d{1,2}/\d{2,4}',  # M/D/YY or MM/DD/YYYY
        ]
        
        for pattern in date_patterns:
            if sample.astype(str).str.match(pattern).any():
                return True
        
        return False
    
    def _handle_missing_values(self, data: pd.DataFrame, target_column: str = None) -> pd.DataFrame:
        """Handle missing values intelligently"""
        cleaned_data = data.copy()
        
        for col in cleaned_data.columns:
            if cleaned_data[col].isnull().sum() > 0:
                missing_count = cleaned_data[col].isnull().sum()
                missing_pct = missing_count / len(cleaned_data) * 100
                
                if missing_pct > 50:
                    # If more than 50% missing, consider dropping the column
                    if col != target_column:
                        cleaned_data = cleaned_data.drop(columns=[col])
                        self.cleaning_log.append(f"Dropped {col} (missing {missing_pct:.1f}%)")
                    else:
                        # For target column, use simple imputation
                        if cleaned_data[col].dtype in ['int64', 'float64']:
                            cleaned_data[col] = cleaned_data[col].fillna(cleaned_data[col].median())
                        else:
                            cleaned_data[col] = cleaned_data[col].fillna(cleaned_data[col].mode()[0])
                        self.cleaning_log.append(f"Filled {col} missing values (target column)")
                else:
                    # Use appropriate imputation strategy
                    if cleaned_data[col].dtype in ['int64', 'float64']:
                        # For numerical columns
                        if missing_pct < 10:
                            # Small amount of missing data - use median
                            cleaned_data[col] = cleaned_data[col].fillna(cleaned_data[col].median())
                        else:
                            # Larger amount - use KNN imputation
                            imputer = KNNImputer(n_neighbors=5)
                            cleaned_data[col] = imputer.fit_transform(cleaned_data[[col]]).flatten()
                        self.cleaning_log.append(f"Filled {col} missing values (numerical)")
                    else:
                        # For categorical columns
                        mode_value = cleaned_data[col].mode()
                        if len(mode_value) > 0:
                            cleaned_data[col] = cleaned_data[col].fillna(mode_value[0])
                        else:
                            cleaned_data[col] = cleaned_data[col].fillna('Unknown')
                        self.cleaning_log.append(f"Filled {col} missing values (categorical)")
        
        return cleaned_data
    
    def _handle_outliers(self, data: pd.DataFrame, target_column: str = None) -> pd.DataFrame:
        """Handle outliers in numerical columns"""
        cleaned_data = data.copy()
        numerical_cols = cleaned_data.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            if col == target_column:
                continue  # Don't remove outliers from target column
            
            # Use IQR method for outlier detection
            Q1 = cleaned_data[col].quantile(0.25)
            Q3 = cleaned_data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = (cleaned_data[col] < lower_bound) | (cleaned_data[col] > upper_bound)
            outlier_count = outliers.sum()
            
            if outlier_count > 0 and outlier_count / len(cleaned_data) < 0.05:  # Less than 5% outliers
                # Cap outliers instead of removing them
                cleaned_data[col] = np.clip(cleaned_data[col], lower_bound, upper_bound)
                self.cleaning_log.append(f"Capped {outlier_count} outliers in {col}")
            elif outlier_count > 0 and outlier_count / len(cleaned_data) >= 0.05:
                # Too many outliers - use isolation forest
                try:
                    iso_forest = IsolationForest(contamination=0.1, random_state=42)
                    outlier_mask = iso_forest.fit_predict(cleaned_data[[col]]) == -1
                    if outlier_mask.sum() < len(cleaned_data) * 0.1:  # Less than 10% outliers
                        cleaned_data = cleaned_data[~outlier_mask]
                        self.cleaning_log.append(f"Removed {outlier_mask.sum()} outliers in {col} using Isolation Forest")
                except:
                    # If isolation forest fails, just cap outliers
                    cleaned_data[col] = np.clip(cleaned_data[col], lower_bound, upper_bound)
                    self.cleaning_log.append(f"Capped {outlier_count} outliers in {col} (fallback)")
        
        return cleaned_data
    
    def _encode_categorical_variables(self, data: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical variables appropriately"""
        cleaned_data = data.copy()
        categorical_cols = cleaned_data.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            unique_count = cleaned_data[col].nunique()
            
            if unique_count <= 2:
                # Binary categorical - use label encoding
                le = LabelEncoder()
                cleaned_data[col] = le.fit_transform(cleaned_data[col].astype(str))
                self.encoders[col] = le
                self.cleaning_log.append(f"Label encoded {col} (binary)")
            
            elif unique_count <= 10:
                # Low cardinality - use one-hot encoding
                dummies = pd.get_dummies(cleaned_data[col], prefix=col, dummy_na=True)
                cleaned_data = pd.concat([cleaned_data.drop(columns=[col]), dummies], axis=1)
                self.cleaning_log.append(f"One-hot encoded {col} ({unique_count} categories)")
            
            else:
                # High cardinality - use target encoding or frequency encoding
                # For now, use frequency encoding
                freq_map = cleaned_data[col].value_counts().to_dict()
                cleaned_data[col] = cleaned_data[col].map(freq_map)
                self.cleaning_log.append(f"Frequency encoded {col} (high cardinality: {unique_count})")
        
        return cleaned_data
    
    def _normalize_numerical_variables(self, data: pd.DataFrame) -> pd.DataFrame:
        """Normalize numerical variables"""
        cleaned_data = data.copy()
        numerical_cols = cleaned_data.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            # Check if column needs normalization (high variance)
            if cleaned_data[col].std() > 1000:  # Arbitrary threshold
                scaler = StandardScaler()
                cleaned_data[col] = scaler.fit_transform(cleaned_data[[col]]).flatten()
                self.scalers[col] = scaler
                self.cleaning_log.append(f"Standardized {col}")
        
        return cleaned_data
    
    def generate_cleaning_report(self, original_data: pd.DataFrame, cleaned_data: pd.DataFrame) -> Dict[str, Any]:
        """Generate a comprehensive cleaning report"""
        report = {
            'summary': {
                'original_shape': original_data.shape,
                'cleaned_shape': cleaned_data.shape,
                'rows_removed': original_data.shape[0] - cleaned_data.shape[0],
                'columns_removed': original_data.shape[1] - cleaned_data.shape[1]
            },
            'cleaning_steps': self.cleaning_log,
            'data_quality_improvements': {
                'missing_values_before': original_data.isnull().sum().sum(),
                'missing_values_after': cleaned_data.isnull().sum().sum(),
                'duplicate_rows_before': original_data.duplicated().sum(),
                'duplicate_rows_after': cleaned_data.duplicated().sum()
            },
            'column_changes': self._analyze_column_changes(original_data, cleaned_data)
        }
        
        return report
    
    def _analyze_column_changes(self, original_data: pd.DataFrame, cleaned_data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze changes in columns during cleaning"""
        changes = {
            'removed_columns': list(set(original_data.columns) - set(cleaned_data.columns)),
            'added_columns': list(set(cleaned_data.columns) - set(original_data.columns)),
            'type_changes': {}
        }
        
        # Check for data type changes
        for col in original_data.columns:
            if col in cleaned_data.columns:
                if original_data[col].dtype != cleaned_data[col].dtype:
                    changes['type_changes'][col] = {
                        'before': str(original_data[col].dtype),
                        'after': str(cleaned_data[col].dtype)
                    }
        
        return changes
    
    def get_data_quality_score(self, data: pd.DataFrame) -> float:
        """Calculate a data quality score (0-100)"""
        score = 100.0
        
        # Deduct points for missing values
        missing_pct = (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
        score -= missing_pct * 0.5  # 0.5 points per 1% missing
        
        # Deduct points for duplicates
        duplicate_pct = (data.duplicated().sum() / len(data)) * 100
        score -= duplicate_pct * 0.3  # 0.3 points per 1% duplicates
        
        # Deduct points for infinite values
        inf_count = np.isinf(data.select_dtypes(include=[np.number])).sum().sum()
        inf_pct = (inf_count / (len(data) * len(data.select_dtypes(include=[np.number]).columns))) * 100
        score -= inf_pct * 1.0  # 1 point per 1% infinite values
        
        # Deduct points for constant columns
        constant_cols = data.nunique() == 1
        constant_pct = (constant_cols.sum() / len(data.columns)) * 100
        score -= constant_pct * 0.2  # 0.2 points per 1% constant columns
        
        return max(0, score)
    
    def suggest_cleaning_actions(self, data: pd.DataFrame) -> List[str]:
        """Suggest cleaning actions based on data analysis"""
        suggestions = []
        
        # Check for missing values
        missing_cols = data.columns[data.isnull().any()].tolist()
        if missing_cols:
            suggestions.append(f"Handle missing values in columns: {', '.join(missing_cols)}")
        
        # Check for duplicates
        if data.duplicated().any():
            suggestions.append(f"Remove {data.duplicated().sum()} duplicate rows")
        
        # Check for constant columns
        constant_cols = data.columns[data.nunique() == 1].tolist()
        if constant_cols:
            suggestions.append(f"Consider removing constant columns: {', '.join(constant_cols)}")
        
        # Check for high cardinality categorical columns
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            if data[col].nunique() > len(data) * 0.5:
                suggestions.append(f"High cardinality in {col}: {data[col].nunique()} unique values")
        
        # Check for potential outliers
        numerical_cols = data.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = ((data[col] < (Q1 - 1.5 * IQR)) | (data[col] > (Q3 + 1.5 * IQR))).sum()
            if outliers > len(data) * 0.05:
                suggestions.append(f"Potential outliers in {col}: {outliers} values")
        
        return suggestions
