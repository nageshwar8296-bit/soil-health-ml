"""
Data processing module for soil health analysis.
Handles data loading, cleaning, and preprocessing.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os


class SoilDataProcessor:
    """
    A class to handle all data processing operations for soil health data.

    This class provides methods for loading, cleaning, and preprocessing
    soil data for machine learning models.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        self.target_column = None

    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load soil data from a CSV file.

        Args:
            filepath: Path to the CSV file

        Returns:
            DataFrame containing the soil data
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Data file not found: {filepath}")

        df = pd.read_csv(filepath)
        print(f"Loaded {len(df)} samples with {len(df.columns)} features")
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the soil dataset by handling missing values and outliers.

        Args:
            df: Raw DataFrame

        Returns:
            Cleaned DataFrame
        """
        df_cleaned = df.copy()

        # Handle missing values
        numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        categorical_cols = df_cleaned.select_dtypes(include=['object']).columns

        # Fill numeric missing values with median
        for col in numeric_cols:
            if df_cleaned[col].isnull().sum() > 0:
                median_val = df_cleaned[col].median()
                df_cleaned[col].fillna(median_val, inplace=True)
                print(f"Filled {col} missing values with median: {median_val:.2f}")

        # Fill categorical missing values with mode
        for col in categorical_cols:
            if df_cleaned[col].isnull().sum() > 0:
                mode_val = df_cleaned[col].mode()[0]
                df_cleaned[col].fillna(mode_val, inplace=True)
                print(f"Filled {col} missing values with mode: {mode_val}")

        # Remove duplicates
        initial_len = len(df_cleaned)
        df_cleaned = df_cleaned.drop_duplicates()
        if len(df_cleaned) < initial_len:
            print(f"Removed {initial_len - len(df_cleaned)} duplicate rows")

        return df_cleaned

    def handle_outliers(self, df: pd.DataFrame, columns: list, method: str = 'iqr') -> pd.DataFrame:
        """
        Handle outliers in specified columns using IQR method.

        Args:
            df: DataFrame with potential outliers
            columns: List of columns to check for outliers
            method: Method to handle outliers ('iqr' or 'zscore')

        Returns:
            DataFrame with outliers handled
        """
        df_processed = df.copy()

        for col in columns:
            if col not in df_processed.columns:
                continue

            if method == 'iqr':
                Q1 = df_processed[col].quantile(0.25)
                Q3 = df_processed[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR

                # Cap outliers instead of removing
                df_processed[col] = df_processed[col].clip(lower_bound, upper_bound)

        return df_processed

    def prepare_features(
        self,
        df: pd.DataFrame,
        target_column: str,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare features for model training.

        Args:
            df: Cleaned DataFrame
            target_column: Name of the target column
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        self.target_column = target_column

        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]

        # Store feature columns
        self.feature_columns = X.columns.tolist()

        # Encode target if categorical
        if y.dtype == 'object':
            y = self.label_encoder.fit_transform(y)

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")

        return X_train, X_test, y_train, y_test

    def save_preprocessors(self, save_dir: str):
        """
        Save the fitted preprocessors for later use.

        Args:
            save_dir: Directory to save preprocessors
        """
        os.makedirs(save_dir, exist_ok=True)

        joblib.dump(self.scaler, os.path.join(save_dir, 'scaler.joblib'))
        joblib.dump(self.label_encoder, os.path.join(save_dir, 'label_encoder.joblib'))
        joblib.dump(self.feature_columns, os.path.join(save_dir, 'feature_columns.joblib'))

        print(f"Preprocessors saved to {save_dir}")

    def load_preprocessors(self, load_dir: str):
        """
        Load previously fitted preprocessors.

        Args:
            load_dir: Directory containing saved preprocessors
        """
        self.scaler = joblib.load(os.path.join(load_dir, 'scaler.joblib'))
        self.label_encoder = joblib.load(os.path.join(load_dir, 'label_encoder.joblib'))
        self.feature_columns = joblib.load(os.path.join(load_dir, 'feature_columns.joblib'))

        print("Preprocessors loaded successfully")

    def transform_new_data(self, data: dict) -> np.ndarray:
        """
        Transform new input data using fitted preprocessors.

        Args:
            data: Dictionary of feature values

        Returns:
            Scaled feature array ready for prediction
        """
        # Create DataFrame with correct column order
        df = pd.DataFrame([data], columns=self.feature_columns)

        # Scale features
        X_scaled = self.scaler.transform(df)

        return X_scaled

    def get_data_summary(self, df: pd.DataFrame) -> dict:
        """
        Generate a summary of the dataset.

        Args:
            df: DataFrame to summarize

        Returns:
            Dictionary containing data summary statistics
        """
        summary = {
            'total_samples': len(df),
            'total_features': len(df.columns),
            'numeric_features': len(df.select_dtypes(include=[np.number]).columns),
            'categorical_features': len(df.select_dtypes(include=['object']).columns),
            'missing_values': df.isnull().sum().sum(),
            'duplicates': df.duplicated().sum()
        }

        return summary


def get_feature_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate detailed statistics for each numeric feature.

    Args:
        df: DataFrame to analyze

    Returns:
        DataFrame with feature statistics
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    stats = []
    for col in numeric_cols:
        stats.append({
            'feature': col,
            'mean': df[col].mean(),
            'std': df[col].std(),
            'min': df[col].min(),
            'max': df[col].max(),
            'median': df[col].median(),
            'skewness': df[col].skew(),
            'missing': df[col].isnull().sum()
        })

    return pd.DataFrame(stats)
