"""
Feature engineering module for soil health analysis.
Creates derived features and performs feature selection.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.decomposition import PCA


class SoilFeatureEngineer:
    """
    A class for creating and selecting features for soil health prediction.
    """

    def __init__(self):
        self.created_features = []
        self.selected_features = None

    def create_nutrient_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create ratio features between key soil nutrients.

        Args:
            df: DataFrame with soil nutrient columns

        Returns:
            DataFrame with additional ratio features
        """
        df_engineered = df.copy()

        # Common nutrient ratios used in soil science
        if 'N' in df.columns and 'P' in df.columns:
            df_engineered['N_P_ratio'] = df['N'] / (df['P'] + 0.001)
            self.created_features.append('N_P_ratio')

        if 'N' in df.columns and 'K' in df.columns:
            df_engineered['N_K_ratio'] = df['N'] / (df['K'] + 0.001)
            self.created_features.append('N_K_ratio')

        if 'P' in df.columns and 'K' in df.columns:
            df_engineered['P_K_ratio'] = df['P'] / (df['K'] + 0.001)
            self.created_features.append('P_K_ratio')

        # NPK balance indicator
        if all(col in df.columns for col in ['N', 'P', 'K']):
            df_engineered['NPK_total'] = df['N'] + df['P'] + df['K']
            df_engineered['NPK_balance'] = df_engineered[['N', 'P', 'K']].std(axis=1)
            self.created_features.extend(['NPK_total', 'NPK_balance'])

        return df_engineered

    def create_environmental_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features from environmental conditions.

        Args:
            df: DataFrame with environmental columns

        Returns:
            DataFrame with additional environmental features
        """
        df_engineered = df.copy()

        # Temperature-humidity interaction
        if 'temperature' in df.columns and 'humidity' in df.columns:
            df_engineered['temp_humidity_index'] = (
                df['temperature'] * df['humidity'] / 100
            )
            self.created_features.append('temp_humidity_index')

        # Rainfall effectiveness
        if 'rainfall' in df.columns and 'temperature' in df.columns:
            df_engineered['rainfall_effectiveness'] = (
                df['rainfall'] / (df['temperature'] + 1)
            )
            self.created_features.append('rainfall_effectiveness')

        # pH categories
        if 'ph' in df.columns:
            df_engineered['ph_category'] = pd.cut(
                df['ph'],
                bins=[0, 5.5, 6.5, 7.5, 14],
                labels=[0, 1, 2, 3]  # Acidic, Slightly Acidic, Neutral, Alkaline
            ).astype(float)
            self.created_features.append('ph_category')

        return df_engineered

    def create_soil_quality_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create a composite soil quality index.

        Args:
            df: DataFrame with soil properties

        Returns:
            DataFrame with soil quality index
        """
        df_engineered = df.copy()

        # Normalize key indicators and combine
        quality_factors = []

        if 'N' in df.columns:
            n_norm = (df['N'] - df['N'].min()) / (df['N'].max() - df['N'].min() + 0.001)
            quality_factors.append(n_norm)

        if 'P' in df.columns:
            p_norm = (df['P'] - df['P'].min()) / (df['P'].max() - df['P'].min() + 0.001)
            quality_factors.append(p_norm)

        if 'K' in df.columns:
            k_norm = (df['K'] - df['K'].min()) / (df['K'].max() - df['K'].min() + 0.001)
            quality_factors.append(k_norm)

        if quality_factors:
            df_engineered['soil_quality_index'] = np.mean(quality_factors, axis=0)
            self.created_features.append('soil_quality_index')

        return df_engineered

    def select_best_features(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        k: int = 10,
        method: str = 'f_classif'
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Select the k best features using statistical tests.

        Args:
            X: Feature matrix
            y: Target array
            feature_names: List of feature names
            k: Number of features to select
            method: Selection method ('f_classif' or 'mutual_info')

        Returns:
            Tuple of (selected features array, selected feature names)
        """
        if method == 'f_classif':
            selector = SelectKBest(f_classif, k=min(k, X.shape[1]))
        else:
            selector = SelectKBest(mutual_info_classif, k=min(k, X.shape[1]))

        X_selected = selector.fit_transform(X, y)

        # Get selected feature names
        mask = selector.get_support()
        self.selected_features = [name for name, selected in zip(feature_names, mask) if selected]

        # Get feature scores
        scores = selector.scores_
        feature_scores = sorted(
            zip(feature_names, scores),
            key=lambda x: x[1],
            reverse=True
        )

        print("Feature Importance Scores:")
        for name, score in feature_scores[:k]:
            print(f"  {name}: {score:.4f}")

        return X_selected, self.selected_features

    def apply_pca(
        self,
        X: np.ndarray,
        n_components: int = None,
        variance_threshold: float = 0.95
    ) -> Tuple[np.ndarray, PCA]:
        """
        Apply PCA for dimensionality reduction.

        Args:
            X: Feature matrix
            n_components: Number of components (if None, use variance_threshold)
            variance_threshold: Minimum cumulative variance to retain

        Returns:
            Tuple of (transformed data, fitted PCA object)
        """
        if n_components is None:
            # Find number of components for desired variance
            pca_temp = PCA()
            pca_temp.fit(X)
            cumsum = np.cumsum(pca_temp.explained_variance_ratio_)
            n_components = np.argmax(cumsum >= variance_threshold) + 1

        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X)

        print(f"PCA: Reduced to {n_components} components")
        print(f"Explained variance: {sum(pca.explained_variance_ratio_):.2%}")

        return X_pca, pca

    def engineer_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering steps.

        Args:
            df: Original DataFrame

        Returns:
            DataFrame with all engineered features
        """
        df_engineered = df.copy()

        # Apply all feature creation methods
        df_engineered = self.create_nutrient_ratios(df_engineered)
        df_engineered = self.create_environmental_features(df_engineered)
        df_engineered = self.create_soil_quality_index(df_engineered)

        print(f"Created {len(self.created_features)} new features:")
        for feat in self.created_features:
            print(f"  - {feat}")

        return df_engineered


def get_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate correlation matrix for numeric features.

    Args:
        df: DataFrame to analyze

    Returns:
        Correlation matrix DataFrame
    """
    numeric_df = df.select_dtypes(include=[np.number])
    return numeric_df.corr()


def identify_highly_correlated(df: pd.DataFrame, threshold: float = 0.9) -> List[Tuple[str, str, float]]:
    """
    Identify pairs of highly correlated features.

    Args:
        df: DataFrame to analyze
        threshold: Correlation threshold

    Returns:
        List of (feature1, feature2, correlation) tuples
    """
    corr_matrix = get_correlation_matrix(df)

    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) >= threshold:
                high_corr_pairs.append((
                    corr_matrix.columns[i],
                    corr_matrix.columns[j],
                    corr_matrix.iloc[i, j]
                ))

    return high_corr_pairs
