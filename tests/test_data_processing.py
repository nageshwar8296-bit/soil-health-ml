"""
Unit tests for data processing module.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_processing import SoilDataProcessor, get_feature_statistics
from src.feature_engineering import SoilFeatureEngineer
from src.model_training import SoilHealthClassifier


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    n_samples = 100

    data = {
        'N': np.random.uniform(50, 120, n_samples),
        'P': np.random.uniform(30, 80, n_samples),
        'K': np.random.uniform(30, 100, n_samples),
        'temperature': np.random.uniform(15, 35, n_samples),
        'humidity': np.random.uniform(50, 95, n_samples),
        'ph': np.random.uniform(5, 8, n_samples),
        'rainfall': np.random.uniform(50, 250, n_samples),
        'label': np.random.choice(['rice', 'wheat', 'maize'], n_samples)
    }

    return pd.DataFrame(data)


@pytest.fixture
def processor():
    """Create a SoilDataProcessor instance."""
    return SoilDataProcessor()


@pytest.fixture
def engineer():
    """Create a SoilFeatureEngineer instance."""
    return SoilFeatureEngineer()


class TestSoilDataProcessor:
    """Tests for SoilDataProcessor class."""

    def test_clean_data_handles_missing_values(self, processor, sample_data):
        """Test that clean_data handles missing values correctly."""
        # Add missing values
        sample_data.loc[0, 'N'] = np.nan
        sample_data.loc[1, 'P'] = np.nan

        cleaned = processor.clean_data(sample_data)

        assert cleaned.isnull().sum().sum() == 0
        assert len(cleaned) == len(sample_data)

    def test_clean_data_removes_duplicates(self, processor, sample_data):
        """Test that clean_data removes duplicate rows."""
        # Add duplicate
        sample_data = pd.concat([sample_data, sample_data.iloc[[0]]], ignore_index=True)

        cleaned = processor.clean_data(sample_data)

        assert len(cleaned) == len(sample_data) - 1

    def test_prepare_features_returns_correct_shapes(self, processor, sample_data):
        """Test that prepare_features returns correctly shaped arrays."""
        X_train, X_test, y_train, y_test = processor.prepare_features(
            sample_data, 'label', test_size=0.2
        )

        total_samples = len(sample_data)
        expected_train = int(total_samples * 0.8)
        expected_test = total_samples - expected_train

        assert len(X_train) == expected_train
        assert len(X_test) == expected_test
        assert len(y_train) == expected_train
        assert len(y_test) == expected_test

    def test_prepare_features_scales_data(self, processor, sample_data):
        """Test that prepare_features scales the data."""
        X_train, X_test, y_train, y_test = processor.prepare_features(
            sample_data, 'label'
        )

        # Scaled data should have mean close to 0 and std close to 1
        assert np.abs(X_train.mean()) < 0.5
        assert np.abs(X_train.std() - 1) < 0.5

    def test_get_data_summary(self, processor, sample_data):
        """Test data summary generation."""
        summary = processor.get_data_summary(sample_data)

        assert summary['total_samples'] == len(sample_data)
        assert summary['total_features'] == len(sample_data.columns)
        assert 'missing_values' in summary
        assert 'duplicates' in summary

    def test_handle_outliers(self, processor, sample_data):
        """Test outlier handling."""
        # Add extreme outlier
        sample_data.loc[0, 'N'] = 1000

        processed = processor.handle_outliers(sample_data, ['N'])

        # Outlier should be clipped
        assert processed['N'].max() < 1000


class TestSoilFeatureEngineer:
    """Tests for SoilFeatureEngineer class."""

    def test_create_nutrient_ratios(self, engineer, sample_data):
        """Test nutrient ratio feature creation."""
        result = engineer.create_nutrient_ratios(sample_data)

        assert 'N_P_ratio' in result.columns
        assert 'N_K_ratio' in result.columns
        assert 'P_K_ratio' in result.columns
        assert 'NPK_total' in result.columns

    def test_create_environmental_features(self, engineer, sample_data):
        """Test environmental feature creation."""
        result = engineer.create_environmental_features(sample_data)

        assert 'temp_humidity_index' in result.columns
        assert 'ph_category' in result.columns

    def test_create_soil_quality_index(self, engineer, sample_data):
        """Test soil quality index creation."""
        result = engineer.create_soil_quality_index(sample_data)

        assert 'soil_quality_index' in result.columns
        # Index should be between 0 and 1
        assert result['soil_quality_index'].min() >= 0
        assert result['soil_quality_index'].max() <= 1

    def test_engineer_all_features(self, engineer, sample_data):
        """Test that all features are created."""
        result = engineer.engineer_all_features(sample_data)

        # Should have more columns than original
        assert len(result.columns) > len(sample_data.columns)
        assert len(engineer.created_features) > 0


class TestSoilHealthClassifier:
    """Tests for SoilHealthClassifier class."""

    def test_train_single_model(self, sample_data, processor):
        """Test training a single model."""
        X_train, X_test, y_train, y_test = processor.prepare_features(
            sample_data, 'label'
        )

        classifier = SoilHealthClassifier()
        result = classifier.train_single_model(X_train, y_train, 'random_forest')

        assert result['model_name'] == 'random_forest'
        assert 'cv_score' in result
        assert result['cv_score'] > 0

    def test_train_all_models(self, sample_data, processor):
        """Test training all models."""
        X_train, X_test, y_train, y_test = processor.prepare_features(
            sample_data, 'label'
        )

        classifier = SoilHealthClassifier()
        results = classifier.train_all_models(X_train, y_train)

        assert len(results) == len(classifier.model_configs)
        assert classifier.best_model is not None
        assert classifier.best_model_name is not None

    def test_evaluate_model(self, sample_data, processor):
        """Test model evaluation."""
        X_train, X_test, y_train, y_test = processor.prepare_features(
            sample_data, 'label'
        )

        classifier = SoilHealthClassifier()
        classifier.train_single_model(X_train, y_train, 'random_forest')
        classifier.best_model = classifier.models['random_forest']
        classifier.best_model_name = 'random_forest'

        metrics = classifier.evaluate_model(X_test, y_test)

        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert metrics['accuracy'] >= 0 and metrics['accuracy'] <= 1

    def test_predict(self, sample_data, processor):
        """Test prediction."""
        X_train, X_test, y_train, y_test = processor.prepare_features(
            sample_data, 'label'
        )

        classifier = SoilHealthClassifier()
        classifier.train_single_model(X_train, y_train, 'random_forest')
        classifier.best_model = classifier.models['random_forest']

        predictions = classifier.predict(X_test)

        assert len(predictions) == len(X_test)


class TestFeatureStatistics:
    """Tests for utility functions."""

    def test_get_feature_statistics(self, sample_data):
        """Test feature statistics calculation."""
        stats = get_feature_statistics(sample_data)

        assert 'feature' in stats.columns
        assert 'mean' in stats.columns
        assert 'std' in stats.columns
        assert len(stats) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
