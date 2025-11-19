"""
Model training module for soil health classification.
Implements multiple ML algorithms with hyperparameter tuning.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
import joblib
import os
import json
from datetime import datetime


class SoilHealthClassifier:
    """
    A comprehensive classifier for soil health prediction.
    Supports multiple algorithms and hyperparameter tuning.
    """

    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.training_history = []

        # Define available models with default parameters
        self.model_configs = {
            'logistic_regression': {
                'model': LogisticRegression(max_iter=1000, random_state=42),
                'params': {
                    'C': [0.1, 1, 10],
                    'solver': ['lbfgs', 'liblinear']
                }
            },
            'random_forest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, None],
                    'min_samples_split': [2, 5]
                }
            },
            'gradient_boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.01, 0.1],
                    'max_depth': [3, 5]
                }
            },
            'svm': {
                'model': SVC(probability=True, random_state=42),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear']
                }
            },
            'knn': {
                'model': KNeighborsClassifier(),
                'params': {
                    'n_neighbors': [3, 5, 7],
                    'weights': ['uniform', 'distance']
                }
            },
            'decision_tree': {
                'model': DecisionTreeClassifier(random_state=42),
                'params': {
                    'max_depth': [5, 10, 15, None],
                    'min_samples_split': [2, 5, 10]
                }
            }
        }

    def train_single_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_name: str,
        tune_hyperparameters: bool = False
    ) -> Dict[str, Any]:
        """
        Train a single model with optional hyperparameter tuning.

        Args:
            X_train: Training features
            y_train: Training labels
            model_name: Name of the model to train
            tune_hyperparameters: Whether to perform grid search

        Returns:
            Dictionary with training results
        """
        if model_name not in self.model_configs:
            raise ValueError(f"Unknown model: {model_name}")

        config = self.model_configs[model_name]

        if tune_hyperparameters:
            print(f"Tuning {model_name} hyperparameters...")
            grid_search = GridSearchCV(
                config['model'],
                config['params'],
                cv=5,
                scoring='accuracy',
                n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            cv_score = grid_search.best_score_
        else:
            model = config['model']
            model.fit(X_train, y_train)
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            cv_score = cv_scores.mean()
            best_params = model.get_params()

        self.models[model_name] = model

        result = {
            'model_name': model_name,
            'cv_score': cv_score,
            'best_params': best_params,
            'trained_at': datetime.now().isoformat()
        }

        self.training_history.append(result)
        print(f"{model_name} - CV Score: {cv_score:.4f}")

        return result

    def train_all_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        tune_hyperparameters: bool = False
    ) -> pd.DataFrame:
        """
        Train all available models and compare their performance.

        Args:
            X_train: Training features
            y_train: Training labels
            tune_hyperparameters: Whether to perform grid search

        Returns:
            DataFrame with comparison of all models
        """
        results = []

        for model_name in self.model_configs.keys():
            print(f"\nTraining {model_name}...")
            result = self.train_single_model(
                X_train, y_train, model_name, tune_hyperparameters
            )
            results.append(result)

        # Create comparison DataFrame
        comparison_df = pd.DataFrame(results)
        comparison_df = comparison_df.sort_values('cv_score', ascending=False)

        # Set best model
        best_result = comparison_df.iloc[0]
        self.best_model_name = best_result['model_name']
        self.best_model = self.models[self.best_model_name]

        print(f"\nBest Model: {self.best_model_name} (CV Score: {best_result['cv_score']:.4f})")

        return comparison_df

    def evaluate_model(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = None
    ) -> Dict[str, Any]:
        """
        Evaluate a trained model on test data.

        Args:
            X_test: Test features
            y_test: Test labels
            model_name: Name of model to evaluate (uses best if None)

        Returns:
            Dictionary with evaluation metrics
        """
        if model_name is None:
            model_name = self.best_model_name
            model = self.best_model
        else:
            model = self.models.get(model_name)

        if model is None:
            raise ValueError(f"Model {model_name} not found. Train it first.")

        # Make predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

        # Calculate metrics
        metrics = {
            'model_name': model_name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted')
        }

        # Add ROC AUC for multi-class
        if y_proba is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(
                    y_test, y_proba, multi_class='ovr', average='weighted'
                )
            except ValueError:
                metrics['roc_auc'] = None

        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred).tolist()

        # Classification report
        metrics['classification_report'] = classification_report(
            y_test, y_pred, output_dict=True
        )

        return metrics

    def get_feature_importance(self, model_name: str = None) -> pd.DataFrame:
        """
        Get feature importance for tree-based models.

        Args:
            model_name: Name of model (uses best if None)

        Returns:
            DataFrame with feature importances
        """
        if model_name is None:
            model_name = self.best_model_name
            model = self.best_model
        else:
            model = self.models.get(model_name)

        if not hasattr(model, 'feature_importances_'):
            print(f"{model_name} doesn't support feature_importances_")
            return None

        importances = model.feature_importances_
        return importances

    def predict(self, X: np.ndarray, model_name: str = None) -> np.ndarray:
        """
        Make predictions using a trained model.

        Args:
            X: Features to predict
            model_name: Name of model to use (uses best if None)

        Returns:
            Predicted labels
        """
        if model_name is None:
            model = self.best_model
        else:
            model = self.models.get(model_name)

        if model is None:
            raise ValueError("No trained model available")

        return model.predict(X)

    def predict_proba(self, X: np.ndarray, model_name: str = None) -> np.ndarray:
        """
        Get prediction probabilities.

        Args:
            X: Features to predict
            model_name: Name of model to use (uses best if None)

        Returns:
            Prediction probabilities
        """
        if model_name is None:
            model = self.best_model
        else:
            model = self.models.get(model_name)

        if model is None:
            raise ValueError("No trained model available")

        return model.predict_proba(X)

    def save_model(self, save_dir: str, model_name: str = None):
        """
        Save a trained model to disk.

        Args:
            save_dir: Directory to save model
            model_name: Name of model to save (saves best if None)
        """
        os.makedirs(save_dir, exist_ok=True)

        if model_name is None:
            model_name = self.best_model_name
            model = self.best_model
        else:
            model = self.models.get(model_name)

        if model is None:
            raise ValueError(f"Model {model_name} not found")

        # Save model
        model_path = os.path.join(save_dir, f'{model_name}_model.joblib')
        joblib.dump(model, model_path)

        # Save metadata
        metadata = {
            'model_name': model_name,
            'saved_at': datetime.now().isoformat(),
            'training_history': self.training_history
        }
        metadata_path = os.path.join(save_dir, f'{model_name}_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"Model saved to {model_path}")

    def load_model(self, model_path: str) -> Any:
        """
        Load a trained model from disk.

        Args:
            model_path: Path to saved model

        Returns:
            Loaded model
        """
        model = joblib.load(model_path)
        model_name = os.path.basename(model_path).replace('_model.joblib', '')

        self.models[model_name] = model
        self.best_model = model
        self.best_model_name = model_name

        print(f"Model loaded: {model_name}")
        return model


def compare_models_visualization_data(results_df: pd.DataFrame) -> Dict[str, List]:
    """
    Prepare model comparison data for visualization.

    Args:
        results_df: DataFrame with model comparison results

    Returns:
        Dictionary with visualization data
    """
    return {
        'models': results_df['model_name'].tolist(),
        'cv_scores': results_df['cv_score'].tolist()
    }
