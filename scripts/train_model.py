"""
Script to train and save the soil health classification model.
"""

import os
import sys

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.data_processing import SoilDataProcessor
from src.feature_engineering import SoilFeatureEngineer
from src.model_training import SoilHealthClassifier


def main():
    """Train and save the soil health model."""

    # Paths
    data_path = os.path.join(project_root, 'data', 'soil_data.csv')
    models_dir = os.path.join(project_root, 'models')

    print("=" * 50)
    print("SOIL HEALTH MODEL TRAINING")
    print("=" * 50)

    # 1. Load and process data
    print("\n1. Loading and processing data...")
    processor = SoilDataProcessor()
    df = processor.load_data(data_path)

    # Get data summary
    summary = processor.get_data_summary(df)
    print(f"   - Samples: {summary['total_samples']}")
    print(f"   - Features: {summary['total_features']}")
    print(f"   - Missing values: {summary['missing_values']}")

    # 2. Clean data
    print("\n2. Cleaning data...")
    df_cleaned = processor.clean_data(df)

    # 3. Feature engineering
    print("\n3. Engineering features...")
    engineer = SoilFeatureEngineer()
    df_engineered = engineer.engineer_all_features(df_cleaned)

    # 4. Prepare features for training
    print("\n4. Preparing features...")
    X_train, X_test, y_train, y_test = processor.prepare_features(
        df_engineered,
        target_column='label',
        test_size=0.2,
        random_state=42
    )

    # 5. Train models
    print("\n5. Training models...")
    classifier = SoilHealthClassifier()

    # Train all models with hyperparameter tuning
    results = classifier.train_all_models(
        X_train, y_train,
        tune_hyperparameters=True
    )

    print("\nModel Comparison:")
    print(results[['model_name', 'cv_score']].to_string(index=False))

    # 6. Evaluate best model
    print("\n6. Evaluating best model...")
    metrics = classifier.evaluate_model(X_test, y_test)

    print(f"\nBest Model: {metrics['model_name']}")
    print(f"   - Accuracy:  {metrics['accuracy']:.4f}")
    print(f"   - Precision: {metrics['precision']:.4f}")
    print(f"   - Recall:    {metrics['recall']:.4f}")
    print(f"   - F1 Score:  {metrics['f1_score']:.4f}")

    if metrics.get('roc_auc'):
        print(f"   - ROC AUC:   {metrics['roc_auc']:.4f}")

    # 7. Save model and preprocessors
    print("\n7. Saving model and preprocessors...")
    processor.save_preprocessors(models_dir)
    classifier.save_model(models_dir)

    print("\n" + "=" * 50)
    print("TRAINING COMPLETE!")
    print("=" * 50)
    print(f"\nModel saved to: {models_dir}")
    print("You can now run the Streamlit app for predictions.")


if __name__ == "__main__":
    main()
