"""
Script to generate a realistic sample dataset for soil health analysis.
Based on typical soil conditions for various crops.
"""

import pandas as pd
import numpy as np
import os

# Set random seed for reproducibility
np.random.seed(42)

# Crop configurations with typical soil requirements
CROP_CONFIGS = {
    'rice': {
        'N': (80, 120, 10),      # (mean, target, std)
        'P': (40, 60, 8),
        'K': (40, 60, 8),
        'temperature': (22, 27, 3),
        'humidity': (80, 90, 8),
        'ph': (5.5, 6.8, 0.4),
        'rainfall': (180, 250, 40)
    },
    'wheat': {
        'N': (60, 100, 12),
        'P': (30, 50, 8),
        'K': (30, 50, 8),
        'temperature': (15, 22, 3),
        'humidity': (55, 70, 10),
        'ph': (6.2, 7.2, 0.3),
        'rainfall': (60, 90, 20)
    },
    'maize': {
        'N': (80, 110, 12),
        'P': (40, 60, 8),
        'K': (30, 45, 8),
        'temperature': (20, 28, 4),
        'humidity': (65, 80, 10),
        'ph': (5.8, 7.0, 0.4),
        'rainfall': (70, 100, 25)
    },
    'cotton': {
        'N': (70, 100, 12),
        'P': (35, 50, 8),
        'K': (20, 35, 6),
        'temperature': (22, 30, 4),
        'humidity': (55, 70, 10),
        'ph': (6.2, 7.5, 0.4),
        'rainfall': (60, 90, 20)
    },
    'sugarcane': {
        'N': (90, 120, 12),
        'P': (55, 75, 10),
        'K': (55, 75, 10),
        'temperature': (25, 32, 4),
        'humidity': (75, 90, 8),
        'ph': (6.2, 7.5, 0.4),
        'rainfall': (130, 180, 35)
    },
    'potato': {
        'N': (70, 90, 10),
        'P': (55, 75, 10),
        'K': (55, 75, 10),
        'temperature': (16, 22, 3),
        'humidity': (60, 75, 8),
        'ph': (5.2, 6.2, 0.3),
        'rainfall': (55, 75, 15)
    },
    'tomato': {
        'N': (90, 110, 10),
        'P': (45, 60, 8),
        'K': (55, 75, 10),
        'temperature': (20, 27, 3),
        'humidity': (55, 70, 10),
        'ph': (6.2, 6.8, 0.3),
        'rainfall': (50, 70, 15)
    }
}


def generate_crop_samples(crop_name: str, config: dict, n_samples: int) -> pd.DataFrame:
    """
    Generate sample data for a specific crop.

    Args:
        crop_name: Name of the crop
        config: Configuration dictionary with parameter ranges
        n_samples: Number of samples to generate

    Returns:
        DataFrame with generated samples
    """
    data = {'label': [crop_name] * n_samples}

    for param, (low, high, std) in config.items():
        mean = (low + high) / 2
        values = np.random.normal(mean, std, n_samples)

        # Clip to reasonable ranges
        if param == 'ph':
            values = np.clip(values, 3.5, 9.5)
        elif param == 'humidity':
            values = np.clip(values, 20, 100)
        elif param == 'temperature':
            values = np.clip(values, 5, 45)
        else:
            values = np.clip(values, 0, None)

        # Round appropriately
        if param == 'ph':
            values = np.round(values, 2)
        elif param in ['N', 'P', 'K', 'rainfall']:
            values = np.round(values, 1)
        else:
            values = np.round(values, 1)

        data[param] = values

    return pd.DataFrame(data)


def generate_dataset(samples_per_crop: int = 200) -> pd.DataFrame:
    """
    Generate complete dataset for all crops.

    Args:
        samples_per_crop: Number of samples per crop

    Returns:
        Complete dataset DataFrame
    """
    all_data = []

    for crop_name, config in CROP_CONFIGS.items():
        crop_data = generate_crop_samples(crop_name, config, samples_per_crop)
        all_data.append(crop_data)
        print(f"Generated {samples_per_crop} samples for {crop_name}")

    dataset = pd.concat(all_data, ignore_index=True)

    # Shuffle the dataset
    dataset = dataset.sample(frac=1, random_state=42).reset_index(drop=True)

    # Add some noise and missing values for realism
    # Add 1% missing values randomly
    mask = np.random.random(dataset.shape) < 0.01
    mask[:, -1] = False  # Don't add missing to label
    dataset = dataset.mask(mask)

    return dataset


def main():
    """Generate and save sample dataset."""
    print("Generating soil health dataset...")

    # Generate dataset
    dataset = generate_dataset(samples_per_crop=200)

    # Create data directory
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    os.makedirs(data_dir, exist_ok=True)

    # Save dataset
    output_path = os.path.join(data_dir, 'soil_data.csv')
    dataset.to_csv(output_path, index=False)

    print(f"\nDataset saved to: {output_path}")
    print(f"Total samples: {len(dataset)}")
    print(f"Features: {list(dataset.columns)}")
    print(f"Crops: {dataset['label'].unique().tolist()}")

    # Print summary statistics
    print("\nDataset Summary:")
    print(dataset.describe())

    # Print class distribution
    print("\nClass Distribution:")
    print(dataset['label'].value_counts())


if __name__ == "__main__":
    main()
