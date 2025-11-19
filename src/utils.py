"""
Utility functions for the soil health ML project.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any
import os


# Crop recommendations based on soil conditions
CROP_RECOMMENDATIONS = {
    'rice': {
        'N': (80, 120),
        'P': (40, 60),
        'K': (40, 60),
        'ph': (5.5, 7.0),
        'humidity': (70, 100),
        'temperature': (20, 35),
        'rainfall': (150, 300)
    },
    'wheat': {
        'N': (60, 100),
        'P': (30, 50),
        'K': (30, 50),
        'ph': (6.0, 7.5),
        'humidity': (50, 80),
        'temperature': (15, 25),
        'rainfall': (50, 100)
    },
    'maize': {
        'N': (80, 120),
        'P': (40, 60),
        'K': (30, 50),
        'ph': (5.5, 7.5),
        'humidity': (60, 90),
        'temperature': (18, 32),
        'rainfall': (60, 110)
    },
    'cotton': {
        'N': (60, 100),
        'P': (30, 50),
        'K': (20, 40),
        'ph': (6.0, 8.0),
        'humidity': (50, 80),
        'temperature': (20, 35),
        'rainfall': (50, 110)
    },
    'sugarcane': {
        'N': (80, 120),
        'P': (50, 80),
        'K': (50, 80),
        'ph': (6.0, 8.0),
        'humidity': (70, 100),
        'temperature': (20, 35),
        'rainfall': (100, 200)
    },
    'potato': {
        'N': (60, 100),
        'P': (50, 80),
        'K': (50, 80),
        'ph': (5.0, 6.5),
        'humidity': (60, 80),
        'temperature': (15, 25),
        'rainfall': (50, 80)
    },
    'tomato': {
        'N': (80, 120),
        'P': (40, 60),
        'K': (50, 80),
        'ph': (6.0, 7.0),
        'humidity': (50, 80),
        'temperature': (18, 30),
        'rainfall': (40, 80)
    }
}

# Fertilizer recommendations
FERTILIZER_RECOMMENDATIONS = {
    'low_N': {
        'recommendation': 'Apply Urea or Ammonium Sulfate',
        'dosage': '100-150 kg/hectare',
        'organic_alternative': 'Compost, blood meal, or fish emulsion'
    },
    'high_N': {
        'recommendation': 'Reduce nitrogen fertilizers',
        'dosage': 'Skip nitrogen application',
        'organic_alternative': 'Plant nitrogen-fixing cover crops'
    },
    'low_P': {
        'recommendation': 'Apply Single Super Phosphate (SSP)',
        'dosage': '50-100 kg/hectare',
        'organic_alternative': 'Bone meal or rock phosphate'
    },
    'high_P': {
        'recommendation': 'Reduce phosphorus fertilizers',
        'dosage': 'Skip phosphorus application',
        'organic_alternative': 'Avoid adding phosphorus-rich amendments'
    },
    'low_K': {
        'recommendation': 'Apply Muriate of Potash (MOP)',
        'dosage': '50-100 kg/hectare',
        'organic_alternative': 'Wood ash or kelp meal'
    },
    'high_K': {
        'recommendation': 'Reduce potassium fertilizers',
        'dosage': 'Skip potassium application',
        'organic_alternative': 'Avoid adding potassium-rich amendments'
    },
    'acidic_soil': {
        'recommendation': 'Apply agricultural lime',
        'dosage': '2-4 tons/hectare based on pH',
        'organic_alternative': 'Wood ash or oyster shell'
    },
    'alkaline_soil': {
        'recommendation': 'Apply sulfur or aluminum sulfate',
        'dosage': '200-500 kg/hectare based on pH',
        'organic_alternative': 'Elemental sulfur or peat moss'
    }
}


def get_crop_recommendations(soil_data: Dict[str, float]) -> List[Dict[str, Any]]:
    """
    Get crop recommendations based on soil conditions.

    Args:
        soil_data: Dictionary with soil properties

    Returns:
        List of recommended crops with suitability scores
    """
    recommendations = []

    for crop, requirements in CROP_RECOMMENDATIONS.items():
        score = 0
        total_checks = 0
        details = []

        for param, (min_val, max_val) in requirements.items():
            if param in soil_data:
                total_checks += 1
                value = soil_data[param]

                if min_val <= value <= max_val:
                    score += 1
                    details.append(f"{param}: {value:.1f} (optimal)")
                elif value < min_val:
                    details.append(f"{param}: {value:.1f} (low, need {min_val}-{max_val})")
                else:
                    details.append(f"{param}: {value:.1f} (high, need {min_val}-{max_val})")

        if total_checks > 0:
            suitability = (score / total_checks) * 100
            recommendations.append({
                'crop': crop.title(),
                'suitability': suitability,
                'score': f"{score}/{total_checks}",
                'details': details
            })

    # Sort by suitability
    recommendations.sort(key=lambda x: x['suitability'], reverse=True)

    return recommendations


def get_fertilizer_recommendations(soil_data: Dict[str, float]) -> List[Dict[str, str]]:
    """
    Get fertilizer recommendations based on soil nutrient levels.

    Args:
        soil_data: Dictionary with soil properties

    Returns:
        List of fertilizer recommendations
    """
    recommendations = []

    # Check nitrogen
    if 'N' in soil_data:
        if soil_data['N'] < 50:
            rec = FERTILIZER_RECOMMENDATIONS['low_N'].copy()
            rec['nutrient'] = 'Nitrogen (N)'
            rec['status'] = 'Low'
            recommendations.append(rec)
        elif soil_data['N'] > 120:
            rec = FERTILIZER_RECOMMENDATIONS['high_N'].copy()
            rec['nutrient'] = 'Nitrogen (N)'
            rec['status'] = 'High'
            recommendations.append(rec)

    # Check phosphorus
    if 'P' in soil_data:
        if soil_data['P'] < 30:
            rec = FERTILIZER_RECOMMENDATIONS['low_P'].copy()
            rec['nutrient'] = 'Phosphorus (P)'
            rec['status'] = 'Low'
            recommendations.append(rec)
        elif soil_data['P'] > 80:
            rec = FERTILIZER_RECOMMENDATIONS['high_P'].copy()
            rec['nutrient'] = 'Phosphorus (P)'
            rec['status'] = 'High'
            recommendations.append(rec)

    # Check potassium
    if 'K' in soil_data:
        if soil_data['K'] < 30:
            rec = FERTILIZER_RECOMMENDATIONS['low_K'].copy()
            rec['nutrient'] = 'Potassium (K)'
            rec['status'] = 'Low'
            recommendations.append(rec)
        elif soil_data['K'] > 100:
            rec = FERTILIZER_RECOMMENDATIONS['high_K'].copy()
            rec['nutrient'] = 'Potassium (K)'
            rec['status'] = 'High'
            recommendations.append(rec)

    # Check pH
    if 'ph' in soil_data:
        if soil_data['ph'] < 5.5:
            rec = FERTILIZER_RECOMMENDATIONS['acidic_soil'].copy()
            rec['nutrient'] = 'Soil pH'
            rec['status'] = 'Acidic'
            recommendations.append(rec)
        elif soil_data['ph'] > 8.0:
            rec = FERTILIZER_RECOMMENDATIONS['alkaline_soil'].copy()
            rec['nutrient'] = 'Soil pH'
            rec['status'] = 'Alkaline'
            recommendations.append(rec)

    return recommendations


def create_soil_health_report(soil_data: Dict[str, float], prediction: str) -> Dict[str, Any]:
    """
    Create a comprehensive soil health report.

    Args:
        soil_data: Dictionary with soil properties
        prediction: Predicted crop label

    Returns:
        Complete soil health report
    """
    report = {
        'predicted_crop': prediction,
        'soil_properties': soil_data,
        'crop_recommendations': get_crop_recommendations(soil_data),
        'fertilizer_recommendations': get_fertilizer_recommendations(soil_data),
        'health_indicators': analyze_soil_health(soil_data)
    }

    return report


def analyze_soil_health(soil_data: Dict[str, float]) -> Dict[str, str]:
    """
    Analyze overall soil health indicators.

    Args:
        soil_data: Dictionary with soil properties

    Returns:
        Health indicators assessment
    """
    indicators = {}

    # NPK balance
    if all(k in soil_data for k in ['N', 'P', 'K']):
        npk_values = [soil_data['N'], soil_data['P'], soil_data['K']]
        npk_std = np.std(npk_values)
        if npk_std < 20:
            indicators['NPK Balance'] = 'Well balanced'
        elif npk_std < 40:
            indicators['NPK Balance'] = 'Slightly imbalanced'
        else:
            indicators['NPK Balance'] = 'Significantly imbalanced'

    # pH status
    if 'ph' in soil_data:
        ph = soil_data['ph']
        if ph < 5.5:
            indicators['pH Status'] = 'Too acidic'
        elif ph > 8.0:
            indicators['pH Status'] = 'Too alkaline'
        elif 6.0 <= ph <= 7.5:
            indicators['pH Status'] = 'Optimal'
        else:
            indicators['pH Status'] = 'Acceptable'

    # Moisture conditions
    if 'humidity' in soil_data:
        humidity = soil_data['humidity']
        if humidity < 40:
            indicators['Moisture'] = 'Dry - irrigation needed'
        elif humidity > 90:
            indicators['Moisture'] = 'Very wet - drainage may be needed'
        else:
            indicators['Moisture'] = 'Adequate'

    return indicators


def plot_confusion_matrix(
    confusion_mat: np.ndarray,
    class_names: List[str],
    save_path: str = None
) -> plt.Figure:
    """
    Plot a confusion matrix.

    Args:
        confusion_mat: Confusion matrix array
        class_names: List of class names
        save_path: Path to save the plot

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(
        confusion_mat,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )

    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_feature_importance(
    importances: np.ndarray,
    feature_names: List[str],
    top_n: int = 10,
    save_path: str = None
) -> plt.Figure:
    """
    Plot feature importances.

    Args:
        importances: Array of feature importances
        feature_names: List of feature names
        top_n: Number of top features to show
        save_path: Path to save the plot

    Returns:
        Matplotlib figure
    """
    # Sort features by importance
    indices = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        range(top_n),
        importances[indices],
        align='center'
    )
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.invert_yaxis()
    ax.set_xlabel('Importance')
    ax.set_title('Top Feature Importances')

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def format_metric(value: float, percentage: bool = False) -> str:
    """
    Format a metric value for display.

    Args:
        value: Metric value
        percentage: Whether to format as percentage

    Returns:
        Formatted string
    """
    if percentage:
        return f"{value * 100:.2f}%"
    return f"{value:.4f}"
