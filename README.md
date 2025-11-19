# 🌱 Soil Health Analysis & Crop Recommendation System

An end-to-end Machine Learning project that analyzes soil properties and provides intelligent crop recommendations and fertilizer guidance for farmers.

## 🎯 Project Overview

This project addresses a critical need in modern agriculture: helping farmers make data-driven decisions about crop selection based on their soil conditions. By analyzing soil nutrients, pH levels, and environmental factors, the system predicts optimal crops and provides actionable recommendations.

### Key Features

- **Multi-Algorithm Model Comparison**: Compares 6 ML algorithms to find the best performer
- **Automated Feature Engineering**: Creates domain-specific features like nutrient ratios
- **Interactive Web Interface**: User-friendly Streamlit dashboard
- **Actionable Recommendations**: Provides specific fertilizer and crop guidance
- **Production-Ready Code**: Modular, well-documented, and tested

## 📊 Technical Stack

| Category | Technologies |
|----------|-------------|
| **ML/Data** | scikit-learn, pandas, NumPy |
| **Visualization** | Plotly, Matplotlib, Seaborn |
| **Web App** | Streamlit |
| **Testing** | pytest |

## 🏗️ Project Structure

```
soil-health-ml/
├── app/
│   └── streamlit_app.py       # Web application
├── data/
│   └── soil_data.csv          # Dataset
├── models/
│   └── *.joblib               # Saved models
├── notebooks/
│   └── exploration.ipynb      # EDA notebook
├── scripts/
│   ├── generate_sample_data.py
│   └── train_model.py
├── src/
│   ├── __init__.py
│   ├── data_processing.py     # Data cleaning & preprocessing
│   ├── feature_engineering.py # Feature creation & selection
│   ├── model_training.py      # ML model training
│   └── utils.py               # Utility functions
├── tests/
│   └── test_data_processing.py
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/soil-health-ml.git
   cd soil-health-ml
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Generate sample data**
   ```bash
   python scripts/generate_sample_data.py
   ```

5. **Train the model**
   ```bash
   python scripts/train_model.py
   ```

6. **Run the web application**
   ```bash
   streamlit run app/streamlit_app.py
   ```

## 💡 How It Works

### 1. Data Processing
- Handles missing values using statistical imputation
- Removes duplicates and outliers
- Standardizes features for model training

### 2. Feature Engineering
- **Nutrient Ratios**: N/P, N/K, P/K ratios
- **Composite Indices**: NPK balance, soil quality index
- **Environmental Interactions**: Temperature-humidity index

### 3. Model Training
- **Algorithms**: Logistic Regression, Random Forest, Gradient Boosting, SVM, KNN, Decision Tree
- **Hyperparameter Tuning**: Grid search with cross-validation
- **Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC

### 4. Predictions & Recommendations
- Predicts optimal crop based on soil conditions
- Provides crop suitability scores
- Recommends specific fertilizers and dosages

## 📈 Model Performance

| Model | Cross-Val Accuracy |
|-------|-------------------|
| Random Forest | ~95% |
| Gradient Boosting | ~94% |
| SVM | ~93% |
| Logistic Regression | ~92% |

## 🖥️ Web Application Features

### Soil Analysis Page
- Input soil parameters via interactive sliders
- Get instant crop predictions
- View suitability scores for top crops
- Receive fertilizer recommendations

### Data Exploration Page
- Upload and visualize datasets
- View correlation heatmaps
- Explore feature distributions

### Model Training Page
- Train models with custom data
- Compare algorithm performance
- Save trained models for deployment

## 📋 Input Parameters

| Parameter | Range | Unit | Description |
|-----------|-------|------|-------------|
| Nitrogen (N) | 0-150 | kg/ha | Soil nitrogen content |
| Phosphorus (P) | 0-150 | kg/ha | Soil phosphorus content |
| Potassium (K) | 0-250 | kg/ha | Soil potassium content |
| Temperature | 0-50 | °C | Average temperature |
| Humidity | 0-100 | % | Relative humidity |
| pH | 3-10 | - | Soil acidity/alkalinity |
| Rainfall | 0-400 | mm | Annual rainfall |

## 🌾 Supported Crops

- Rice
- Wheat
- Maize
- Cotton
- Sugarcane
- Potato
- Tomato

## 🧪 Testing

Run the test suite:
```bash
pytest tests/ -v
```

## 📚 Key Learnings Demonstrated

This project showcases proficiency in:

1. **Data Science Pipeline**: End-to-end ML workflow
2. **Feature Engineering**: Domain-specific feature creation
3. **Model Development**: Multiple algorithms, hyperparameter tuning
4. **Software Engineering**: Modular code, documentation, testing
5. **Web Development**: Interactive data applications
6. **Domain Knowledge**: Agricultural science applications

## 🔮 Future Enhancements

- [ ] Add deep learning models (Neural Networks)
- [ ] Implement image-based soil analysis
- [ ] Add weather API integration
- [ ] Create mobile application
- [ ] Add multi-language support
- [ ] Implement A/B testing for recommendations

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Contact

**Your Name**
- Email: your.email@example.com
- LinkedIn: [linkedin.com/in/yourprofile](https://linkedin.com/in/yourprofile)
- GitHub: [github.com/yourusername](https://github.com/yourusername)

---

⭐ If you found this project helpful, please consider giving it a star!
