"""
Streamlit web application for Soil Health Analysis.
Provides an interactive interface for soil health prediction and recommendations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_processing import SoilDataProcessor
from src.feature_engineering import SoilFeatureEngineer
from src.model_training import SoilHealthClassifier
from src.utils import (
    get_crop_recommendations,
    get_fertilizer_recommendations,
    create_soil_health_report,
    CROP_RECOMMENDATIONS
)
from src.authentication import UserAuthentication

# Page configuration
st.set_page_config(
    page_title="Soil Health Analyzer",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .recommendation-box {
        background-color: #e8f5e9;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4CAF50;
        margin: 0.5rem 0;
    }
    .warning-box {
        background-color: #fff3e0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #FF9800;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# Initialize authentication
auth = UserAuthentication(os.path.join(os.path.dirname(__file__), '..', 'data', 'users.json'))


def init_session_state():
    """Initialize session state variables."""
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'user_data' not in st.session_state:
        st.session_state.user_data = None
    if 'auth_page' not in st.session_state:
        st.session_state.auth_page = 'login'


def login_page():
    """Display login page."""
    st.markdown('<h1 class="main-header">🌱 Soil Health Analyzer</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Please log in to continue</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.markdown("### 🔐 Login")

        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submit = st.form_submit_button("Login", type="primary", use_container_width=True)

            if submit:
                if username and password:
                    success, message, user_data = auth.authenticate_user(username, password)

                    if success:
                        st.session_state.authenticated = True
                        st.session_state.user_data = user_data
                        st.success(message)
                        st.rerun()
                    else:
                        st.error(message)
                else:
                    st.warning("Please fill in all fields")

        st.markdown("---")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Don't have an account? Sign up", use_container_width=True):
                st.session_state.auth_page = 'signup'
                st.rerun()
        with col_b:
            if st.button("Forgot Password?", use_container_width=True):
                st.info("Please contact support to reset your password")


def signup_page():
    """Display signup page."""
    st.markdown('<h1 class="main-header">🌱 Soil Health Analyzer</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Create your account</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.markdown("### 📝 Sign Up")

        with st.form("signup_form"):
            full_name = st.text_input("Full Name", placeholder="Enter your full name (optional)")
            email = st.text_input("Email", placeholder="Enter your email address")
            username = st.text_input("Username", placeholder="Choose a username (min 3 characters)")
            password = st.text_input("Password", type="password", placeholder="Choose a password (min 6 characters)")
            confirm_password = st.text_input("Confirm Password", type="password", placeholder="Re-enter your password")

            submit = st.form_submit_button("Create Account", type="primary", use_container_width=True)

            if submit:
                if not username or not email or not password:
                    st.warning("Please fill in all required fields")
                elif password != confirm_password:
                    st.error("Passwords do not match")
                else:
                    success, message = auth.register_user(username, email, password, full_name)

                    if success:
                        st.success(message)
                        st.info("Redirecting to login page...")
                        st.session_state.auth_page = 'login'
                        st.rerun()
                    else:
                        st.error(message)

        st.markdown("---")
        if st.button("Already have an account? Login", use_container_width=True):
            st.session_state.auth_page = 'login'
            st.rerun()


def load_model_and_preprocessors():
    """Load saved model and preprocessors."""
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')

    if not os.path.exists(models_dir):
        return None, None

    # Try to load model
    processor = SoilDataProcessor()
    classifier = SoilHealthClassifier()

    try:
        processor.load_preprocessors(models_dir)

        # Find model file
        model_files = [f for f in os.listdir(models_dir) if f.endswith('_model.joblib')]
        if model_files:
            model_path = os.path.join(models_dir, model_files[0])
            classifier.load_model(model_path)
            return processor, classifier
    except Exception as e:
        st.warning(f"Could not load saved model: {e}")

    return None, None


def main():
    # Initialize session state
    init_session_state()

    # Check authentication
    if not st.session_state.authenticated:
        # Show login or signup page
        if st.session_state.auth_page == 'login':
            login_page()
        else:
            signup_page()
        return

    # User is authenticated - show main app
    # Header
    st.markdown('<h1 class="main-header">🌱 Soil Health Analyzer</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">AI-powered soil analysis and crop recommendation system</p>',
        unsafe_allow_html=True
    )

    # Sidebar
    st.sidebar.title("Navigation")

    # User info in sidebar
    if st.session_state.user_data:
        user = st.session_state.user_data
        st.sidebar.markdown("---")
        st.sidebar.markdown(f"**👤 Welcome, {user.get('username', 'User')}!**")
        if user.get('full_name'):
            st.sidebar.markdown(f"*{user['full_name']}*")
        st.sidebar.markdown(f"📧 {user.get('email', 'N/A')}")

        if st.sidebar.button("🚪 Logout", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.user_data = None
            st.rerun()

        st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Select a page:",
        ["🔬 Soil Analysis", "📊 Data Exploration", "🤖 Model Training", "👤 Profile", "ℹ️ About"]
    )

    if page == "🔬 Soil Analysis":
        soil_analysis_page()
    elif page == "📊 Data Exploration":
        data_exploration_page()
    elif page == "🤖 Model Training":
        model_training_page()
    elif page == "👤 Profile":
        profile_page()
    else:
        about_page()


def soil_analysis_page():
    """Main soil analysis and prediction page."""
    st.header("Soil Analysis & Recommendations")

    # Load model
    processor, classifier = load_model_and_preprocessors()

    # Input form
    st.subheader("Enter Soil Properties")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Nutrients**")
        nitrogen = st.slider("Nitrogen (N) kg/ha", 0, 150, 50, help="Soil nitrogen content")
        phosphorus = st.slider("Phosphorus (P) kg/ha", 0, 150, 35, help="Soil phosphorus content")
        potassium = st.slider("Potassium (K) kg/ha", 0, 250, 45, help="Soil potassium content")

    with col2:
        st.markdown("**Environmental Conditions**")
        temperature = st.slider("Temperature (°C)", 0, 50, 25, help="Average temperature")
        humidity = st.slider("Humidity (%)", 0, 100, 70, help="Relative humidity")
        rainfall = st.slider("Rainfall (mm)", 0, 400, 100, help="Annual rainfall")

    with col3:
        st.markdown("**Soil Properties**")
        ph = st.slider("pH Level", 3.0, 10.0, 6.5, 0.1, help="Soil pH level")

    # Create soil data dictionary
    soil_data = {
        'N': nitrogen,
        'P': phosphorus,
        'K': potassium,
        'temperature': temperature,
        'humidity': humidity,
        'ph': ph,
        'rainfall': rainfall
    }

    # Analysis button
    if st.button("🔍 Analyze Soil", type="primary"):
        analyze_soil(soil_data, processor, classifier)


def analyze_soil(soil_data, processor, classifier):
    """Analyze soil data and show recommendations."""
    st.markdown("---")

    # Prediction (if model available)
    if classifier and classifier.best_model:
        try:
            X = processor.transform_new_data(soil_data)
            prediction = classifier.predict(X)[0]

            # Decode prediction
            if hasattr(processor.label_encoder, 'classes_'):
                predicted_crop = processor.label_encoder.inverse_transform([prediction])[0]
            else:
                predicted_crop = f"Class {prediction}"

            st.success(f"**Predicted Best Crop: {predicted_crop.title()}**")

            # Show prediction probabilities
            proba = classifier.predict_proba(X)[0]
            if hasattr(processor.label_encoder, 'classes_'):
                proba_df = pd.DataFrame({
                    'Crop': processor.label_encoder.classes_,
                    'Probability': proba
                }).sort_values('Probability', ascending=False)

                fig = px.bar(
                    proba_df.head(5),
                    x='Crop',
                    y='Probability',
                    title='Top 5 Crop Predictions',
                    color='Probability',
                    color_continuous_scale='Greens'
                )
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info("Model prediction unavailable. Showing rule-based recommendations.")
    else:
        st.info("No trained model available. Showing rule-based recommendations.")

    # Crop recommendations
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🌾 Crop Recommendations")
        recommendations = get_crop_recommendations(soil_data)

        for i, rec in enumerate(recommendations[:5]):
            suitability = rec['suitability']
            if suitability >= 70:
                color = "🟢"
            elif suitability >= 50:
                color = "🟡"
            else:
                color = "🔴"

            with st.expander(f"{color} {rec['crop']} - {suitability:.0f}% suitable"):
                st.write(f"**Score:** {rec['score']}")
                for detail in rec['details']:
                    st.write(f"• {detail}")

    with col2:
        st.subheader("🧪 Fertilizer Recommendations")
        fert_recs = get_fertilizer_recommendations(soil_data)

        if fert_recs:
            for rec in fert_recs:
                st.markdown(f"""
                <div class="recommendation-box">
                    <strong>{rec['nutrient']}</strong> - Status: {rec['status']}<br>
                    <em>Recommendation:</em> {rec['recommendation']}<br>
                    <em>Dosage:</em> {rec['dosage']}<br>
                    <em>Organic alternative:</em> {rec['organic_alternative']}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("All nutrient levels are within optimal range!")

    # Soil health indicators
    st.subheader("📈 Soil Health Indicators")

    # Create gauge charts for key indicators
    fig = go.Figure()

    # NPK Balance gauge
    npk_values = [soil_data['N'], soil_data['P'], soil_data['K']]
    npk_avg = np.mean(npk_values)

    fig = px.bar(
        x=['Nitrogen', 'Phosphorus', 'Potassium'],
        y=npk_values,
        title='NPK Levels',
        labels={'x': 'Nutrient', 'y': 'kg/ha'},
        color=npk_values,
        color_continuous_scale='Greens'
    )

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # pH indicator
        ph_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=soil_data['ph'],
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "pH Level"},
            gauge={
                'axis': {'range': [3, 10]},
                'bar': {'color': "#4CAF50"},
                'steps': [
                    {'range': [3, 5.5], 'color': "#ffcdd2"},
                    {'range': [5.5, 7.5], 'color': "#c8e6c9"},
                    {'range': [7.5, 10], 'color': "#fff3e0"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': soil_data['ph']
                }
            }
        ))
        st.plotly_chart(ph_fig, use_container_width=True)


def data_exploration_page():
    """Data exploration and visualization page."""
    st.header("📊 Data Exploration")

    # File upload
    uploaded_file = st.file_uploader("Upload your soil dataset (CSV)", type=['csv'])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        st.subheader("Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Samples", len(df))
        with col2:
            st.metric("Features", len(df.columns))
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())
        with col4:
            st.metric("Duplicates", df.duplicated().sum())

        # Data preview
        st.subheader("Data Preview")
        st.dataframe(df.head(10))

        # Statistics
        st.subheader("Statistical Summary")
        st.dataframe(df.describe())

        # Visualizations
        st.subheader("Visualizations")

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if numeric_cols:
            # Correlation heatmap
            st.markdown("**Correlation Heatmap**")
            corr_matrix = df[numeric_cols].corr()
            fig = px.imshow(
                corr_matrix,
                labels=dict(color="Correlation"),
                x=numeric_cols,
                y=numeric_cols,
                color_continuous_scale='RdBu'
            )
            st.plotly_chart(fig, use_container_width=True)

            # Distribution plots
            st.markdown("**Feature Distributions**")
            selected_feature = st.selectbox("Select feature to visualize", numeric_cols)

            fig = px.histogram(
                df,
                x=selected_feature,
                nbins=30,
                title=f"Distribution of {selected_feature}"
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Upload a CSV file to explore your soil dataset")

        # Show sample data format
        st.subheader("Expected Data Format")
        sample_df = pd.DataFrame({
            'N': [90, 85, 60],
            'P': [42, 58, 55],
            'K': [43, 41, 44],
            'temperature': [20.8, 21.7, 23.0],
            'humidity': [82.0, 80.3, 82.3],
            'ph': [6.5, 7.0, 7.8],
            'rainfall': [202.9, 226.6, 263.9],
            'label': ['rice', 'rice', 'maize']
        })
        st.dataframe(sample_df)


def model_training_page():
    """Model training interface page."""
    st.header("🤖 Model Training")

    uploaded_file = st.file_uploader("Upload training data (CSV)", type=['csv'])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success(f"Loaded {len(df)} samples")

        # Select target column
        target_col = st.selectbox("Select target column", df.columns)

        # Training options
        st.subheader("Training Options")

        col1, col2 = st.columns(2)
        with col1:
            test_size = st.slider("Test size", 0.1, 0.4, 0.2)
            tune_params = st.checkbox("Tune hyperparameters", value=False)

        with col2:
            selected_models = st.multiselect(
                "Select models to train",
                ['logistic_regression', 'random_forest', 'gradient_boosting',
                 'svm', 'knn', 'decision_tree'],
                default=['random_forest', 'logistic_regression']
            )

        if st.button("🚀 Train Models", type="primary"):
            with st.spinner("Training models..."):
                # Process data
                processor = SoilDataProcessor()
                df_cleaned = processor.clean_data(df)

                X_train, X_test, y_train, y_test = processor.prepare_features(
                    df_cleaned, target_col, test_size=test_size
                )

                # Train models
                classifier = SoilHealthClassifier()

                # Filter to selected models
                classifier.model_configs = {
                    k: v for k, v in classifier.model_configs.items()
                    if k in selected_models
                }

                results = classifier.train_all_models(X_train, y_train, tune_params)

                # Show results
                st.subheader("Training Results")
                st.dataframe(results[['model_name', 'cv_score']])

                # Visualize comparison
                fig = px.bar(
                    results,
                    x='model_name',
                    y='cv_score',
                    title='Model Comparison',
                    color='cv_score',
                    color_continuous_scale='Greens'
                )
                st.plotly_chart(fig, use_container_width=True)

                # Evaluate best model
                metrics = classifier.evaluate_model(X_test, y_test)

                st.subheader(f"Best Model: {classifier.best_model_name}")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
                with col2:
                    st.metric("Precision", f"{metrics['precision']:.2%}")
                with col3:
                    st.metric("Recall", f"{metrics['recall']:.2%}")
                with col4:
                    st.metric("F1 Score", f"{metrics['f1_score']:.2%}")

                # Save model
                models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
                processor.save_preprocessors(models_dir)
                classifier.save_model(models_dir)

                st.success("Model saved successfully! You can now use it for predictions.")
    else:
        st.info("Upload a CSV file with your training data to train models")


def profile_page():
    """User profile page."""
    st.header("👤 User Profile")

    if not st.session_state.user_data:
        st.error("User data not found. Please log in again.")
        return

    user = st.session_state.user_data

    # Display current profile
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Profile Information")
        st.markdown(f"""
        <div class="metric-card">
        <strong>Username:</strong> {user['username']}<br>
        <strong>Email:</strong> {user['email']}<br>
        <strong>Full Name:</strong> {user.get('full_name', 'Not set')}<br>
        <strong>Member Since:</strong> {user['created_at'][:10]}<br>
        <strong>Last Login:</strong> {user.get('last_login', 'N/A')[:19] if user.get('last_login') else 'N/A'}
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.subheader("Update Profile")

        with st.form("update_profile_form"):
            new_full_name = st.text_input(
                "Full Name",
                value=user.get('full_name', ''),
                placeholder="Enter your full name"
            )
            new_email = st.text_input(
                "Email",
                value=user.get('email', ''),
                placeholder="Enter your email address"
            )

            if st.form_submit_button("Update Profile", type="primary"):
                success, message = auth.update_profile(
                    user['username'],
                    full_name=new_full_name,
                    email=new_email
                )

                if success:
                    st.success(message)
                    # Update session data
                    user_profile = auth.get_user_profile(user['username'])
                    if user_profile:
                        st.session_state.user_data = user_profile
                    st.rerun()
                else:
                    st.error(message)

    # Change password section
    st.markdown("---")
    st.subheader("🔐 Change Password")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        with st.form("change_password_form"):
            old_password = st.text_input(
                "Current Password",
                type="password",
                placeholder="Enter your current password"
            )
            new_password = st.text_input(
                "New Password",
                type="password",
                placeholder="Enter new password (min 6 characters)"
            )
            confirm_new_password = st.text_input(
                "Confirm New Password",
                type="password",
                placeholder="Re-enter new password"
            )

            if st.form_submit_button("Change Password", type="primary"):
                if not old_password or not new_password:
                    st.warning("Please fill in all fields")
                elif new_password != confirm_new_password:
                    st.error("New passwords do not match")
                else:
                    success, message = auth.change_password(
                        user['username'],
                        old_password,
                        new_password
                    )

                    if success:
                        st.success(message)
                    else:
                        st.error(message)


def about_page():
    """About page with project information."""
    st.header("ℹ️ About This Project")

    st.markdown("""
    ## Soil Health Analyzer

    This is an end-to-end Machine Learning project for soil health analysis and crop
    recommendation. It demonstrates:

    ### Features
    - **Data Processing**: Cleaning, preprocessing, and feature engineering
    - **Multiple ML Models**: Comparison of various algorithms
    - **Hyperparameter Tuning**: Grid search optimization
    - **Interactive Predictions**: User-friendly interface for soil analysis
    - **Actionable Recommendations**: Crop and fertilizer suggestions

    ### Technical Stack
    - **Python**: Core programming language
    - **Scikit-learn**: Machine learning algorithms
    - **Pandas/NumPy**: Data processing
    - **Streamlit**: Web application framework
    - **Plotly**: Interactive visualizations

    ### Project Structure
    ```
    soil-health-ml/
    ├── src/
    │   ├── data_processing.py
    │   ├── feature_engineering.py
    │   ├── model_training.py
    │   └── utils.py
    ├── app/
    │   └── streamlit_app.py
    ├── models/
    ├── data/
    └── tests/
    ```

    ### How It Works
    1. **Input**: Enter soil properties (NPK, pH, temperature, humidity, rainfall)
    2. **Processing**: Data is cleaned and features are engineered
    3. **Prediction**: ML model predicts the best crop for the conditions
    4. **Recommendations**: System provides crop suitability and fertilizer advice

    ### Agricultural Value
    - Helps farmers make data-driven decisions
    - Optimizes crop selection based on soil conditions
    - Provides specific fertilizer recommendations
    - Supports sustainable farming practices

    ---

    **Developer**: Your Name
    **Contact**: your.email@example.com
    **GitHub**: github.com/yourusername/soil-health-ml
    """)


if __name__ == "__main__":
    main()
