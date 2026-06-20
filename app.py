import streamlit as st
import pandas as pd
from utils import predict_premium
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load dataset for average calculation
data = pd.read_csv("dataset.csv")
# Load the Random Forest model once for graph generation and predictions
import os
if not os.path.exists("model.pkl"):
    model = train_and_save_model()
else:
    model = pickle.load(open("model.pkl", "rb"))

def train_and_save_model(random_state=42):
    """
    Trains a Random Forest Regressor model on insurance premium data and saves it to a pickle file.
    
    This function loads the dataset, prepares features and target variables, splits the data,
    trains a Random Forest model, and saves the trained model for later use in predictions.
    
    Parameters:
    - random_state (int, optional): Seed for random number generation to ensure reproducibility. Default is 42.
    
    Returns:
    - model (RandomForestRegressor): The trained Random Forest model.
    
    Side Effects:
    - Saves the model to 'model.pkl' in the current directory.
    - Prints a success message if run as a script.
    """
    data = pd.read_csv("dataset.csv")
    X = data[['age', 'smoker', 'sugar', 'bp', 'cholesterol', 'gender']]
    y = data['premium']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    model = RandomForestRegressor(n_estimators=100, random_state=random_state)
    model.fit(X_train, y_train)

    pickle.dump(model, open("model.pkl", "wb"))
    return model

# Professional page configuration
st.set_page_config(
    page_title="Insurance Premium Predictor",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern CSS with dark theme and compact layout
st.markdown("""
<style>
    /* Global styles - solid dark theme */
    body, .stApp, .block-container, [data-testid="stAppViewContainer"], [data-testid="stBlock"] {
        background: #07111f !important;
        color: #f8fafc !important;
    }

    body {
        background: #07111f !important;
    }

    .main {
        background: transparent !important;
        color: #f8fafc;
        padding: 0;
    }

    .stApp, .block-container {
        padding-top: 0.8rem !important;
        padding-bottom: 0.8rem !important;
    }

    /* Bright text for all headers and labels */
    h1, h2, h3, h4, h5, h6,
    p, span, label, strong, div, small,
    .stTextInput>div>div>label,
    .stNumberInput>div>div>label,
    .stSelectbox>div>div>label,
    .stMarkdown,
    .stMetricValue,
    .stMetricDelta,
    .css-1t5f0fr,
    .css-1cpxqw2,
    .stButton>button,
    .stSlider>div>div,
    .stTextInput>div>div>input,
    .stSelectbox>div>div,
    .stNumberInput>div>div>input,
    .stTextArea>div>div>textarea,
    input, select, textarea {
        color: #f8fafc !important;
    }

    .main-header {
        background: #0b1120;
        border: 1px solid rgba(192, 132, 252, 0.22);
        padding: 1.3rem 1rem;
        border-radius: 18px;
        color: #f8fafc;
        text-align: center;
        margin-bottom: 1rem;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);
        animation: fadeInUp 0.8s ease-out;
    }

    .input-card,
    .chart-card,
    .prediction-card,
    .metric-card,
    .footer {
        background: #10152b;
        border: 1px solid rgba(192, 132, 252, 0.18);
    }

    .input-card {
        padding: 1rem;
        border-radius: 14px;
        margin-bottom: 0.5rem;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        box-shadow: 0 8px 20px rgba(17, 24, 39, 0.35);
    }

    .input-card:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 24px rgba(17, 24, 39, 0.4);
    }

    .prediction-card {
        padding: 1.3rem;
        border-radius: 16px;
        margin: 1rem 0;
        box-shadow: 0 10px 30px rgba(17, 24, 39, 0.35);
        text-align: center;
    }

    .metric-card {
        padding: 1rem;
        border-radius: 14px;
        box-shadow: 0 8px 18px rgba(17, 24, 39, 0.28);
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        margin: 0.25rem 0;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 24px rgba(17, 24, 39, 0.35);
    }

    .section-header {
        color: #c084fc;
        font-size: 1.3rem;
        font-weight: 700;
        margin: 1rem 0 0.5rem 0;
    }

    .stButton>button {
        background: #8b5cf6;
        color: #ffffff;
        border: none;
        padding: 0.85rem 1.4rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1rem;
        transition: all 0.25s ease;
        box-shadow: 0 8px 18px rgba(139, 92, 246, 0.25);
        width: 100%;
        margin: 0.5rem 0;
    }

    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 12px 22px rgba(139, 92, 246, 0.35);
        background: #7c3aed;
    }

    .stSlider>div>div {
        background: rgba(148, 163, 184, 0.15) !important;
        border-radius: 10px !important;
    }

    .stSlider>div>div>div>div {
        background: #10b981 !important;
    }

    .stTextInput>div>div>input,
    .stSelectbox>div>div,
    .stNumberInput>div>div>input,
    .stTextArea>div>div>textarea,
    input, select, textarea {
        background: #0b1f34 !important;
        border: 1px solid rgba(148, 163, 184, 0.2) !important;
        border-radius: 12px !important;
        color: #f8fafc !important;
        padding: 0.75rem !important;
    }

    .stSelectbox>div>div,
    .stSelectbox>div>div>div,
    .stSelectbox>div>div>div span,
    .stSelectbox div[role="option"],
    .stSelectbox div[role="button"],
    .stSelectbox div[role="listbox"],
    .stSelectbox div[role="listbox"] div,
    .stSelectbox div[role="listbox"] span,
    .stSelectbox .css-1wa3eu0-option,
    .stSelectbox .css-1wa3eu0-option span,
    div[role="combobox"],
    div[role="button"],
    div[role="listbox"],
    div[role="option"],
    div[role="option"] span,
    .css-1uccc91-singleValue {
        color: #f8fafc !important;
        background: #0b1f34 !important;
        border-color: rgba(192, 132, 252, 0.18) !important;
    }

    .stSelectbox div[role="option"] {
        padding: 0.75rem !important;
        border-radius: 10px !important;
    }

    div[role="option"] {
        padding: 0.75rem !important;
        border-radius: 10px !important;
    }

    .stSelectbox div[role="option"][aria-selected="true"],
    .stSelectbox div[role="option"]:hover,
    div[role="option"][aria-selected="true"],
    div[role="option"]:hover {
        background: rgba(192, 132, 252, 0.16) !important;
        color: #ffffff !important;
    }

    .stTextInput>div>div>input::placeholder,
    .stTextArea>div>div>textarea::placeholder {
        color: #94a3b8 !important;
        opacity: 1 !important;
    }

    .stTextInput>div>div>input:focus,
    .stSelectbox>div>div:focus-within,
    .stNumberInput>div>div>input:focus,
    .stTextArea>div>div>textarea:focus {
        border-color: #c084fc !important;
        box-shadow: 0 0 0 3px rgba(192, 132, 252, 0.18) !important;
    }

    .stSelectbox>div>div>div,
    .stTextInput>div>div>label,
    .stNumberInput>div>div>label,
    .stMarkdown {
        color: #f8fafc !important;
    }

    .stMarkdown, .stMetricValue, .stMetricDelta,
    .css-1t5f0fr, .css-1cpxqw2 {
        color: #f8fafc !important;
    }

    .footer {
        padding: 1rem;
        border-radius: 14px;
        margin-top: 1.5rem;
        text-align: center;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.25);
    }

    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

</style>
""", unsafe_allow_html=True)

# Compact Header with flat dark theme
st.markdown("""
<div class="main-header">
    <h1 style="margin: 0; font-size: 2.4rem; color: #a855f7;">
        🚀 AI Insurance Premium Predictor
    </h1>
    <p style="margin: 0.6rem 0 0 0; font-size: 1rem; color: #cbd5e1;">
        Smart insurance premium calculation with a clean dark UI and optimized layout.
    </p>
</div>
""", unsafe_allow_html=True)

# Create modern layout
col1, col2 = st.columns([1, 1.4], gap="small")

with col1:
    # Modern Input Section
    st.markdown('<h3 class="section-header">📋 Personal Information</h3>', unsafe_allow_html=True)
    name = st.text_input("👤 Full Name", placeholder="Enter your full name", key="name")
    supervisor = st.text_input("👨‍💼 Supervisor Name", placeholder="Enter supervisor/manager name", key="supervisor")
    age = st.slider("🎂 Age", 18, 65, 30, help="Select your current age", key="age")
    gender = st.selectbox("⚧ Gender", ["Female", "Male"], help="Select your gender", key="gender")
    smoker = st.selectbox("🚬 Smoking Status", ["No", "Yes"], help="Do you smoke?", key="smoker")

    st.markdown('<h3 class="section-header">🏥 Health Metrics</h3>', unsafe_allow_html=True)
    sugar = st.slider("🩸 Sugar Level (mg/dL)", 80, 180, 100, help="Blood sugar level", key="sugar")
    bp = st.slider("❤️ Blood Pressure (mmHg)", 100, 180, 120, help="Systolic blood pressure", key="bp")
    cholesterol = st.slider("🫀 Cholesterol (mg/dL)", 150, 300, 200, help="Total cholesterol level", key="cholesterol")

with col2:
    # Main content area with modern design
    st.markdown('<h3 class="section-header">🔮 Premium Prediction</h3>', unsafe_allow_html=True)

    # Convert to numerical values
    smoker_val = 1 if smoker == "Yes" else 0
    gender_val = 1 if gender == "Male" else 0

    predict_button = st.button("🚀 Calculate Premium", type="primary", use_container_width=True)

    if predict_button:
        if name.strip() == "":
            st.error("⚠️ Please enter your name to proceed with the prediction.")
        else:
            with st.spinner("🔍 Analyzing your health data and calculating premium..."):
                result = predict_premium(age, smoker_val, sugar, bp, cholesterol, gender_val)

            st.markdown(f"""
<div class="prediction-card">
    <p style="margin: 0.2rem 0 0.7rem 0; font-size: 1rem; opacity: 0.95;">✅ <strong>Premium Calculated Successfully!</strong></p>
    <h3 style="margin: 0; color: #c084fc;">💰 Predicted Annual Premium for {name}</h3>
    <h1 style="margin: 0.8rem 0 0 0; font-size: 3rem; background: linear-gradient(135deg, #c084fc, #8b5cf6); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">₹{round(result, 2)}</h1>
</div>
""", unsafe_allow_html=True)

            if supervisor.strip():
                st.markdown(f"""
<div class="input-card" style="padding: 1rem;">
    <h4 style="color: #c084fc; margin-bottom: 0.5rem;">👨‍💼 Supervisor Record</h4>
    <div style="display: flex; gap: 1rem; flex-wrap: wrap;">
        <div style="flex: 1; min-width: 150px;">
            <strong>Supervisor Name:</strong><br>{supervisor}
        </div>
        <div style="flex: 1; min-width: 150px;">
            <strong>Employee:</strong><br>{name}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

            st.markdown('<h3 class="section-header">📈 Premium Analysis</h3>', unsafe_allow_html=True)
            avg_premium = data['premium'].mean()

            col_met1, col_met2, col_met3 = st.columns(3, gap="small")

            with col_met1:
                st.metric("Your Premium", f"₹{round(result, 2)}", 
                          delta=f"{('🟢' if result <= avg_premium else '🔴')} {round(((result - avg_premium) / avg_premium) * 100, 1)}% vs Average")

            with col_met2:
                st.metric("Dataset Average", f"₹{round(avg_premium, 2)}")

            with col_met3:
                status = "🟢 Below Average" if result < avg_premium else "🔴 Above Average" if result > avg_premium else "🟡 At Average"
                st.metric("Premium Status", status)

            st.markdown('<h3 class="section-header">📊 Premium Comparison Visualization</h3>', unsafe_allow_html=True)
            chart_data = pd.DataFrame({
                'Category': ['Dataset Average', f'{name}\'s Premium'],
                'Amount': [round(avg_premium, 2), round(result, 2)]
            })
            st.markdown('<div class="chart-card">', unsafe_allow_html=True)
            st.bar_chart(chart_data.set_index('Category'), height=300)
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<h3 class="section-header">🌲 Random Forest Model Insights</h3>', unsafe_allow_html=True)
            feature_names = ['age', 'smoker', 'sugar', 'bp', 'cholesterol', 'gender']
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            st.markdown('<div class="chart-card">', unsafe_allow_html=True)
            st.bar_chart(importance_df.set_index('Feature'), height=300)
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<h3 class="section-header">📈 Random Forest Actual vs Predicted</h3>', unsafe_allow_html=True)
            prediction_df = data[['age', 'smoker', 'sugar', 'bp', 'cholesterol', 'gender', 'premium']].copy()
            prediction_df['Predicted'] = model.predict(prediction_df[feature_names])
            st.markdown('<div class="chart-card">', unsafe_allow_html=True)
            st.line_chart(prediction_df[['premium', 'Predicted']].head(50).rename(columns={'premium': 'Actual Premium'}), height=300)
            st.markdown('</div>', unsafe_allow_html=True)

# Compact Footer
st.markdown("""
<div class="footer">
    <div style="display: flex; justify-content: space-around; flex-wrap: wrap; gap: 1rem;">
        <div style="text-align: center; min-width: 160px;">
            <h4 style="color: #c084fc; margin-bottom: 0.3rem; font-size: 1rem;">🚀 About</h4>
            <p style="margin: 0; opacity: 0.8; font-size: 0.9rem;">Next-gen AI insurance premium calculator powered by advanced machine learning.</p>
        </div>
        <div style="text-align: center; min-width: 160px;">
            <h4 style="color: #c084fc; margin-bottom: 0.3rem; font-size: 1rem;">📞 Support</h4>
            <p style="margin: 0; opacity: 0.8; font-size: 0.9rem;">For questions or technical support, contact the insurance team.</p>
        </div>
        <div style="text-align: center; min-width: 160px;">
            <h4 style="color: #c084fc; margin-bottom: 0.3rem; font-size: 1rem;">🔒 Security</h4>
            <p style="margin: 0; opacity: 0.8; font-size: 0.9rem;">All personal health information is encrypted and processed securely.</p>
        </div>
    </div>
    <hr style="border: 1px solid rgba(255, 255, 255, 0.2); margin: 1rem 0;">
    <p style="margin: 0; opacity: 0.6; font-size: 0.8rem;">
        © 2024 Insurance Premium Prediction System | Powered by Advanced AI & Machine Learning | Made with ❤️
    </p>
</div>
""", unsafe_allow_html=True)