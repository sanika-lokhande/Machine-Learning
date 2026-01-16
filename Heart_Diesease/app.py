import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Define the predict_heart_disease function (copied from previous notebook cell)
def predict_heart_disease(input_data):
    # Load the scaler
    with open('scaler.pkl', 'rb') as scaler_file:
        scaler = pickle.load(scaler_file)

    # Load the trained model (e.g., KNN model)
    with open('Heart_disease_model.pickle', 'rb') as model_file:
        model = pickle.load(model_file)

    # Convert input data to a DataFrame for consistent processing
    feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data], columns=feature_names)
    elif isinstance(input_data, list):
        if len(input_data) != len(feature_names):
            raise ValueError(f"Input data list must have {len(feature_names)} features.")
        input_df = pd.DataFrame([input_data], columns=feature_names)
    else:
        raise TypeError("Input data must be a dictionary or a list.")

    # Scale the input data
    scaled_input_data = scaler.transform(input_df)

    # Make prediction
    prediction = model.predict(scaled_input_data)

    # Return the prediction (0 for no disease, 1 for disease)
    return 'Heart Disease' if prediction[0] == 1 else 'No Heart Disease'

# Streamlit Application
st.title('Heart Disease Prediction App')
st.write('Enter patient details to predict the likelihood of heart disease.')

# Input widgets for features
with st.sidebar:
    st.header('Patient Data Input')
    age = st.slider('Age', min_value=18, max_value=100, value=50, step=1)
    sex_options = {'Male': 1, 'Female': 0}
    selected_sex = st.selectbox('Sex', options=list(sex_options.keys()))
    sex = sex_options[selected_sex]

    cp = st.selectbox('Chest Pain Type (cp)', options=[0, 1, 2, 3], format_func=lambda x: f'Type {x}')
    trestbps = st.number_input('Resting Blood Pressure (trestbps) (mm Hg)', min_value=80, max_value=200, value=120, step=1)
    chol = st.number_input('Serum Cholestoral (chol) (mg/dl)', min_value=100, max_value=600, value=200, step=1)

    fbs_options = {'False': 0, 'True': 1}
    selected_fbs = st.selectbox('Fasting Blood Sugar > 120 mg/dl (fbs)', options=list(fbs_options.keys()))
    fbs = fbs_options[selected_fbs]

    restecg = st.selectbox('Resting Electrocardiographic Results (restecg)', options=[0, 1, 2])
    thalach = st.number_input('Maximum Heart Rate Achieved (thalach)', min_value=60, max_value=220, value=150, step=1)

    exang_options = {'No': 0, 'Yes': 1}
    selected_exang = st.selectbox('Exercise Induced Angina (exang)', options=list(exang_options.keys()))
    exang = exang_options[selected_exang]

    oldpeak = st.number_input('ST depression induced by exercise relative to rest (oldpeak)', min_value=0.0, max_value=6.2, value=1.0, step=0.1, format="%.1f")
    slope = st.selectbox('Slope of the peak exercise ST segment (slope)', options=[0, 1, 2])
    ca = st.selectbox('Number of major vessels (ca) (0-3) colored by fluoroscopy', options=[0, 1, 2, 3, 4])
    thal = st.selectbox('Thalassemia (thal)', options=[0, 1, 2, 3])

# Create a list of input features in the correct order
input_features = [
    age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
]

# Prediction button
if st.button('Predict Heart Disease'):
    try:
        prediction_result = predict_heart_disease(input_features)
        st.success(f"Prediction: {prediction_result}")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.warning("Please ensure 'scaler.pkl' and 'Heart_disease_model.pickle' are in the same directory as this app.py file.")

st.markdown("""
### Feature Descriptions:
- **age**: age in years
- **sex**: (1 = male; 0 = female)
- **cp**: chest pain type (0-3)
- **trestbps**: resting blood pressure (mm Hg)
- **chol**: serum cholestoral in mg/dl
- **fbs**: fasting blood sugar > 120 mg/dl (1 = true; 0 = false)
- **restecg**: resting electrocardiographic results (0-2)
- **thalach**: maximum heart rate achieved
- **exang**: exercise induced angina (1 = yes; 0 = no)
- **oldpeak**: ST depression induced by exercise relative to rest
- **slope**: the slope of the peak exercise ST segment (0-2)
- **ca**: number of major vessels (0-3) colored by fluoroscopy
- **thal**: thalassemia (0 = normal; 1 = fixed defect; 2 = reversible defect; 3 = unknown)
""")

# To run this Streamlit app:
# 1. Save the code above as `app.py`.
# 2. Make sure `scaler.pkl` and `Heart_disease_model.pickle` are in the same directory.
# 3. Open your terminal or command prompt, navigate to that directory.
# 4. Run `streamlit run app.py`
