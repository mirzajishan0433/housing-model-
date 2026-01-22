import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Mumbai Price Predictor", layout="centered")

# Load the NEW assets
@st.cache_resource
def load_assets():
    model = joblib.load('mumbai_housing_model_v2.pkl')
    columns = joblib.load('model_columns_v2.pkl')
    locations = joblib.load('location_list_v2.pkl')
    return model, columns, locations

try:
    model, model_columns, locations = load_assets()
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

st.title("🏙️ Mumbai House Price Predictor")

# Sidebar
st.sidebar.header("Property Details")
location = st.sidebar.selectbox("Select Location", locations)
area = st.sidebar.number_input("Area (sq. ft.)", min_value=200, max_value=10000, value=1000)
bedrooms = st.sidebar.slider("Bedrooms", 1, 6, 2)
resale = st.sidebar.radio("Resale Property?", ["Yes", "No"])
amenity_score = st.sidebar.slider("Amenities Count", 0, 35, 10)

if st.button("Predict Price"):
    # Create input DataFrame
    input_df = pd.DataFrame(columns=model_columns)
    input_df.loc[0] = 0  # Initialize with zeros
    
    # Map basic inputs
    input_df['area'] = area
    input_df['noofbedrooms'] = bedrooms
    input_df['resale'] = 1 if resale == "Yes" else 0
    input_df['amenity_score'] = amenity_score
    
    # Map location (matches the prefix used in training)
    loc_col = 'location_' + location
    if loc_col in input_df.columns:
        input_df[loc_col] = 1

    # Predict
    prediction_log = model.predict(input_df)
    final_price = np.exp(prediction_log[0])

    # Format the output
    if final_price >= 10000000:
        formatted_price = f"₹ {final_price/10000000:.2f} Crore"
    else:
        formatted_price = f"₹ {final_price/100000:.2f} Lakh"

    st.success(f"### Estimated Price: {formatted_price}")
    st.info(f"Price per sq.ft: ₹ {final_price/area:.2f}")