import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="💎 Cubic Zirconia Price Predictor",
    page_icon="✨",
    layout="wide"
)

@st.cache_resource 
def load_model():
    return joblib.load('rf_diamond_model.pkl')

model = load_model()

CUT_MAPPING = {
    "Fair": 0, "Good": 1, "Very Good": 2, "Premium": 3, "Ideal": 4
}
COLOR_MAPPING = {
    "J (worst)": 0, "I": 1, "H": 2, "G": 3, "F": 4, "E": 5, "D (best)": 6
}
CLARITY_MAPPING = {
    "I1 (worst)": 0, "SI2": 1, "SI1": 2, "VS2": 3, "VS1": 4, "VVS2": 5, "VVS1": 6, "IF (best)": 7
}

REVERSE_CUT_MAPPING = {v: k for k, v in CUT_MAPPING.items()}
REVERSE_COLOR_MAPPING = {v: k for k, v in COLOR_MAPPING.items()}
REVERSE_CLARITY_MAPPING = {v: k for k, v in CLARITY_MAPPING.items()}

st.title("💎 Cubic Zirconia Price Predictor ✨")

st.markdown("""
Welcome! This application helps you estimate the price of a cubic zirconia stone
based on its key characteristics. Simply adjust the parameters below and click 'Predict Price'.
""")

st.header("Stone Attributes")

col1, col2, col3 = st.columns(3)

with col1:
    carat = st.number_input(
        "Carat (weight)",
        min_value=0.2, 
        max_value=4.5, 
        step=0.01,
        value=0.5,
        help="Carat weight of the cubic zirconia."
    )

    cut_display = st.selectbox(
        "Cut Quality",
        options=list(CUT_MAPPING.keys()),
        index=3,
        help="Describes the cut quality (Fair to Ideal)."
    )
    cut = CUT_MAPPING[cut_display] 

    color_display = st.selectbox(
        "Color Grade",
        options=list(COLOR_MAPPING.keys()),
        index=3, # Default to G
        help="Colour of the cubic zirconia (D being best, J being worst)."
    )
    color = COLOR_MAPPING[color_display] 

with col2:
    clarity_display = st.selectbox(
        "Clarity Grade",
        options=list(CLARITY_MAPPING.keys()),
        index=2, # Default to SI1
        help="Clarity refers to the absence of Inclusions and Blemishes (IF being best, I1 being worst)."
    )
    clarity = CLARITY_MAPPING[clarity_display]

    depth = st.number_input(
        "Depth (%)",
        min_value=43.0, 
        max_value=79.0, 
        step=0.1,
        value=61.8,
        help="The Height of cubic zirconia divided by its average Girdle Diameter."
    )
    table = st.number_input(
        "Table (%)",
        min_value=45.0, 
        max_value=75.0, 
        step=0.1,
        value=57.0,
        help="The Width of the cubic zirconia's Table expressed as a Percentage of its Average Diameter."
    )

with col3:
    x_dim = st.number_input(
        "Length (mm)",
        min_value=2.0, 
        max_value=10.0,
        step=0.01,
        value=5.0,
        help="Length of the cubic zirconia in mm."
    )
    y_dim = st.number_input(
        "Width (mm)",
        min_value=2.0, 
        max_value=10.0,
        step=0.01,
        value=5.0,
        help="Width of the cubic zirconia in mm."
    )
    z_dim = st.number_input(
        "Height (mm)",
        min_value=1.0, 
        max_value=7.0, 
        step=0.01,
        value=3.0,
        help="Height of the cubic zirconia in mm."
    )

st.markdown("---")

if st.button("💰 Predict Price"):
    if x_dim == 0 or y_dim == 0 or z_dim == 0:
        st.error("❗ **Error:** Length (X), Width (Y), and Height (Z) cannot be zero. Please enter valid dimensions.")
    else:
        input_data = pd.DataFrame([{
            'carat': carat,
            'cut': cut,
            'color': color,
            'clarity': clarity,
            'depth': depth,
            'table': table,
            'x': x_dim,
            'y': y_dim,
            'z': z_dim
        }])

        try:
            prediction = model.predict(input_data)[0]

            st.success(f"### Estimated Price: **${prediction:,.2f}**")
            st.balloons() 
            st.info("The price is estimated based on a Random Forest model trained on a large dataset of cubic zirconia attributes.")

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
            st.warning("Please check your input values and try again.")

st.markdown("---")

st.markdown("""
<div style="text-align: center; font-size: small; color: grey;">
    ✅ This application uses a **Random Forest Regressor** trained on a dataset of approximately
    **27,000 cubic zirconia observations**. The model leverages 9 key attributes
    to provide accurate price estimations. <br>
    Built for academic portfolio or practical machine learning projects.
</div>
""", unsafe_allow_html=True)

st.markdown("---")