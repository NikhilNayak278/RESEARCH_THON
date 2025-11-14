"""
6_streamlit_dashboard_WITH_INPUTS.py
Enhanced Streamlit dashboard with user input for custom shield design
Run with: streamlit run 6_streamlit_dashboard_WITH_INPUTS.py
"""

import streamlit as st
import pandas as pd
import pickle
import numpy as np
from tensorflow import keras
import matplotlib.pyplot as plt

# Set page config
st.set_page_config(
    page_title="Shield Optimizer",
    layout="wide"
)

# Title
st.title("Shield Optimizer with AI Input")

# Load resources
@st.cache_resource
def load_resources():
    with open('preprocessed_data.pkl', 'rb') as f:
        data_pkg = pickle.load(f)
    with open('optimization_results.pkl', 'rb') as f:
        opt_results = pickle.load(f)
    model = keras.models.load_model('neural_network_model.h5')
    return data_pkg, opt_results, model

try:
    data_pkg, opt_results, model = load_resources()
except:
    st.error("Missing required files")
    st.stop()

material_names = data_pkg['material_names']
radiation_mapping = data_pkg['radiation_mapping']
scaler = data_pkg['scaler']

# Create tabs
tab1, tab2, tab3 = st.tabs(["AI Best Design", "Create Custom Design", "Compare Results"])

with tab1:
    st.header("Best Design Found by AI")
    best_shield = opt_results['best_individual']
    total_weight = sum(best_shield[:-1])

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Weight", f"{total_weight:.2f} kg")
    col2.metric("Attenuation", f"{opt_results['predicted_attenuation']:.2f}%")
    col3.metric("Fitness", f"{opt_results['best_fitness']:.4f}")

with tab2:
    st.header("Create Your Own Shield Design")
    st.write("Use the sliders below to design your custom shield")

    material_weights = {}

    st.subheader("Material Weights (kg)")

    col1, col2 = st.columns(2)

    with col1:
        for i, material in enumerate(material_names[:4]):
            short_name = material.split('(')[0].strip()
            weight = st.slider(
                f"{short_name}",
                min_value=0.0,
                max_value=50.0,
                value=0.0,
                step=0.5,
                key=f"mat_{i}"
            )
            material_weights[short_name] = weight

    with col2:
        for i, material in enumerate(material_names[4:]):
            short_name = material.split('(')[0].strip()
            weight = st.slider(
                f"{short_name}",
                min_value=0.0,
                max_value=50.0,
                value=0.0,
                step=0.5,
                key=f"mat_{i+4}"
            )
            material_weights[short_name] = weight

    st.subheader("Radiation Type")
    radiation_options = list(radiation_mapping.keys())
    selected_radiation = st.selectbox(
        "Select radiation to shield against:",
        radiation_options,
        key="rad_select"
    )

    total_custom_weight = sum(material_weights.values())
    st.info(f"Total Weight: {total_custom_weight:.2f} kg")

    if st.button("Get AI Prediction"):
        input_vector = []
        for full_material_name in material_names:
            short_name = full_material_name.split('(')[0].strip()
            weight = material_weights.get(short_name, 0.0)
            input_vector.append(weight)

        radiation_code = radiation_mapping[selected_radiation]
        input_vector.append(float(radiation_code))

        input_array = np.array(input_vector).reshape(1, -1)
        input_normalized = scaler.transform(input_array)
        predicted_attenuation = model.predict(input_normalized, verbose=0)[0][0]
        predicted_attenuation = max(0, min(100, predicted_attenuation))

        st.success("Prediction Complete!")

        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted Attenuation", f"{predicted_attenuation:.2f}%")
        col2.metric("Weight", f"{total_custom_weight:.2f} kg")
        col3.metric("Efficiency", f"{predicted_attenuation/max(1,total_custom_weight):.3f}")

with tab3:
    st.header("Compare Results")
    st.write("View comparison between baseline and optimized designs")