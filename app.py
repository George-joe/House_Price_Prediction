import streamlit as st
import pandas as pd
import joblib


# --------------------------------------------------
# Load the trained model
# --------------------------------------------------

model = joblib.load("model/house_price_model.pkl")


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="California House Value Predictor",
    page_icon="🏠",
    layout="centered"
)


# --------------------------------------------------
# Title
# --------------------------------------------------

st.title("🏠 California House Value Predictor")

st.write(
    "Enter the housing and demographic information below "
    "to predict the median house value."
)

st.divider()


# --------------------------------------------------
# User Inputs
# --------------------------------------------------

st.subheader("Enter Property Information")

col1, col2 = st.columns(2)

with col1:
    med_inc = st.number_input(
        "Median Income",
        min_value=0.0,
        value=5.0,
        step=0.1
    )

    house_age = st.number_input(
        "House Age",
        min_value=0.0,
        value=25.0,
        step=1.0
    )

    ave_rooms = st.number_input(
        "Average Rooms",
        min_value=0.0,
        value=5.0,
        step=0.1
    )

    ave_bedrms = st.number_input(
        "Average Bedrooms",
        min_value=0.0,
        value=1.0,
        step=0.1
    )


with col2:
    population = st.number_input(
        "Population",
        min_value=0.0,
        value=1000.0,
        step=100.0
    )

    ave_occup = st.number_input(
        "Average Occupancy",
        min_value=0.0,
        value=3.0,
        step=0.1
    )

    latitude = st.number_input(
        "Latitude",
        value=35.0,
        step=0.1
    )

    longitude = st.number_input(
        "Longitude",
        value=-120.0,
        step=0.1
    )


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if st.button("🔮 Predict House Value", use_container_width=True):

    # Create input DataFrame
    input_data = pd.DataFrame(
        [[
            med_inc,
            house_age,
            ave_rooms,
            ave_bedrms,
            population,
            ave_occup,
            latitude,
            longitude
        ]],
        columns=[
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
            "Latitude",
            "Longitude"
        ]
    )

    # Make prediction
    prediction = model.predict(input_data)

    # California Housing target is expressed in units of $100,000
    predicted_value = prediction[0] * 100000

    st.divider()

    st.subheader("Predicted Median House Value")

    st.success(
        f"💰 ${predicted_value:,.2f}"
    )

    st.caption(
        "Prediction generated using the trained Machine Learning model."
    )
