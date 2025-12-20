import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download
import joblib

# Download and load the model
model_path = hf_hub_download(repo_id="royjoseblr/superkart", filename="best_superkart_v1.joblib")
model = joblib.load(model_path)

# Streamlit UI for Machine Failure Prediction
st.title("Superkart App")
st.write("""
This application predicts the cost of products based on its operational parameters.
Please enter the sensor and configuration data below to get a prediction.
""")

# User input
Store_Type = st.selectbox("Store Type", ["Supermarket Type1", "Supermarket Type2", "Departmental Store", "Food Mart"])
Store_Location_City_Type = st.selectbox("Store Location City Type", ["Tier 1", "Tier 2", "Tier 3"])
Store_Size = st.selectbox("Store Size", ["Small", "Medium", "High"])
Product_Sugar_Content = st.selectbox("Product Sugar Content", ["Low Sugar", "No Sugar", "Regular"])

Product_Weight = st.number_input("Product Weight", min_value=0, max_value=100.0, value=1.0, step=0.1)
Product_Allocated_Area = st.number_input("Product_Allocated_Area", min_value=0, max_value=1.0, value=0.1, step=0.01)
Product_MRP = st.number_input("Product_MRP", min_value=0, max_value=1000, value=1)
Store_Establishment_Year = st.number_input("Store_Establishment_Year", min_value=2000, max_value=2026, value=2020, step=1)

# Assemble input into DataFrame
input_data = pd.DataFrame([{
    'Product_Weight': Product_Weight,
    'Product_Allocated_Area': Product_Allocated_Area,
    'Product_MRP': Product_MRP,
    'Store_Establishment_Year': Store_Establishment_Year,
    'Store_Type': Store_Type,
    'Store_Location_City_Type': Store_Location_City_Type,
    'Store_Size': Store_Size,
    'Product_Sugar_Content': Product_Sugar_Content,
}])


if st.button("Predict SAALES"):
    prediction = model.predict(input_data)[0]
    result = "Store Sales Total" 
    st.subheader("Prediction Result:")
    st.success(f"The model predicts: **{result}**")
