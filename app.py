import streamlit as st
import joblib
import pandas as pd

# Load the trained AI brain and features
@st.cache_resource
def load_model():
    model = joblib.load('5g_lag_predictor.pkl')
    features = joblib.load('model_features.pkl')
    return model, features

model, features = load_model()

# App layout and styling
st.set_page_config(page_title="5G Network Slice Analyzer", page_icon="📡", layout="centered")
st.title("📡 5G Network Slice Predictive Analyzer")
st.markdown("Predict user plane latency based on current slice metrics using Machine Learning.")

st.sidebar.header("🕹️ Control Panel")
st.sidebar.markdown("Adjust live network metrics to see predictive optimization changes.")

# Dynamically build the UI input controls based on saved features
user_inputs = {}
for feat in features:
    if feat == 'Packet Loss Rate':
        user_inputs[feat] = st.sidebar.slider("Packet Loss Rate", min_value=0.0, max_value=1.0, value=0.005, step=0.001, format="%.3f")
    elif feat == 'LTE/5g Category':
        user_inputs[feat] = st.sidebar.number_input("LTE/5G Category Slice", min_value=1, max_value=22, value=14, step=1)
    else:
        # Toggle buttons for binary features (IoT, Healthcare, etc.)
        choice = st.sidebar.selectbox(f"Is traffic type: {feat}?", options=["No", "Yes"])
        user_inputs[feat] = 1 if choice == "Yes" else 0

# Prediction Execution
st.subheader("📊 Live Network Performance Inference")

if st.button("Run Predictive Analytics", type="primary"):
    # Convert input to DataFrame matching training format
    input_df = pd.DataFrame([user_inputs])
    
    # Run the model
    predicted_delay = model.predict(input_df)[0]
    
    # Visual metrics readout
    st.metric(label="Predicted Packet Delay Status", value=f"{predicted_delay:.2f} ms")
    
    # Alert status based on delay limits
    if predicted_delay < 20:
        st.success("🟢 Quality of Service (QoS): Optimal. Excellent for URLLC slices.")
    elif predicted_delay < 50:
        st.warning("🟡 Quality of Service (QoS): Nominal. Acceptable for standard mobile broadband.")
    else:
        st.error("🔴 Quality of Service (QoS): Congested. Resource reallocation recommended.")
else:
    st.info("Adjust the parameters in the left sidebar and click 'Run Predictive Analytics' to query the AI model.")