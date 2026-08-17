import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Study Hours vs Score Predictor", page_icon="📊")

st.title("📊 Study Hours vs Score Predictor")
st.write("Ye app Linear Regression use kar ke study hours ke basis pe score predict karti hai.")

# --- File upload ---
st.sidebar.header("Data Upload")
uploaded_file = st.sidebar.file_uploader("Apni CSV upload karo (columns: hours, score)", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
else:
    st.sidebar.info("Koi file upload nahi ki gayi — sample data use ho rahi hai.")
    data = pd.DataFrame({
        "hours": [1, 2, 3, 4, 5, 6, 7, 8],
        "score": [15, 25, 35, 45, 55, 65, 75, 85]
    })

st.subheader("Dataset Preview")
st.dataframe(data.head())

# --- Train model ---
x = data[["hours"]]
y = data["score"]

model = LinearRegression()
model.fit(x, y)
predicted_score = model.predict(x)

mae = mean_absolute_error(y, predicted_score)
mse = mean_squared_error(y, predicted_score)
rmse = np.sqrt(mse)

st.subheader("Model Evaluation")
col1, col2, col3 = st.columns(3)
col1.metric("MAE", f"{mae:.2f}")
col2.metric("MSE", f"{mse:.2f}")
col3.metric("RMSE", f"{rmse:.2f}")

# --- Plot ---
st.subheader("Hours vs Score (Actual vs Predicted)")
chart_data = data.copy()
chart_data["predicted_score"] = predicted_score
st.line_chart(chart_data.set_index("hours")[["score", "predicted_score"]])

# --- New prediction ---
st.subheader("🔮 Naya Prediction Try Karo")
new_hours = st.slider("Study hours select karo:", min_value=0, max_value=24, value=9)
new_pred = model.predict([[new_hours]])
st.success(f"{new_hours} hours padhne pe predicted score: **{new_pred[0]:.2f}**")
