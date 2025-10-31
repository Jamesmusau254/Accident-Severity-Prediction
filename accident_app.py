import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# Load trained model
with open('accident_severity_model.pkl', 'rb') as file:
    model = pickle.load(file)

# App title
st.title("🚦 Accident Severity Prediction System")
st.write("This system predicts accident severity based on given road and driver conditions using a Linear Regression model.")

# Input fields
speed = st.slider("Vehicle Speed (km/h)", 0, 200, 80)
weather = st.selectbox("Weather Condition", [1, 2], format_func=lambda x: "Sunny" if x == 1 else "Rainy")
road = st.selectbox("Road Surface", [1, 2], format_func=lambda x: "Dry" if x == 1 else "Wet")
age = st.slider("Driver Age", 18, 70, 30)
light = st.selectbox("Light Condition", [1, 2], format_func=lambda x: "Day" if x == 1 else "Night")

# Create DataFrame for input
input_data = pd.DataFrame({
    'Vehicle_Speed': [speed],
    'Weather_Condition': [weather],
    'Road_Surface': [road],
    'Driver_Age': [age],
    'Light_Condition': [light]
})

# Predict button
if st.button("Predict Severity"):
    prediction = model.predict(input_data)
    st.success(f"🚧 Predicted Accident Severity: {prediction[0]:.2f}")

    # Visualization Section
    st.subheader("📊 Linear Regression Visualization")

    # Sample dataset (same as training)
    df = pd.DataFrame({
        'Vehicle_Speed': [80, 60, 100, 70, 90],
        'Weather_Condition': [2, 1, 2, 1, 2],
        'Road_Surface': [2, 1, 2, 1, 2],
        'Driver_Age': [25, 40, 30, 35, 28],
        'Light_Condition': [2, 1, 2, 1, 2],
        'Accident_Severity': [3, 1, 3, 2, 3]
    })

    X = df[['Vehicle_Speed', 'Weather_Condition', 'Road_Surface', 'Driver_Age', 'Light_Condition']]
    y = df['Accident_Severity']

    # Sort data by Vehicle Speed for smoother line
    df = df.sort_values(by='Vehicle_Speed')
    X = df[['Vehicle_Speed', 'Weather_Condition', 'Road_Surface', 'Driver_Age', 'Light_Condition']]

    # Create scatter plot and regression line
    fig, ax = plt.subplots()
    ax.scatter(df['Vehicle_Speed'], df['Accident_Severity'], color='blue', label='Actual Data')

    y_pred = model.predict(X)
    ax.plot(df['Vehicle_Speed'], y_pred, color='red', label='Regression Line')

    # Mark user's input as a green dot
    ax.scatter(speed, prediction[0], color='green', s=100, label='Your Prediction')

    ax.set_xlabel('Vehicle Speed')
    ax.set_ylabel('Accident Severity')
    ax.set_title('Relationship Between Vehicle Speed and Accident Severity')
    ax.legend()

    st.pyplot(fig)

# Footer
st.write("---")
st.caption("Created by James Musau — Linear Regression Project")
