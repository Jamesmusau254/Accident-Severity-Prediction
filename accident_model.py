import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle
import matplotlib.pyplot as plt

# Step 1: Create dataset
data = {
    'Vehicle_Speed': [80, 60, 100, 70, 90],
    'Weather_Condition': [2, 1, 2, 1, 2],
    'Road_Surface': [2, 1, 2, 1, 2],
    'Driver_Age': [25, 40, 30, 35, 28],
    'Light_Condition': [2, 1, 2, 1, 2],
    'Accident_Severity': [3, 1, 3, 2, 3]
}

df = pd.DataFrame(data)

# Step 2: Define variables
X = df[['Vehicle_Speed', 'Weather_Condition', 'Road_Surface', 'Driver_Age', 'Light_Condition']]
y = df['Accident_Severity']

# Step 3: Train model
model = LinearRegression()
model.fit(X, y)

# Step 4: Save model
with open('accident_severity_model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model trained and saved successfully!")

# Step 5: Display model details
print("\nModel Coefficients:")
print(model.coef_)

print("\nModel Intercept:")
print(model.intercept_)

# Step 6: Test prediction
new_data = pd.DataFrame({
    'Vehicle_Speed': [85],
    'Weather_Condition': [2],
    'Road_Surface': [2],
    'Driver_Age': [30],
    'Light_Condition': [2]
})

prediction = model.predict(new_data)
print("\nPredicted Accident Severity:", prediction)

# =====================================================
# OPTION 1: VISUALIZATION (Matplotlib)
# =====================================================
plt.figure(figsize=(8, 5))
plt.scatter(df['Vehicle_Speed'], df['Accident_Severity'], color='blue', label='Actual Data')
plt.plot(df['Vehicle_Speed'], model.predict(X), color='red', label='Regression Line')
plt.xlabel('Vehicle Speed (km/h)')
plt.ylabel('Accident Severity')
plt.title('Linear Regression Model - Accident Severity Prediction')
plt.legend()
plt.show()

# =====================================================
# OPTION 2: SIMPLE WEB APP (Streamlit)
# =====================================================
# To run this section, save this file and in terminal run:
# streamlit run accident_model.py

"""
# Accident Severity Prediction System 🚗💥

This web interface allows you to test the trained model interactively.
"""

try:
    import streamlit as st

    st.title("🚗 Accident Severity Prediction System")

    speed = st.slider("Vehicle Speed (km/h):", 40, 150, 85)
    weather = st.selectbox("Weather Condition (1=Clear, 2=Rainy):", [1, 2])
    road = st.selectbox("Road Surface (1=Dry, 2=Wet):", [1, 2])
    age = st.slider("Driver Age:", 18, 70, 30)
    light = st.selectbox("Light Condition (1=Day, 2=Night):", [1, 2])

    # Predict using trained model
    input_data = pd.DataFrame({
        'Vehicle_Speed': [speed],
        'Weather_Condition': [weather],
        'Road_Surface': [road],
        'Driver_Age': [age],
        'Light_Condition': [light]
    })

    pred = model.predict(input_data)[0]
    st.subheader(f"Predicted Accident Severity: {pred:.2f}")

except ModuleNotFoundError:
    print("\nStreamlit not installed. To enable web interface, run:")
    print("pip install streamlit")
