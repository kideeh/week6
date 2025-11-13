# smart_agriculture_simulation.py
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# 1️⃣ Simulated sensor readings (IoT)
# Sensors: Soil Moisture, Temperature, Humidity, Light Intensity
np.random.seed(42)
data = {
    "Soil_Moisture": np.random.uniform(30, 90, 50),
    "Temperature": np.random.uniform(18, 35, 50),
    "Humidity": np.random.uniform(40, 85, 50),
    "Light_Intensity": np.random.uniform(300, 1000, 50)
}

# Target variable: Crop Yield (tons/ha)
data["Crop_Yield"] = (
    0.05 * data["Soil_Moisture"] +
    0.03 * data["Temperature"] +
    0.04 * data["Humidity"] +
    0.002 * data["Light_Intensity"] +
    np.random.normal(0, 0.5, 50)
)

df = pd.DataFrame(data)

# 2️⃣ Split input and target
X = df[["Soil_Moisture", "Temperature", "Humidity", "Light_Intensity"]]
y = df["Crop_Yield"]

# 3️⃣ Train AI Model (Linear Regression)
model = LinearRegression()
model.fit(X, y)

# 4️⃣ Predict crop yield for new IoT readings
sample_input = np.array([[65, 28, 60, 800]])  # Example: sample from sensors
predicted_yield = model.predict(sample_input)

print("\n--- SMART AGRICULTURE SYSTEM ---")
print(f"Soil Moisture: 65 | Temperature: 28°C | Humidity: 60% | Light: 800 Lux")
print(f"Predicted Crop Yield: {predicted_yield[0]:.2f} tons/ha\n")

# 5️⃣ Visualization
plt.scatter(df["Soil_Moisture"], df["Crop_Yield"], label="Data Points")
plt.xlabel("Soil Moisture")
plt.ylabel("Crop Yield (tons/ha)")
plt.title("Relationship Between Soil Moisture and Crop Yield")
plt.legend()
plt.show()
