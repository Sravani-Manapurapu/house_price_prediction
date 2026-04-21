# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Step 1: Create dataset
df = pd.DataFrame({
    'area': [1200, 1500, 1800, 2000, 2200, 2500, 2700, 3000],
    'rooms': [2, 3, 3, 4, 4, 5, 5, 6],
    'price': [5000000, 6500000, 8000000, 9500000, 11000000, 13000000, 15000000, 18000000]
})

# Step 2: Display dataset
print("Dataset:\n", df)

# Step 3: Features and target
X = df[['area', 'rooms']]
y = df['price']

# Step 4: Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 6: Predictions
predictions = model.predict(X_test)

# Step 7: Evaluation
mse = mean_squared_error(y_test, predictions)

print("\nPredicted Prices:", predictions)
print("Actual Prices:", list(y_test))
print("Mean Squared Error:", mse)

# Step 8: Visualization
plt.scatter(y_test, predictions)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")
plt.show()

# Step 9: User Input Prediction (FIXED - no warning)
print("\n--- Predict Your Own House Price ---")

try:
    area = float(input("Enter area: "))
    rooms = int(input("Enter number of rooms: "))

    # ✅ FIX: Use DataFrame instead of numpy array
    new_house = pd.DataFrame([[area, rooms]], columns=['area', 'rooms'])

    predicted_price = model.predict(new_house)

    print("Predicted House Price:", predicted_price[0])

except ValueError:
    print("❌ Please enter valid numbers only!")