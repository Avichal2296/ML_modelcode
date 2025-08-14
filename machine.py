import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

data = {
    'Gender': ['Male'] * 10 + ['Female'] * 10,
    'Height_cm': [167, 170, 172, 175, 178, 165, 180, 177, 169, 173,
                  155, 158, 160, 162, 164, 157, 161, 159, 156, 163],
    'Weight_kg': [65, 70, 72, 75, 78, 68, 82, 80, 69, 73,
                  50, 52, 53, 55, 57, 51, 54, 52, 50, 56]
}

df = pd.DataFrame(data)
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
X = df[['Height_cm', 'Gender']]
y = df['Weight_kg']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

X_test_plot = X_test.copy()
X_test_plot['Predicted_Weight'] = y_pred
X_test_plot['Actual_Weight'] = y_test.values

plt.figure(figsize=(10,6))
plt.scatter(X_test_plot['Height_cm'], X_test_plot['Actual_Weight'], color='blue', label='Actual')
plt.scatter(X_test_plot['Height_cm'], X_test_plot['Predicted_Weight'], color='red', label='Predicted')
plt.xlabel('Height (cm)')
plt.ylabel('Weight (kg)')
plt.title('Actual vs Predicted Weight by Height')
plt.legend()
plt.grid(True)
plt.show()

print("Mean Squared Error:", mse)
print("R² Score:", r2)