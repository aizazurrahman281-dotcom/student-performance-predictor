import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("data.csv")

# Input (X) and Output (y)
X = df[["Hours_Studied"]]
y = df["Marks"]

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Take user input
hours = float(input("Enter study hours: "))

# Predict
prediction = model.predict([[hours]])

print("Predicted Marks:", round(prediction[0], 2))


import matplotlib.pyplot as plt

plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Student Performance Prediction")
plt.show()