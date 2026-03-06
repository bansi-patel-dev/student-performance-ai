# Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# Step 1: Load CSV File
data = pd.read_csv("data.csv")

# Step 2: Display First 5 Rows
print("First 5 Rows of Data:")
print(data.head())

# Step 3: Separate Input (X) and Output (y)
X = data[["study_hours", "attendance", "assignment_marks"]]
y = data["result"]

# Step 4: Split Data into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Create Model (Logistic Regression for 0/1 output)
model = LogisticRegression()

# Step 6: Train Model
model.fit(X_train, y_train)

# Step 7: Predict
y_pred = model.predict(X_test)

# Step 8: Print Predictions
print("\nPredicted Results:")
print(y_pred)

# Step 9: Print Model Accuracy
accuracy = model.score(X_test, y_test)
print("\nModel Accuracy:", accuracy)

# Optional: Simple Visualization (study_hours vs result)
plt.scatter(data["study_hours"], data["result"])
plt.xlabel("Study Hours")
plt.ylabel("Result (0=Fail, 1=Pass)")
plt.title("Study Hours vs Result")
plt.show()

# Fun Easter Egg 😄 (optional)
# import antigravity