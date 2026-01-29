# -------------------------------
# Student Pass/Fail Prediction
# Using Decision Tree Algorithm
# -------------------------------

# Step 1: Import libraries
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Step 2: Create dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 2, 7, 8, 4],
    'Attendance': [60, 65, 70, 75, 80, 85, 60, 90, 95, 78],
    'Result': [0, 0, 0, 1, 1, 1, 0, 1, 1, 1]  # 1 = Pass, 0 = Fail
}

df = pd.DataFrame(data)

# Step 3: Features and target
X = df[['Study_Hours', 'Attendance']]
y = df['Result']

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Step 5: Train Decision Tree model
model = DecisionTreeClassifier(criterion='entropy')
model.fit(X_train, y_train)

# Step 6: Model accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%\n")

# -------------------------------
# USER INPUT SECTION
# -------------------------------

print("=== Student Result Prediction System ===")

study_hours = float(input("Enter daily study hours: "))
attendance = float(input("Enter attendance percentage: "))

# Step 7: Prediction
user_input = [[study_hours, attendance]]
prediction = model.predict(user_input)[0]

# Step 8: User-friendly output
print("\n=== Result ===")

if prediction == 1:
    print("🎉 CONGRATULATIONS!")
    print("Based on your study habits and attendance, you are likely to PASS.")
else:
    print("⚠️ ATTENTION!")
    print("You are at risk of FAILING.")
    print("Try increasing study hours and improving attendance.")

print("\nKeep working hard and stay consistent!")
