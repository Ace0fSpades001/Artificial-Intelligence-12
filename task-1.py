# -------------------------------
# Scam Detection using Random Forest
# -------------------------------

# Step 1: Import required libraries
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Step 2: Create a real-world style dataset
# 1 = Yes, 0 = No
data = {
    'Message_Length': [50, 300, 120, 450, 80, 500, 60, 350],
    'Has_Link': [0, 1, 1, 1, 0, 1, 0, 1],
    'Has_Attachment': [0, 1, 0, 1, 0, 1, 0, 1],
    'Is_Scam': [0, 1, 0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

# Step 3: Split features and target
X = df[['Message_Length', 'Has_Link', 'Has_Attachment']]
y = df['Is_Scam']

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Step 5: Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 6: Model accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%\n")

# -------------------------------
# USER INPUT SECTION
# -------------------------------

print("=== Scam Detection System ===")

length = int(input("Enter message length: "))
link = int(input("Does the message contain a link? (1 = Yes, 0 = No): "))
attachment = int(input("Does the message contain an attachment? (1 = Yes, 0 = No): "))

# Step 7: Prediction for user input
user_data = [[length, link, attachment]]
prediction = model.predict(user_data)[0]

# Step 8: User-friendly output
print("\n=== Result ===")

if prediction == 1:
    print("⚠️ WARNING: This message is likely a SCAM.")
    print("Please do NOT click on links or download attachments.")
else:
    print("✅ This message appears to be SAFE.")
    print("No common scam indicators were detected.")

print("\nStay alert. Stay safe.")
