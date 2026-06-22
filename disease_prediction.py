import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load the medical dataset using Pandas
df=pd.read_csv("disease.csv")

# 2. Separate features (X) from the target diagnosis (y)
X = df.drop(columns=['disease'])
y = df['disease']

# 3. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Scale features (Critical in healthcare data so large numbers don't skew the model)

# 5. Train a Classifier
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 6. Evaluate accuracy
symptom_names = ["fever", "cough", "sneezing", "running_nose", "headache", "body_pain",
                     "loss_of_taste", "shortness_of_breath", "rash", "joint_pain", "muscle_pain", 
                     "chills", "sweating", "abdominal_pain", "weakness", "loss_of_appetite"]
try:
    print("Enter symptoms as binary (1 for yes, 0 for no):")
    symptoms = []
    for symptom in symptom_names:
        value = int(input(f"Do you have {symptom}? (1 for yes, 0 for no): "))
        symptoms.append(value)
    new_symptoms=[symptoms]
    prediction = model.predict(new_symptoms)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    print(f"Predicted Disease: {prediction[0]}")
    print(f"Model Accuracy: {accuracy}")
except ValueError:
    print("Invalid input. Please enter 1 for yes or 0 for no.")
