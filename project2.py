# AI Project 2 - Data Classification Using AI

# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Create dataset
data = {
    'StudyHours': [1,2,3,4,5,6,7,8,2,5],
    'Attendance': [40,50,60,65,70,80,85,90,55,75],
    'Assignment': [0,0,1,1,1,1,1,1,0,1],
    'Result': ['Fail','Fail','Pass','Pass','Pass',
               'Pass','Pass','Pass','Fail','Pass']
}

# Convert dataset to DataFrame
df = pd.DataFrame(data)

# Display dataset
print("Student Dataset")
print(df)

# Features (Input)
X = df[['StudyHours', 'Attendance', 'Assignment']]

# Labels (Output)
y = df['Result']

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Decision Tree model
model = DecisionTreeClassifier()

# Train model
model.fit(X_train, y_train)

# Predict test data
predictions = model.predict(X_test)

# Check accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nPredictions:")
print(predictions)

print("\nModel Accuracy:")
print(accuracy)

# Test with new student data
new_student = [[4, 70, 1]]

result = model.predict(new_student)

print("\nNew Student Prediction:")
print(result)