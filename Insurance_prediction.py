import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv('Social_Network_Ads.csv')

print(data.head())
print(data.isnull().sum())

# Features and target
X = data[['Age', 'EstimatedSalary']]
y = data['Purchased']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Models
lr = LogisticRegression()
knn = KNeighborsClassifier(n_neighbors=5)
svm = SVC(kernel='linear')
dt = DecisionTreeClassifier()
rf = RandomForestClassifier(n_estimators=100, random_state=42)

# Train
lr.fit(X_train, y_train)
knn.fit(X_train, y_train)
svm.fit(X_train, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)

# Predictions
y_pred_lr = lr.predict(X_test)
y_pred_knn = knn.predict(X_test)
y_pred_svm = svm.predict(X_test)
y_pred_dt = dt.predict(X_test)
y_pred_rf = rf.predict(X_test)

# Accuracy scores
print("\nAccuracy Scores:")
print("Logistic Regression:", accuracy_score(y_test, y_pred_lr))
print("KNN:", accuracy_score(y_test, y_pred_knn))
print("SVM:", accuracy_score(y_test, y_pred_svm))
print("Decision Tree:", accuracy_score(y_test, y_pred_dt))
print("Random Forest:", accuracy_score(y_test, y_pred_rf))

# Best model Classification Report
print("\nClassification Report (Random Forest):")
print(classification_report(y_test, y_pred_rf))

# Visualization
plt.figure(figsize=(10, 6))
sns.scatterplot(x='Age', y='EstimatedSalary', hue='Purchased', data=data)
plt.title("Age vs Salary (Purchase Behaviour)")
plt.xlabel("Age")
plt.ylabel("Estimated Salary")
plt.legend(title="Purchased")
plt.show()

# Scenarios
scenarios = [
    [30, 87000],
    [40, 0],
    [40, 100000],
    [50, 0],
    [18, 0],
    [22, 600000],
    [35, 2500000],
    [60, 100000000]
]

scenarios_scaled = scaler.transform(scenarios)
predictions = rf.predict(scenarios_scaled)

print("\nPredictions for Scenarios:")
for i, scenario in enumerate(scenarios):
    print(f"Age: {scenario[0]}, Salary: {scenario[1]} → Purchase: {predictions[i]}")

# Feature Importance
feature_importances = pd.Series(rf.feature_importances_, index=['Age', 'EstimatedSalary'])
feature_importances.nlargest(2).plot(kind='barh')
plt.title("Feature Importance")
plt.show()
