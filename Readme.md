# Customer Insurance Purchase Prediction

This project predicts whether a customer will purchase insurance based on their Age and Estimated Salary. Multiple machine learning algorithms were used and compared to find the best performing model.

## Dataset
The dataset used is Social_Network_Ads.csv which contains:
- Age
- EstimatedSalary
- Purchased (0 or 1)

## Models Used
- Logistic Regression
- KNN
- SVM
- Decision Tree
- Random Forest

## Methodology
1. Data loading and preprocessing
2. Splitting into training and test sets
3. Feature scaling using StandardScaler
4. Training all five models
5. Evaluating accuracy and performance metrics
6. Prediction of scenarios

## Results
- Logistic Regression: 85%
- KNN: 93%
- SVM: 85%
- Decision Tree: 84%
- Random Forest: 90%

Random Forest performed the best overall.

## How to Run
Install dependencies:
pip install -r requirements.txt

Run the program:
python insurance_prediction.py

## Report
The full explanation is available in:
customer_insurance_purchase.docx
