
# Student Performance Analysis and Prediction Using Machine Learning

## 1. Project Overview
This project analyzes student academic performance and predicts final grades using Machine Learning.

The model uses student characteristics and previous academic grades to estimate the final grade (G3).

## 2. Dataset
Dataset: UCI Student Performance Dataset

File used: student-mat.csv

- Total records: 395
- Total attributes: 33
- Target variable: G3

Dataset source:
https://archive.ics.uci.edu/dataset/320/student+performance

## 3. Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## 4. Machine Learning Algorithm
Multiple Linear Regression

## 5. Methodology
1. Load and explore the dataset.
2. Select input features and target variable.
3. Split the dataset into training and testing sets.
4. Encode categorical features using One-Hot Encoding.
5. Train the Linear Regression model.
6. Evaluate the model using MAE, RMSE and R².
7. Visualize actual and predicted grades.

## 6. Model Results

- MAE: 1.3637
- RMSE: 2.1209
- R²: 0.7806

## 7. How to Run

1. Install the required libraries.
2. Place student-mat.csv in the project folder.
3. Run student_performance.py.

## 8. Limitations
The dataset contains student records from two Portuguese schools. The model's performance may not generalize to other educational populations.
