# Loan Approval Prediction

## Project Overview

This project is an end-to-end Machine Learning application designed to predict loan approval status based on applicant information, financial details, credit history, and other relevant factors.

The project involves data preprocessing, exploratory data analysis, model training, performance evaluation, and the development of an interactive Streamlit application.

## Objectives

- Analyze factors associated with loan approval.
- Clean and preprocess the dataset.
- Train and compare multiple classification models.
- Identify the best-performing machine learning model.
- Develop an interactive loan prediction application.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook
- Pickle

## Dataset Description

The dataset contains applicant information, including:

- Gender
- Marital Status
- Dependents
- Education
- Self Employment
- Applicant Income
- Co-applicant Income
- Loan Amount
- Loan Amount Term
- Credit History
- Property Area

Target Variable: `Loan_Status`

- Y: Loan Approved
- N: Loan Rejected

## Project Methodology

### 1. Data Preprocessing

- Removed unnecessary columns.
- Handled missing values using mode and median imputation.
- Converted categorical variables using one-hot encoding.
- Applied StandardScaler for feature scaling.
- Split the dataset into 80% training and 20% testing data.

### 2. Exploratory Data Analysis

- Loan approval distribution.
- Credit history versus loan approval status.
- Random Forest feature importance analysis.

### 3. Machine Learning Models

The following classification algorithms were implemented:

- Logistic Regression
- Random Forest Classifier
- Decision Tree Classifier

### 4. Model Evaluation

Models were evaluated using accuracy scores, classification reports, confusion matrices, and cross-validation where applicable.

| Model | Test Accuracy | 5-Fold CV Accuracy |
|---|---:|---:|
| Logistic Regression | 78.86% | 81.05% |
| Random Forest | 77.24% | 79.02% |
| Decision Tree | 68.29% | Not performed |

Logistic Regression achieved the highest test accuracy and was selected as the final model for the Streamlit application.

## Streamlit Application

An interactive user interface was developed using Streamlit, allowing users to enter applicant details and obtain loan approval predictions.

### Application Features

- Interactive applicant information form.
- Real-time loan status prediction.
- Prediction probability displayed as a confidence score.
- Custom CSS styling.
- Integration with the saved model and feature scaler.

## Application Screenshots

### 1. Loan Approval Predictor Interface

Interactive Streamlit interface for entering applicant details.

![Application Interface](screenshots/interface.webp.png)

### 2. Loan Approved Prediction

Example of a loan approval prediction with a model confidence score of 81.04%.

![Loan Approved](screenshots/approved.webp.png)

### 3. Loan Rejected Prediction

Example of a loan rejection prediction with a model confidence score of 78.44%.

![Loan Rejected](screenshots/rejected.webp.png)

## Repository Structure

    Loan-Approval-Prediction/
    ├── loan_prediction.ipynb
    ├── loan.csv
    ├── app-new.py
    ├── loan_model.pkl
    ├── scaler.pkl
    ├── requirements.txt
    └── README.md

## How to Run the Project

1. Download or clone this repository.

2. Open a terminal in the project directory.

3. Install the required dependencies:

   pip install -r requirements.txt

4. Run the Streamlit application:

   streamlit run app-new.py

5. Enter the applicant details to generate a prediction.

## Key Learnings

- Data cleaning and preprocessing.
- Exploratory data analysis.
- Feature encoding and scaling.
- Classification model development.
- Model comparison and performance evaluation.
- Model serialization using Pickle.
- Machine learning application development using Streamlit.

## Future Improvements

- Hyperparameter tuning.
- Pipeline-based preprocessing to reduce data leakage.
- Improved prediction performance.
- Class imbalance handling.
- Fairness and bias evaluation.
- Cloud deployment of the Streamlit application.

## Disclaimer

This project is developed for educational and portfolio purposes. It is not intended for real-world lending or financial decision-making.

## Author

**Ankit Thakur**

M.Sc. Mathematics and Data Science  
MIT World Peace University, Pune
