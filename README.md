# Loan Approval Prediction System

A machine learning-powered system designed to predict whether a loan application will be approved or rejected based on various financial and personal factors.

## 🚀 Overview

This project implements an end-to-end Machine Learning pipeline for loan approval prediction. It uses a Random Forest Classifier optimized with GridSearchCV to achieve high accuracy and reliability.

## ✨ Features

- **High Accuracy**: Optimized Random Forest model providing consistent and reliable predictions.
- **Data-Driven Insights**: Feature importance analysis to understand key drivers of loan approval.
- **Web Interface**: A Streamlit-based dashboard for real-time predictions and model insights.
- **Professional Analytics**: Includes EDA (Exploratory Data Analysis) scripts for dataset visualization.

## 🛠️ Technology Stack

- **Python**: Core programming language.
- **Pandas/Scikit-learn**: Data manipulation and machine learning.
- **Joblib**: Model serialization.
- **Streamlit**: Web framework for the interactive dashboard.
- **Matplotlib/Seaborn**: Data visualization.

## 📂 Project Structure

```text
├── data/                    # Dataset (Excluded from GitHub)
├── app.py                   # Flask Web Application
├── train_model.py           # Model Training & Optimization Script
├── eda.py                   # Exploratory Data Analysis Script
├── loan_model.pkl           # Trained Random Forest Model
├── feature_importance.pkl   # Saved Feature Importance Data
└── README.md                # Project Documentation
```

## ⚙️ How to Run

1. **Clone the repository**:
   ```bash
   git clone https://github.com/adityarajvarshney1-1402/loan-approval-prediction.git
   cd loan-approval-prediction
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Model Training** (Optional):
   ```bash
   python train_model.py
   ```

4. **Launch the Web App**:
   ```bash
   streamlit run app.py
   ```

## 📊 Model Performance

- **Mean CV Accuracy**: High 90s (Optimized via GridSearchCV)
- **Primary Features**: Income, Credit Score, Loan Amount, and Education.

---

Built by [Aditya Raj Varshney](https://github.com/adityarajvarshney1-1402)
