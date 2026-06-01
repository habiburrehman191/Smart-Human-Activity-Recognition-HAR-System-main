# Human Activity Recognition (HAR) System

## Overview
A machine learning pipeline that classifies human physical activities using smartphone sensor data with **97.8% accuracy**. The system processes raw sensor data, handles class imbalance, reduces dimensionality, and deploys multiple ML models for robust activity recognition.

## Key Features
- **97.83% Test Accuracy** using Support Vector Machines
- **6 Activity Classes**: Walking, Sitting, Standing, Laying, Walking Upstairs, Walking Downstairs
- **Advanced Preprocessing**: SMOTE for class balancing + PCA for dimensionality reduction
- **Multiple Model Comparison**: SVM, Random Forest, KNN, Logistic Regression
- **Production Ready**: Saved models for real-time deployment

## Architecture

### Data Pipeline
1. **Raw Sensor Data** (562 features from accelerometer/gyroscope)
2. **Preprocessing**: Label encoding + SMOTE balancing
3. **Dimensionality Reduction**: PCA (67 components, 95% variance)
4. **Train/Validation/Test Split**: 70%/15%/15%

### Model Performance
| Model | Validation Accuracy | Test Accuracy |
|-------|-------------------|---------------|
| Support Vector Machine | 97.49% | **97.83%** |
| Logistic Regression | 97.26% | 97.60% |
| K-Nearest Neighbors | 96.34% | 95.49% |
| Random Forest | 95.54% | 95.31% |

## Installation & Usage

### Prerequisites
```bash
pip install pandas numpy scikit-learn imbalanced-learn seaborn matplotlib joblib
