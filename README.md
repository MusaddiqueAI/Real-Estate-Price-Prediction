# 🏠 Real Estate Price Prediction – Week 1

**Created by Musaddique Rahman**

## Project
Artificial Intelligence Internship – Afynix Digital

This project predicts real-estate prices from property features using Machine Learning.

## Dataset
- 2,000 records
- 10 original columns
- Target: `Price`
- Numerical features: `Area`, `Bedrooms`, `Bathrooms`, `Floors`, `YearBuilt`
- Categorical features: `Location`, `Condition`, `Garage`
- `Id` is used only as an identifier and is excluded from model training.

## Technologies
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, One-Hot Encoding, Linear Regression, Random Forest Regressor, Gradio, Google Colab.

## Workflow
1. Data loading and inspection
2. Missing-value and duplicate checks
3. Exploratory Data Analysis
4. Correlation analysis
5. Feature engineering (`HouseAge`)
6. One-Hot Encoding
7. 80/20 train-test split
8. Linear Regression
9. Random Forest
10. MAE, RMSE and R² evaluation
11. Gradio prediction interface

## Model Results
Recorded test results from the project:

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 243,241.98 | 279,859.73 | -0.006718 |
| Random Forest | 253,272.36 | 293,298.58 | -0.105724 |

The current Linear Regression result is slightly better, but both R² scores are negative. Further model improvement is required before claiming strong predictive performance.

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

The Gradio app will open with inputs for Area, Bedrooms, Bathrooms, Floors, Year Built, Location, Condition and Garage.

## Files

```text
real-estate-price-prediction/
├── dataset/
│   └── House_Price_Prediction_Dataset.csv
├── notebook/
│   └── Real_Estate_Price_Prediction.ipynb
├── app.py
├── requirements.txt
├── README.md
├── report/
│   └── Week_1_Real_Estate_Price_Prediction_Report_Musaddique_Rahman.docx
└── screenshots/
```

## Author
**Musaddique Rahman**

#ArtificialIntelligence #MachineLearning #Python #DataScience #Gradio #ScikitLearn #Internship
