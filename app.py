import pandas as pd
import gradio as gr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("dataset/House_Price_Prediction_Dataset.csv")
df["HouseAge"] = 2026 - df["YearBuilt"]

X = df.drop(columns=["Price", "Id"])
y = df["Price"]

categorical_features = ["Location", "Condition", "Garage"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(n_estimators=200, random_state=42))
])

model.fit(X_train, y_train)

def predict_price(area, bedrooms, bathrooms, floors, year_built,
                  location, condition, garage):
    house_age = 2026 - year_built

    input_data = pd.DataFrame({
        "Area": [area],
        "Bedrooms": [bedrooms],
        "Bathrooms": [bathrooms],
        "Floors": [floors],
        "YearBuilt": [year_built],
        "Location": [location],
        "Condition": [condition],
        "Garage": [garage],
        "HouseAge": [house_age]
    })

    prediction = model.predict(input_data)[0]
    return f"Estimated House Price: Rs. {prediction:,.0f}"

demo = gr.Interface(
    fn=predict_price,
    inputs=[
        gr.Number(label="Area"),
        gr.Number(label="Bedrooms"),
        gr.Number(label="Bathrooms"),
        gr.Number(label="Floors"),
        gr.Number(label="Year Built"),
        gr.Textbox(label="Location"),
        gr.Textbox(label="Condition"),
        gr.Textbox(label="Garage")
    ],
    outputs=gr.Textbox(label="Predicted Price"),
    title="🏠 Real Estate Price Prediction",
    description="Enter house details to predict the estimated price."
)

if __name__ == "__main__":
    demo.launch()
