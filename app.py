from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Initialize the FastAPI app
app = FastAPI(title="Wine Quality Prediction API")

# Load the trained model
# Using a relative path so it works locally and inside Docker
model = joblib.load("model/model.pkl")

# Define the expected input schema based on the Wine Quality dataset
class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float

# Create the prediction endpoint
@app.post("/predict")
def predict_quality(wine: WineFeatures):
    # Convert the incoming JSON data into a pandas DataFrame
    input_data = pd.DataFrame([wine.model_dump()])
    
    # Rename the columns to match the original training dataset
    input_data.columns = input_data.columns.str.replace('_', ' ')
    
    # Generate the prediction and round it to the nearest integer
    prediction = round(float(model.predict(input_data)[0]))
    
    # Return the result in the EXACT format required by Lab 4
    return {
        "name": "Aarjav Kiledar",
        "roll_no": "2022BCS0199",
        "wine_quality": prediction
    }