from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import featureExtraction

MODEL_PATH = Path(__file__).resolve().parent / "RandomForestModel.sav"

# Load the model from the existing project folder
with open(MODEL_PATH, "rb") as model_file:
    RFmodel = pickle.load(model_file)

app = FastAPI()

# Define request body model
class URLRequest(BaseModel):
    url: str

# API endpoint for URL prediction
@app.post("/predict")
async def predict(request: URLRequest):
    url = request.url
    print(f"Received URL: {url}")
    
    # Feature extraction
    data = featureExtraction.getAttributess(url)
    
    # Prediction
    predicted_value = RFmodel.predict(data)
    
    # return response
    if predicted_value == 0:
        return {"prediction": "Legitimate"}
    else:
        return {"prediction": "Phishing"}
