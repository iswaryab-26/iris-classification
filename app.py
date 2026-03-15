from fastapi import FastAPI, HTTPException, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import logging
import os

app = FastAPI(title="Iris Classification API")

# Templates folder
templates = Jinja2Templates(directory="templates")

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load trained model
model = None
try:
    model_path = "model.joblib"
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        logger.info("Model loaded successfully")
    else:
        logger.warning("model.joblib not found. Run train.py first.")
except Exception as e:
    logger.error(f"Model loading error: {e}")


# Input schema for API
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


# Homepage
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction_text": None,
            "status": "Ready" if model else "Model Missing"
        },
    )


# Prediction from HTML form
@app.post("/", response_class=HTMLResponse)
async def predict_form(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...),
):
    if model is None:
        return templates.TemplateResponse(
            "index.html",
            {"request": request, "prediction_text": "Model not loaded"}
        )

    try:
        data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

        columns = [
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)",
        ]

        df = pd.DataFrame(data, columns=columns)

        prediction = model.predict(df)

        classes = ["setosa", "versicolor", "virginica"]
        result = classes[int(prediction[0])]

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction_text": f"Predicted Flower: {result.capitalize()}",
            },
        )

    except Exception as e:
        logger.error(e)
        return templates.TemplateResponse(
            "index.html",
            {"request": request, "prediction_text": f"Error: {str(e)}"},
        )


# API endpoint
@app.post("/predict")
def predict_api(features: IrisFeatures):

    if model is None:
        raise HTTPException(status_code=503, detail="Model not initialized. Run train.py first.")

    data = np.array(
        [[
            features.sepal_length,
            features.sepal_width,
            features.petal_length,
            features.petal_width,
        ]]
    )

    columns = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]

    df = pd.DataFrame(data, columns=columns)

    prediction = model.predict(df)

    classes = ["setosa", "versicolor", "virginica"]

    return {
        "prediction": int(prediction[0]),
        "predicted_class": classes[int(prediction[0])]
    }