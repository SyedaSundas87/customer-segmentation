"""
main.py
--------
This is the FastAPI backend. It loads your trained model files
(scaler.pkl, kmeans_model.pkl, cluster_names.pkl) once when the
server starts, then exposes an endpoint your frontend can call to
get a customer's segment.

Run locally with:
    uvicorn main:app --reload

Then open http://127.0.0.1:8000/docs to test it in the browser.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import joblib
import os
import pandas as pd

# ---- Load the trained model files ----
# These .pkl files must sit in the same folder as this script
# (we'll copy them here during setup, see README).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
kmeans = joblib.load(os.path.join(BASE_DIR, "kmeans_model.pkl"))
cluster_names = joblib.load(os.path.join(BASE_DIR, "cluster_names.pkl"))

# ---- Set up the FastAPI app ----
app = FastAPI(
    title="Mall Customer Segmentation API",
    description="Predicts which customer segment a new customer belongs to, "
                 "based on annual income and spending score.",
    version="1.0.0",
)

# CORS lets your frontend (hosted on a different URL/domain) call this API
# from the browser. "*" allows any origin — fine for a portfolio project.
# For production you'd restrict this to your actual frontend's URL.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Define what a valid request looks like ----
class CustomerInput(BaseModel):
    annual_income: float = Field(..., ge=0, description="Annual income in thousands ($k)")
    spending_score: float = Field(..., ge=0, le=100, description="Spending score, 1-100")


# ---- Define what the response looks like ----
class PredictionOutput(BaseModel):
    cluster_id: int
    segment_name: str


@app.get("/")
def read_root():
    """Serve the frontend index.html page."""
    return FileResponse(os.path.join(BASE_DIR, "frontend", "index.html"))


@app.post("/predict", response_model=PredictionOutput)
def predict_segment(customer: CustomerInput):
    """
    Takes a new customer's income and spending score,
    scales it the same way the training data was scaled,
    then asks the trained KMeans model which cluster it's closest to.
    """
    try:
        # Scale the input using the SAME scaler fitted during training.
        # We wrap it in a DataFrame with the original column names so
        # scikit-learn doesn't warn about missing feature names.
        input_df = pd.DataFrame(
            [[customer.annual_income, customer.spending_score]],
            columns=["Annual Income (k$)", "Spending Score (1-100)"],
        )
        scaled_input = scaler.transform(input_df)

        # Ask the trained model which cluster this point belongs to
        cluster_id = int(kmeans.predict(scaled_input)[0])

        # Look up the human-readable name for that cluster
        segment_name = cluster_names.get(cluster_id, "Unknown Segment")

        return PredictionOutput(cluster_id=cluster_id, segment_name=segment_name)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
