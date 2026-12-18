import os, sys, certifi, pymongo, pandas as pd
from dotenv import load_dotenv
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.pipeline.training_pipeline import TrainingPipeline
from networksecurity.utils import load_object

from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import FileResponse, Response
from uvicorn import run as app_run

# Load environment variables from .env file
load_dotenv()
# Get MongoDB connection URL from environment
ca = certifi.where()
mongodb_url = os.getenv("DATABASE_URI")

try:
    # Initialize MongoDB client with SSL certificate verification
    logging.info("Initializing MongoDB client connection")
    client = pymongo.MongoClient(mongodb_url, tlsCAFile=ca)
except Exception as e:
    logging.error(f"Failed to initialize MongoDB client: {str(e)}")
    raise NetworkSecurityException(e, sys)

# Initialize FastAPI application
logging.info("Initializing FastAPI application")
app = FastAPI()
# Allow requests from all origins for CORS
origin = ["*"]

# Add CORS middleware to handle cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=origin,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Jinja2 templates for HTML responses
logging.info("Setting up Jinja2 templates from ./templates directory")
templates = Jinja2Templates(directory="./templates")


# Root endpoint that redirects to FastAPI documentation
@app.get("/", tags=["auth"])
async def index(request: Request):
    """Render the CSV prediction page."""
    logging.info("Root endpoint accessed, rendering prediction page")
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )


@app.get("/sample.csv", include_in_schema=False)
async def sample_csv():
    """Download the bundled CSV used as a prediction example."""
    sample_path = os.path.join("prediction", "test.csv")
    if not os.path.isfile(sample_path):
        raise FileNotFoundError(f"Sample CSV not found: {sample_path}")
    return FileResponse(
        path=sample_path,
        media_type="text/csv",
        filename="test.csv",
    )


# Endpoint to trigger the training pipeline
@app.get("/train")
async def train_route():
    """Execute the complete machine learning training pipeline."""
    try:
        logging.info("Training endpoint called, initiating training pipeline")
        # Initialize and run the complete training pipeline
        training_pipeline = TrainingPipeline()
        training_pipeline.run_pipeline()
        logging.info("Training pipeline completed successfully")
        return Response("Training is successfully completed.")

    except Exception as e:
        logging.error(f"Error during training pipeline execution: {str(e)}")
        raise NetworkSecurityException(e, sys)


# Endpoint to make predictions on uploaded CSV file
@app.post("/predict")
async def predict_route(request: Request, file: UploadFile):
    """Accept CSV file, load trained model, generate predictions, and return results in HTML table."""
    try:
        logging.info(f"Prediction endpoint called with file: {file.filename}")
        # Read uploaded CSV file into pandas DataFrame
        df = pd.read_csv(file.file)
        logging.info(f"CSV file loaded successfully with shape: {df.shape}")
        
        # Load pre-trained network model from file
        logging.info("Loading trained model from final_model\\model.pkl")
        network_model = load_object("final_model\\model.pkl")

        # Generate predictions using the trained model
        logging.info("Generating predictions on input data")
        y_pred = network_model.predict(df)  # type: ignore
        logging.info(f"Predictions generated: {len(y_pred)} records processed")

        # Add predictions as new column to DataFrame
        df["Predicted_Column"] = y_pred
        logging.info("Predictions added to DataFrame")
        
        # Save predictions to CSV file
        logging.info("Saving prediction results to prediction\\result.csv")
        df.to_csv("prediction\\result.csv")
        
        # Convert DataFrame to HTML table for display
        logging.info("Converting results to HTML table format")
        table_html = df.to_html(classes="table table-striped")
        logging.info("Returning HTML response with prediction results")
        return templates.TemplateResponse(
            request=request,
            name="table.html",
            context={"request": request, "table": table_html},
        )

    except Exception as e:
        logging.error(f"Error during prediction: {str(e)}")
        raise NetworkSecurityException(e, sys)


# Application entry point
if __name__ == "__main__":
    try:
        logging.info("Starting FastAPI application on localhost:8000")
        # Run FastAPI application with uvicorn server
        app_run(app=app, host="localhost", port=8000)
    except Exception as e:
        logging.error(f"Error starting application: {str(e)}")
        raise NetworkSecurityException(e, sys)
