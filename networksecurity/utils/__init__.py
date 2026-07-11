import yaml, os, sys, dill, pickle
import numpy as np
import pandas as pd
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.entity.artifact_entity import ClassificationMetricsArtifact
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from networksecurity.constants.training_pipline import SAVE_MODEL_DIR, MODEL_FILE_NAME
from sklearn.model_selection import GridSearchCV


# Utility function to read a YAML file and return its contents as a dictionary.
def read_yaml_file(file_path: str) -> dict:
    try:
        logging.info(f"Reading YAML file from: {file_path}")
        with open(file_path, "r") as file:
            return yaml.safe_load(file)

    except Exception as e:
        logging.error(f"Failed to read yaml file {file_path}: {str(e)}")
        raise NetworkSecurityException(e, sys)


# Utility function to write a dictionary to a YAML file.
def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    try:
        logging.info(f"Writing YAML file to: {file_path}")
        if replace:
            if os.path.exists(file_path):
                logging.debug(f"Replacing existing file: {file_path}")
                os.remove(file_path)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, "w") as file:
            yaml.dump(content, file)
        logging.debug(f"YAML write complete: {file_path}")

    except Exception as e:
        logging.error(f"Failed to write yaml file {file_path}: {str(e)}")
        raise NetworkSecurityException(e, sys)


# Utility function to read a CSV file and return its contents as a pandas DataFrame.
def read_csv_file(file_path: str) -> pd.DataFrame:
    try:
        logging.info(f"Reading CSV file from: {file_path}")
        df = pd.read_csv(file_path)
        logging.debug(f"Read CSV shape: {df.shape} for file: {file_path}")

        return df
    except Exception as e:
        logging.error(f"Failed to read csv file {file_path}: {str(e)}")
        raise NetworkSecurityException(e, sys)


# Utility function to write numpy array data to a file.
def save_numpy_array_data(file_path: str, array: np.ndarray) -> None:
    try:
        logging.info(f"Saving numpy array to: {file_path}")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file:
            np.save(file, array)
        logging.debug(f"Saved numpy array shape: {getattr(array, 'shape', 'unknown')}")

    except Exception as e:
        logging.error(f"Failed to save numpy array to {file_path}: {str(e)}")
        raise NetworkSecurityException(e, sys)


# Utility function to save object using pickle.
def save_object(file_path: str, obj: object) -> None:
    try:
        logging.info(f"Saving object to: {file_path}")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file:
            pickle.dump(obj, file)
        logging.debug("Object saved successfully")

    except Exception as e:
        logging.error(f"Failed to save object to {file_path}: {str(e)}")
        raise NetworkSecurityException(e, sys)


# Utility function to load object using pickle.
def load_object(file_path: str) -> object:
    try:
        # check if file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file {file_path} does not exist.")

        # load the object
        logging.info(f"Loading object from: {file_path}")
        with open(file_path, "rb") as file:
            obj = pickle.load(file)
        logging.debug("Object loaded successfully")

        return obj

    except Exception as e:
        logging.error(f"Failed to load object from {file_path}: {str(e)}")
        raise NetworkSecurityException(e, sys)


# Utility function to load numpy array data from a file.
def load_numpy_array(file_path: str) -> np.ndarray:
    try:
        # check if file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file {file_path} does not exist.")

        # load the numpy array
        logging.info(f"Loading numpy array from: {file_path}")
        with open(file_path, "rb") as file:
            array = np.load(file)
        logging.debug(f"Loaded numpy array shape: {getattr(array, 'shape', 'unknown')}")

        return array

    except Exception as e:
        logging.error(f"Failed to load numpy array from {file_path}: {str(e)}")
        raise NetworkSecurityException(e, sys)


# Utility function to get the performance of the model
def get_classification_metrics_score(y_true, y_pred) -> ClassificationMetricsArtifact:
    """Calculate classification metrics including accuracy, F1, precision, and recall scores."""
    try:
        # Calculate individual performance metrics
        model_accuracy = accuracy_score(y_true, y_pred)
        model_f1_score = f1_score(y_true, y_pred)
        model_precision_score = precision_score(y_true, y_pred)
        model_recall_score = recall_score(y_true, y_pred)

        # Create metrics artifact with all computed scores
        classification_metrics_score = ClassificationMetricsArtifact(
            accuracy=float(model_accuracy),
            f1_score=float(model_f1_score),
            precision_score=float(model_precision_score),
            recall_score=float(model_recall_score),
        )
        logging.info(
            f"Classification metrics computed - Accuracy: {model_accuracy:.4f}, F1: {model_f1_score:.4f}"
        )
        return classification_metrics_score
    except Exception as e:
        logging.error(f"Error computing classification metrics: {str(e)}")
        raise NetworkSecurityException(e, sys)


class NetworkModel:
    def __init__(self, preprocessor, model) -> None:
        """Initialize network model with preprocessor and model components."""
        try:
            self.preprocessor = preprocessor
            self.model = model
            logging.info(
                "NetworkModel initialized successfully with preprocessor and model"
            )
        except Exception as e:
            logging.error(f"Error initializing NetworkModel: {str(e)}")
            raise NetworkSecurityException(e, sys)

    def predict(self, X):
        """Transform input features and generate predictions using the model."""
        try:
            # Transform input features using the preprocessor
            X_transformed = self.preprocessor.transform(X)
            # Generate predictions using the trained model
            y_hat = self.model.predict(X_transformed)
            logging.debug(f"Predictions generated for {len(X)} samples")
            return y_hat
        except Exception as e:
            logging.error(f"Error during prediction: {str(e)}")
            raise NetworkSecurityException(e, sys)


# Utility function to evaluate models


def evaluate_models(X_train, X_test, y_train, y_test, models, params) -> dict:
    """Evaluate multiple models with GridSearchCV for hyperparameter tuning and compute F1 scores."""
    try:
        # Initialize report dictionary to store results for each model
        report = {}

        # Iterate through each model and its corresponding parameter grid
        for model_name, model in models.items():
            logging.info(f"Starting evaluation for model: {model_name}")
            param_grid = params[model_name]

            # Perform GridSearchCV with 3-fold cross-validation for hyperparameter tuning
            gs = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=3,
                n_jobs=-1,
            )
            # Fit GridSearchCV to find best parameters
            gs.fit(X_train, y_train)
            logging.debug(
                f"GridSearchCV completed for {model_name} with best params: {gs.best_params_}"
            )

            # Apply best parameters to model and retrain
            model.set_params(**gs.best_params_)
            model.fit(X_train, y_train)

            # Generate predictions on test set
            y_test_pred = model.predict(X_test)

            # Compute weighted F1 score for multi-class classification
            f1 = f1_score(y_test, y_test_pred, average="weighted")
            logging.info(f"{model_name} - F1 Score: {f1:.4f}")

            # Store best parameters and F1 score in report
            report[model_name] = {"best_params": gs.best_params_, "f1_score": f1}

        return report

    except Exception as e:
        logging.error(f"Error during model evaluation: {str(e)}")
        raise NetworkSecurityException(e, sys)
