import os, sys, mlflow
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging

from networksecurity.entity.config_entity import ModelTrainerConfig
from networksecurity.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact,
)

from networksecurity.utils import (
    load_object,
    save_object,
    load_numpy_array,
    get_classification_metrics_score,
    NetworkModel,
    evaluate_models,
)

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from networksecurity.constants.training_pipline import MODEL_PARAMS
import dagshub


class ModelTrainer:
    def __init__(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_config: ModelTrainerConfig,
    ):
        try:
            self.data_transformation_artifact = data_transformation_artifact
            self.model_trainer_config = model_trainer_config
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    # ! tracking the experiment of mlfow with dagshub
    def track_model(self, model_file_path, classification_metrics):
        dagshub.init(repo_owner="jpviradiya", repo_name="NetworkSecurity", mlflow=True)

        with mlflow.start_run():
            accuracy = classification_metrics.accuracy
            f1_score = classification_metrics.f1_score
            precision_score = classification_metrics.precision_score
            recall_score = classification_metrics.recall_score

            # logging metrices into mlflow
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_score", f1_score)
            mlflow.log_metric("precision_score", precision_score)
            mlflow.log_metric("recall_score", recall_score)

            # logging model into mlflow
            mlflow.log_artifact(model_file_path, artifact_path="model")

    # ! model training
    def train_model(self, X_train, X_test, y_train, y_test) -> ModelTrainerArtifact:
        """Train multiple models, perform hyperparameter tuning, and return the best model artifact."""
        try:
            logging.info("Starting model training with multiple classifiers")
            # Initialize dictionary of classification models for comparison
            models = {
                "LogisticRegression": LogisticRegression(),
                "KNeighborsClassifier": KNeighborsClassifier(),
                "DecisionTreeClassifier": DecisionTreeClassifier(),
                "AdaBoostClassifier": AdaBoostClassifier(),
                "GradientBoostingClassifier": GradientBoostingClassifier(),
                "RandomForestClassifier": RandomForestClassifier(),
            }
            # Get hyperparameter grids for each model from constants
            params = MODEL_PARAMS

            # Perform model evaluation with GridSearchCV to find best model
            logging.info(
                "Evaluating models with GridSearchCV for hyperparameter tuning"
            )
            model_report: dict = evaluate_models(
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                models=models,
                params=params,
            )

            # Extract best model name based on highest F1 score
            logging.info("Selecting best model based on F1 score")
            best_model_name = max(
                model_report, key=lambda m: model_report[m]["f1_score"]
            )
            best_model = models[best_model_name]
            best_params = model_report[best_model_name]["best_params"]
            logging.info(
                f"Best model selected: {best_model_name} with F1 score: {model_report[best_model_name]['f1_score']:.4f}"
            )

            # Apply best hyperparameters and retrain model on complete training data
            best_model.set_params(**best_params)
            best_model.fit(X_train, y_train)
            logging.debug(f"Best model retrained with optimal parameters")

            # Generate predictions on training and test data
            logging.info("Generating predictions on training and test datasets")
            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)

            # Compute classification metrics for both train and test sets
            logging.info("Computing classification metrics")
            classification_train_score = get_classification_metrics_score(
                y_true=y_train, y_pred=y_train_pred
            )
            classification_test_score = get_classification_metrics_score(
                y_true=y_test, y_pred=y_test_pred
            )

            # Load preprocessor object for user input prediction
            logging.info("Loading preprocessor object for prediction pipeline")
            preprocessor = load_object(
                self.data_transformation_artifact.transformed_object_file_path
            )

            # Create network model object combining preprocessor and trained model
            logging.info(
                "Creating NetworkModel object with preprocessor and trained model"
            )
            network_model_obj = NetworkModel(
                preprocessor=preprocessor, model=best_model
            )

            # Create trained model directory if it doesn't exist
            trained_model_dir_path = os.path.dirname(
                self.model_trainer_config.trained_model_file_path
            )
            os.makedirs(trained_model_dir_path, exist_ok=True)
            logging.debug(f"Created trained model directory: {trained_model_dir_path}")

            # Save trained network model to file
            logging.info(
                f"Saving trained model to {self.model_trainer_config.trained_model_file_path}"
            )
            save_object(
                self.model_trainer_config.trained_model_file_path, network_model_obj
            )

            # saving network object which contains both best model and preprocessor
            save_object("final_model\\model.pkl", network_model_obj)

            # Track the experiment with mlflow
            self.track_model("final_model\\model.pkl", classification_train_score)
            self.track_model("final_model\\model.pkl", classification_test_score)

            # Create and return model trainer artifact with paths and metrics
            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                train_metrics_artifact=classification_train_score,
                test_metrics_artifact=classification_test_score,
            )
            logging.info("Model training completed successfully")
            return model_trainer_artifact

        except Exception as e:
            logging.error(f"Error during model training: {str(e)}")
            raise NetworkSecurityException(e, sys)

    # ! Model training initiate
    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        """Load transformed data arrays, split into features and labels, and initiate model training."""
        try:
            logging.info("Initiating model trainer process")
            # Get paths to transformed train and test numpy arrays
            train_file_path = (
                self.data_transformation_artifact.transformed_train_file_path
            )
            test_file_path = (
                self.data_transformation_artifact.transformed_test_file_path
            )
            logging.info(
                f"Loading transformed data from {train_file_path} and {test_file_path}"
            )

            # Load transformed numpy arrays containing features and labels
            train_array = load_numpy_array(train_file_path)
            test_array = load_numpy_array(test_file_path)

            # Split arrays into features (all columns except last) and labels (last column)
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1],
            )
            logging.info(
                f"Data split - X_train shape: {X_train.shape}, y_train shape: {y_train.shape}"
            )

            # Start model training with prepared datasets
            logging.info("Starting model training with prepared datasets")
            model_trainer_artifact = self.train_model(X_train, X_test, y_train, y_test)
            return model_trainer_artifact

        except Exception as e:
            logging.error(f"Error initiating model trainer: {str(e)}")
            raise NetworkSecurityException(e, sys)
