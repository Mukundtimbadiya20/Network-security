import os
import sys
from datetime import datetime
from networksecurity.constants import training_pipline as tp
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging


# Configuration entity that initializes and manages training pipeline settings, including artifact directories and timestamped pipeline runs.
class TrainingPiplineConfig:
    def __init__(self, timestamp=datetime.now()):
        """Initialize pipeline config with timestamped artifact directory."""
        try:
            timestamp = timestamp.strftime("%d_%m_%Y__%H_%M_%S")
            self.pipeline_name = tp.PIPELINE_NAME
            self.artifact_name = tp.ARTIFACT_DIR

            # output of next line of code is artifacts/<timestamp>
            self.artifact_dir = os.path.join(self.artifact_name, timestamp)
            self.model_dir = "final_model"
            self.timestamp = timestamp
            logging.info(
                f"Training pipeline config initialized. Artifact dir: {self.artifact_dir}"
            )
        except Exception as e:
            logging.error(f"Error initializing TrainingPiplineConfig: {str(e)}")
            raise NetworkSecurityException(e, sys)


# Configuration entity for data ingestion settings, including file paths and database collection names.
class DataIngestionConfig:
    def __init__(self, training_pipeline_config: TrainingPiplineConfig):
        """Create data ingestion paths and settings based on pipeline artifact dir."""
        try:
            # output of next line  of code is artifacts/<timestamp>/data_ingestion
            self.data_ingestion_dir: str = os.path.join(
                training_pipeline_config.artifact_dir,
                tp.DATA_INGESTION_DIR_NAME,
            )

            # output of next line of code is artifacts/<timestamp>/data_ingestion/feature_store/phishingData.csv
            self.feature_store_file_path: str = os.path.join(
                self.data_ingestion_dir,
                tp.DATA_INGESTION_FEATURE_STORE_DIR,
                tp.FILE_NAME,
            )

            # output of next line of code is artifacts/<timestamp>/data_ingestion/ingested_data/train.csv
            self.training_file_path: str = os.path.join(
                self.data_ingestion_dir,
                tp.DATA_INGESTION_INGESTED_DIR,
                tp.TRAIN_FILE_NAME,
            )

            # output of next line of code is artifacts/<timestamp>/data_ingestion/ingested_data/test.csv
            self.testing_file_path: str = os.path.join(
                self.data_ingestion_dir,
                tp.DATA_INGESTION_INGESTED_DIR,
                tp.TEST_FILE_NAME,
            )

            #  output of next line of code is 0.2
            self.train_test_split_ratio: float = (
                tp.DATA_INGESTION_TRAIN_TEST_SPLIT_RATION
            )

            # output of next line of code is PhisingDataCollection
            self.collection_name: str = tp.DATA_INGESTION_COLLECTION_NAME

            # output of next line of code is NetworkSecurityDB
            self.database_name: str = tp.DATA_INGESTION_DATABASE_NAME

            logging.info(
                f"DataIngestionConfig created. feature_store: {self.feature_store_file_path}"
            )
        except Exception as e:
            logging.error(f"Error initializing DataIngestionConfig: {str(e)}")
            raise NetworkSecurityException(e, sys)


# Configuration entity for data validation settings, including directories and file paths for valid/invalid data and drift reports.
class DataValidationConfig:
    def __init__(self, training_pipeline_config: TrainingPiplineConfig):
        """Create data validation directories and file paths for valid/invalid data and drift report."""
        try:
            # output of next line of code is artifacts/<timestamp>/data_validation
            self.data_validation_dir: str = os.path.join(
                training_pipeline_config.artifact_dir, tp.DATA_VALIDATION_DIR_NAME
            )

            # output of next line of code is artifacts/<timestamp>/data_validation/valid_data
            self.valid_data_dir: str = os.path.join(
                self.data_validation_dir, tp.DATA_VALIDATION_VALID_DIR
            )

            # output of next line of code is artifacts/<timestamp>/data_validation/invalid_data
            self.invalid_data_dir: str = os.path.join(
                self.data_validation_dir, tp.DATA_VALIDATION_INVALID_DIR
            )

            # output of next line of code is artifacts/<timestamp>/data_validation/valid_data/train.csv
            self.valid_train_file_path: str = os.path.join(
                self.valid_data_dir, tp.TRAIN_FILE_NAME
            )

            # output of next line of code is artifacts/<timestamp>/data_validation/valid_data/test.csv
            self.valid_test_file_path: str = os.path.join(
                self.valid_data_dir, tp.TEST_FILE_NAME
            )

            # output of next line of code is artifacts/<timestamp>/data_validation/invalid_data/train.csv
            self.invalid_train_file_path: str = os.path.join(
                self.invalid_data_dir, tp.TRAIN_FILE_NAME
            )

            # output of next line of code is artifacts/<timestamp>/data_validation/invalid_data/test.csv
            self.invalid_test_file_path: str = os.path.join(
                self.invalid_data_dir, tp.TEST_FILE_NAME
            )

            # output of next line of code is artifacts/<timestamp>/data_validation/drift_report/report.yaml
            self.drift_report_file_path: str = os.path.join(
                self.data_validation_dir,
                tp.DATA_VALIDATION_DRIFT_REPORT_DIR,
                tp.DATA_VALIDATION_DRIFT_REPORT_FILE_NAME,
            )

            logging.info(
                f"DataValidationConfig created. Valid dir: {self.valid_data_dir}"
            )
        except Exception as e:
            logging.error(f"Error initializing DataValidationConfig: {str(e)}")
            raise NetworkSecurityException(e, sys)


# Configuration entity for data transformation settings, including paths for transformed data and preprocessing objects.
class DataTransformationConfig:
    def __init__(self, training_pipeline_config: TrainingPiplineConfig):
        """Set paths for transformed data and preprocessing object storage."""
        try:
            # output of next line of code is artifacts/<timestamp>/data_transformation
            self.data_transformation_dir: str = os.path.join(
                training_pipeline_config.artifact_dir,
                tp.DATA_TRANSFORMATION_DIR_NAME,
            )

            # output of next line of code is artifacts/<timestamp>/data_transformation/transformed_data/train.npy
            self.transformed_train_file_path: str = os.path.join(
                self.data_transformation_dir,
                tp.DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
                tp.TRAIN_FILE_NAME.replace("csv", "npy"),
            )

            # output of next line of code is artifacts/<timestamp>/data_transformation/transformed_data/test.npy
            self.transformed_test_file_path: str = os.path.join(
                self.data_transformation_dir,
                tp.DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
                tp.TEST_FILE_NAME.replace("csv", "npy"),
            )

            # output of next line of code is artifacts/<timestamp>/data_transformation/preprocessing_object/preprocessor.pkl
            self.transformed_object_file_path: str = os.path.join(
                self.data_transformation_dir,
                tp.DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR,
                tp.PREPROCESSING_OBJECT_FILE_NAME,
            )

            logging.info(
                f"DataTransformationConfig created. Transformed data dir: {self.data_transformation_dir}"
            )
        except Exception as e:
            logging.error(f"Error initializing DataTransformationConfig: {str(e)}")
            raise NetworkSecurityException(e, sys)


# Configuration entity for model trainer settings, including paths and performance thresholds.
class ModelTrainerConfig:
    def __init__(self, training_pipeline_config: TrainingPiplineConfig):
        """Initialize model trainer configuration with paths and performance metrics thresholds."""
        try:
            # output of next line of code is artifacts/<timestamp>/model_trainer
            self.model_trainer_dir: str = os.path.join(
                training_pipeline_config.artifact_dir, tp.MODEL_TRAINER_DIR_NAME
            )

            # output of next line of code is artifacts/<timestamp>/model_trainer/trained_model/model.pkl
            self.trained_model_file_path: str = os.path.join(
                self.model_trainer_dir,
                tp.MODEL_TRAINER_TRAINED_MODEL_DIR,
                tp.MODEL_TRAINER_TRAINED_MODEL_FILE_NAME,
            )

            # output of next line of code is 0.6
            self.expected_score: float = tp.MODEL_TRAINER_EXPECTED_SCORE

            # output of next line of code is 0.05
            self.overfitting_underfitting_threshold: float = (
                tp.MODEL_TRAINER_OVERFITTING_UNDERFITTING_THRESHOLD
            )
            logging.info(
                f"ModelTrainerConfig created. Trained model path: {self.trained_model_file_path}"
            )
        except Exception as e:
            logging.error(f"Error initializing ModelTrainerConfig: {str(e)}")
            raise NetworkSecurityException(e, sys)
