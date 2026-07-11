import os, sys
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.data_validation import DataValidation
from networksecurity.components.data_transformation import DataTransformation
from networksecurity.components.model_trainer import ModelTrainer
from networksecurity.entity.config_entity import (
    TrainingPiplineConfig,
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
)
from networksecurity.constants.training_pipline import TRAINING_BUCKET_NAME
from networksecurity.cloud.s3_syncer import S3Sync


# Main orchestrator class that coordinates all pipeline stages for model training
class TrainingPipeline:
    def __init__(self):
        """Initialize training pipeline configuration."""
        try:
            logging.info("Initializing TrainingPipeline with configuration")
            self.training_pipeline_config = TrainingPiplineConfig()
            logging.info(
                f"Training pipeline config created with artifact dir: {self.training_pipeline_config.artifact_dir}"
            )
            self.s3_sync = S3Sync()
        except Exception as e:
            logging.error(f"Error initializing TrainingPipeline: {str(e)}")
            raise NetworkSecurityException(e, sys)

    def start_data_ingestion(self):
        """Load data from MongoDB, create train/test splits, and export to CSV."""
        try:
            logging.info("STAGE 1: Starting Data Ingestion")
            # Create data ingestion configuration with paths
            self.data_ingestion_config = DataIngestionConfig(
                training_pipeline_config=self.training_pipeline_config
            )
            logging.info(f"Data ingestion config created")

            # Initialize and execute data ingestion component
            self.data_ingestion = DataIngestion(
                data_ingestion_config=self.data_ingestion_config
            )
            logging.info("Executing data ingestion process")
            self.data_ingestion_artifact = self.data_ingestion.initiate_data_ingestion()
            logging.info(
                f"Data ingestion completed - Train: {self.data_ingestion_artifact.train_file_path}"
            )

        except Exception as e:
            logging.error(f"Error in data ingestion stage: {str(e)}")
            raise NetworkSecurityException(e, sys)

    def start_data_validation(self):
        """Validate ingested data against schema and detect data drift."""
        try:
            logging.info("STAGE 2: Starting Data Validation")
            # Create data validation configuration with valid/invalid directories
            self.data_validation_config = DataValidationConfig(
                training_pipeline_config=self.training_pipeline_config
            )
            logging.info(f"Data validation config created")

            # Initialize and execute data validation component
            self.data_validation = DataValidation(
                data_ingestion_artifact=self.data_ingestion_artifact,
                data_validation_config=self.data_validation_config,
            )
            logging.info("Executing data validation process")
            self.data_validation_artifact = (
                self.data_validation.initiate_data_validation()
            )
            logging.info(
                f"Data validation completed - Valid data split: {self.data_validation_artifact.validation_status}"
            )

        except Exception as e:
            logging.error(f"Error in data validation stage: {str(e)}")
            raise NetworkSecurityException(e, sys)

    def start_data_transformation(self):
        """Apply preprocessing and feature scaling to validated data and convert to numpy arrays."""
        try:
            logging.info("STAGE 3: Starting Data Transformation")
            # Create data transformation configuration with output paths
            self.data_transformation_config = DataTransformationConfig(
                training_pipeline_config=self.training_pipeline_config
            )
            logging.info(f"Data transformation config created")

            # Initialize and execute data transformation component
            self.data_transformation = DataTransformation(
                data_validation_artifact=self.data_validation_artifact,
                data_transformation_config=self.data_transformation_config,
            )
            logging.info("Executing data transformation process")
            self.data_transformation_artifact = (
                self.data_transformation.initiate_data_transformation()
            )
            logging.info(
                f"Data transformation completed - Transformed arrays created at {self.data_transformation_artifact.transformed_train_file_path}"
            )

        except Exception as e:
            logging.error(f"Error in data transformation stage: {str(e)}")
            raise NetworkSecurityException(e, sys)

    def start_model_trainer(self):
        """Train multiple classification models and select the best one based on F1 score."""
        try:
            logging.info("STAGE 4: Starting Model Training")
            # Create model trainer configuration with expected performance thresholds
            self.model_trainer_config = ModelTrainerConfig(
                training_pipeline_config=self.training_pipeline_config
            )
            logging.info(f"Model trainer config created")

            # Initialize and execute model trainer component
            self.model_trainer = ModelTrainer(
                data_transformation_artifact=self.data_transformation_artifact,
                model_trainer_config=self.model_trainer_config,
            )
            logging.info("Executing model training process")
            self.model_trainer_artifact = self.model_trainer.initiate_model_trainer()
            logging.info(
                f"Model training completed - Model saved at {self.model_trainer_artifact.trained_model_file_path}"
            )
        except Exception as e:
            logging.error(f"Error in model training stage: {str(e)}")
            raise NetworkSecurityException(e, sys)

    # Function to push artifact folder to AWS S3 bucket
    def sync_artifact_dir_to_s3(self):
        """Upload generated artifacts from local directory to S3 bucket."""
        try:
            logging.info(f"Starting artifact sync to S3 bucket: {TRAINING_BUCKET_NAME}")
            # Construct S3 bucket URL with timestamp for artifact organization
            aws_bucket_url = f"s3://{TRAINING_BUCKET_NAME}/artifact/{self.training_pipeline_config.timestamp}"
            logging.info(f"Syncing artifacts to S3 path: {aws_bucket_url}")
            # Sync local artifact directory to S3
            self.s3_sync.sync_folder_to_s3(
                folder=self.training_pipeline_config.artifact_dir,
                aws_bucker_url=aws_bucket_url,
            )
            logging.info("Artifact sync to S3 completed successfully")
        except Exception as e:
            logging.error(f"Error syncing artifacts to S3: {str(e)}")
            raise NetworkSecurityException(e, sys)

    # Function to push model folder to AWS S3 bucket
    def sync_model_dir_to_s3(self):
        """Upload trained model from local directory to S3 bucket."""
        try:
            logging.info(f"Starting model sync to S3 bucket: {TRAINING_BUCKET_NAME}")
            # Construct S3 bucket URL with timestamp for model organization
            aws_bucket_url = f"s3://{TRAINING_BUCKET_NAME}/final_model/{self.training_pipeline_config.timestamp}"
            logging.info(f"Syncing model to S3 path: {aws_bucket_url}")
            # Sync local model directory to S3
            self.s3_sync.sync_folder_to_s3(
                folder=self.training_pipeline_config.model_dir,
                aws_bucker_url=aws_bucket_url,
            )
            logging.info("Model sync to S3 completed successfully")
        except Exception as e:
            logging.error(f"Error syncing model to S3: {str(e)}")
            raise NetworkSecurityException(e, sys)

    def run_pipeline(self):
        """Execute all pipeline stages sequentially: ingestion → validation → transformation → training."""
        try:
            logging.info("Starting complete training pipeline execution")

            # Execute data ingestion stage
            self.start_data_ingestion()
            # Execute data validation stage
            self.start_data_validation()
            # Execute data transformation stage
            self.start_data_transformation()
            # Execute model training stage
            self.start_model_trainer()

            logging.info("Training pipeline execution completed successfully")

        except Exception as e:
            logging.error(f"Error in pipeline execution: {str(e)}")
            raise NetworkSecurityException(e, sys)
