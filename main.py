import sys

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.entity.config_entity import (
    TrainingPiplineConfig,
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
)
from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.data_validation import DataValidation
from networksecurity.components.data_transformation import DataTransformation
from networksecurity.components.model_trainer import ModelTrainer


def main():
    try:

        logging.info("Starting Network Security Training Pipeline")

        # Initialize training pipeline configuration
        logging.info("\nInitializing Training Pipeline Configuration")
        training_pipeline_config = TrainingPiplineConfig()
        logging.info("Training Pipeline Configuration initialized successfully")

        #! ============ DATA INGESTION STAGE ============
        logging.info("STAGE 1: DATA INGESTION")
        logging.info("Initiating Data Ingestion pipeline")

        try:
            # Initialize data ingestion configuration
            logging.info("Creating Data Ingestion Configuration")
            data_ingestion_config = DataIngestionConfig(training_pipeline_config)
            logging.info(
                f"Data Ingestion Config created - Train path: {data_ingestion_config.training_file_path}"
            )

            # Execute data ingestion component
            logging.info("Executing Data Ingestion Component")
            data_ingestion = DataIngestion(data_ingestion_config)
            data_ingestion_artifact = data_ingestion.initiate_data_ingestion()

            logging.info("Data Ingestion completed successfully")
            logging.info(f"Data Ingestion Artifact: {data_ingestion_artifact}")
            print("\n✓ Data Ingestion Completed\n")

        except Exception as e:
            logging.error(f"Data Ingestion failed with error: {str(e)}")
            raise NetworkSecurityException(e, sys)

        #! ============ DATA VALIDATION STAGE ============
        logging.info("STAGE 2: DATA VALIDATION")
        logging.info("Initiating Data Validation pipeline")

        try:
            # Initialize data validation configuration
            logging.info("Creating Data Validation Configuration")
            data_validation_config = DataValidationConfig(training_pipeline_config)
            logging.info("Data Validation Config created successfully")

            # Execute data validation component
            logging.info("Executing Data Validation Component")
            data_validation = DataValidation(
                data_ingestion_artifact=data_ingestion_artifact,
                data_validation_config=data_validation_config,
            )
            data_validation_artifact = data_validation.initiate_data_validation()

            logging.info("Data Validation completed successfully")
            logging.info(
                f"Validation Status: {data_validation_artifact.validation_status}"
            )
            logging.info(f"Data Validation Artifact: {data_validation_artifact}")
            print("\n✓ Data Validation Completed\n")

        except Exception as e:
            logging.error(f"Data Validation failed with error: {str(e)}")
            raise NetworkSecurityException(e, sys)

        #! ============ DATA TRANSFORMATION STAGE ============
        logging.info("STAGE 3: DATA TRANSFORMATION")
        logging.info("Initiating Data Transformation pipeline")

        try:
            # Initialize data transformation configuration
            logging.info("Creating Data Transformation Configuration")
            data_transformation_config = DataTransformationConfig(
                training_pipeline_config
            )
            logging.info("Data Transformation Config created successfully")

            # Execute data transformation component
            logging.info("Executing Data Transformation Component")
            data_transformation = DataTransformation(
                data_validation_artifact=data_validation_artifact,
                data_transformation_config=data_transformation_config,
            )
            data_transformation_artifact = (
                data_transformation.initiate_data_transformation()
            )

            logging.info("Data Transformation completed successfully")
            logging.info(
                f"Data Transformation Artifact: {data_transformation_artifact}"
            )
            print("\n✓ Data Transformation Completed\n")

        except Exception as e:
            logging.error(f"Data Transformation failed with error: {str(e)}")
            raise NetworkSecurityException(e, sys)

        #! ============ MODEL TRAINING STAGE ============
        logging.info("STAGE 4: MODEL TRAINING")
        logging.info("Initiating Model Training pipeline")

        try:
            # Initialize model training configuration
            logging.info("Creating Model Training Configuration")
            model_training_config = ModelTrainerConfig(training_pipeline_config)
            logging.info("Model Training Config created successfully")

            # Execute Model Training component
            logging.info("Executing Model Training Component")
            model_trainer = ModelTrainer(
                data_transformation_artifact=data_transformation_artifact,
                model_trainer_config=model_training_config,
            )
            model_trainer_artifact = model_trainer.initiate_model_trainer()

            logging.info("Model Training completed successfully")
            logging.info(f"Model Training Artifact: {model_trainer_artifact}")
            print("\n✓ Model Training Completed\n")

        except Exception as e:
            logging.error(f"Model Training failed with error: {str(e)}")
            raise NetworkSecurityException(e, sys)

        #! ============ PIPELINE COMPLETION ============
        logging.info("NETWORK SECURITY TRAINING PIPELINE EXECUTION COMPLETED")
        logging.info("All stages executed successfully!")

    except Exception as e:
        logging.error(f"Pipeline execution failed: {str(e)}")
        raise NetworkSecurityException(e, sys)


if __name__ == "__main__":
    main()
