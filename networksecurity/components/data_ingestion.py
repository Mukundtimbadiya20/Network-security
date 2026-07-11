import os
import sys
import numpy as np
import pandas as pd
from pymongo import MongoClient
from typing import List
from sklearn.model_selection import train_test_split
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.entity.config_entity import DataIngestionConfig
from networksecurity.entity.artifact_entity import DataIngestionArtifact

from dotenv import load_dotenv

load_dotenv()
DATABASE_URI = os.getenv("DATABASE_URI")


class DataIngestion:
    # ! Constructor with data ingestion configuration
    def __init__(self, data_ingestion_config: DataIngestionConfig):
        try:
            logging.info("Initializing DataIngestion class")
            if not data_ingestion_config:
                raise ValueError("data_ingestion_config cannot be None")
            self.data_ingestion_config = data_ingestion_config
            logging.info("DataIngestion initialized successfully")
        except Exception as e:
            logging.error(f"Error during DataIngestion initialization: {str(e)}")
            raise NetworkSecurityException(e, sys)

    # ! Read data from MongoDB and export as DataFrame
    def export_collection_as_dataframe(self):
        try:
            # Connect to MongoDB and fetch data
            database_name = self.data_ingestion_config.database_name
            collection_name = self.data_ingestion_config.collection_name
            
            if not database_name or not collection_name:
                raise ValueError("Database name and collection name must not be empty")
            
            logging.info(f"Connecting to MongoDB - Database: {database_name}, Collection: {collection_name}")
            self.mongo_client = MongoClient(DATABASE_URI)

            # Export collection data as a pandas DataFrame
            collection = self.mongo_client[database_name][collection_name]
            data = list(collection.find())
            
            if not data:
                logging.warning(f"No data found in collection: {collection_name}")

            # Convert to DataFrame and clean data
            dataframe = pd.DataFrame(data)
            logging.info(f"Rows and columns in dataframe: {dataframe.shape}")
            
            if dataframe is None or dataframe.empty:
                raise NetworkSecurityException(
                    "export_collection_as_df: Dataframe is empty.",
                    sys,
                )

            if "_id" in dataframe.columns:
                dataframe = dataframe.drop(columns=["_id"], axis=1)
                logging.info("Dropped _id column from dataframe")
            
            dataframe.replace({"na": np.nan}, inplace=True)
            logging.info(f"Successfully exported {len(dataframe)} records from MongoDB")

            return dataframe

        except Exception as e:
            logging.error(f"Error in export_collection_as_dataframe: {str(e)}")
            raise NetworkSecurityException(e, sys)
        finally:
            if hasattr(self, 'mongo_client'):
                self.mongo_client.close()
                logging.info("MongoDB connection closed")

    # ! Export DataFrame to feature store as CSV
    def export_data_to_feature_store(self, dataframe: pd.DataFrame):
        try:
            logging.info("Starting export_data_to_feature_store")
            
            if dataframe is None or dataframe.empty:
                raise NetworkSecurityException(
                    "export_data_to_feature_store: Dataframe is empty.", sys
                )
            
            logging.info(f"Dataframe shape: {dataframe.shape}")

            # Validate feature store path
            feature_store_path = self.data_ingestion_config.feature_store_file_path
            if not feature_store_path:
                raise ValueError("feature_store_file_path is not set")
            
            # Create feature store directory if it doesn't exist
            feature_store_dir = os.path.dirname(feature_store_path)
            if not feature_store_dir:
                raise ValueError("Invalid feature store directory path")
            
            os.makedirs(feature_store_dir, exist_ok=True)
            logging.info(f"Feature store directory created/verified: {feature_store_dir}")

            # Save DataFrame to CSV in feature store
            dataframe.to_csv(feature_store_path, index=False)
            logging.info(f"DataFrame successfully exported to: {feature_store_path}")

            return dataframe

        except Exception as e:
            logging.error(f"Error in export_data_to_feature_store: {str(e)}")
            raise NetworkSecurityException(e, sys)

    # ! Split data into training and testing sets
    def split_data_as_train_test(self, dataframe: pd.DataFrame):
        try:
            logging.info("Starting split_data_as_train_test")
            logging.info(f"Shape of dataframe before split: {dataframe.shape}")
            
            if dataframe is None or dataframe.empty:
                raise NetworkSecurityException(
                    "split_data_as_train_test: No data available for train-test split. Dataframe is empty.",
                    sys,
                )
            
            # Validate train-test split ratio
            split_ratio = self.data_ingestion_config.train_test_split_ratio
            if not (0 < split_ratio < 1):
                raise ValueError(f"train_test_split_ratio must be between 0 and 1, got {split_ratio}")
            logging.info(f"Train-test split ratio: {split_ratio}")

            train_set, test_set = train_test_split(
                dataframe,
                test_size=split_ratio,
                random_state=42,
                shuffle=True,
            )
            logging.info("Successfully split the data into train and test sets.")
            logging.info(f"Training set shape: {train_set.shape}, Testing set shape: {test_set.shape}")

            logging.info("Saving training and testing sets to respective file paths.")

            # Save training set
            train_file_path = self.data_ingestion_config.training_file_path
            if not train_file_path:
                raise ValueError("training_file_path is not set")
            os.makedirs(os.path.dirname(train_file_path), exist_ok=True)
            train_set.to_csv(train_file_path, index=False, header=True)
            logging.info(f"Training set saved to: {train_file_path}")

            # Save testing set
            test_file_path = self.data_ingestion_config.testing_file_path
            if not test_file_path:
                raise ValueError("testing_file_path is not set")
            os.makedirs(os.path.dirname(test_file_path), exist_ok=True)
            test_set.to_csv(test_file_path, index=False, header=True)
            logging.info(f"Testing set saved to: {test_file_path}")

            logging.info("Training and testing sets saved successfully.")

        except Exception as e:
            logging.error(f"Error in split_data_as_train_test: {str(e)}")
            raise NetworkSecurityException(e, sys)

    # ! Main method to initiate data ingestion process
    def initiate_data_ingestion(self):
        try:
            logging.info("Starting initiate_data_ingestion process")
            
            # call the method to get the data
            logging.info("Step 1: Exporting collection as dataframe from MongoDB")
            dataframe = self.export_collection_as_dataframe()

            # why: to save the data in feature store locally
            logging.info("Step 2: Exporting dataframe to feature store as CSV")
            dataframe = self.export_data_to_feature_store(dataframe)

            # split the data into train and test set
            logging.info("Step 3: Splitting data into training and testing sets")
            self.split_data_as_train_test(dataframe)

            # prepare the artifact
            logging.info("Step 4: Preparing data ingestion artifact")
            data_ingestion_artifact = DataIngestionArtifact(
                train_file_path=self.data_ingestion_config.training_file_path,
                test_file_path=self.data_ingestion_config.testing_file_path,
            )
            logging.info("Data ingestion completed successfully")
            logging.info(f"Artifact - Train path: {data_ingestion_artifact.train_file_path}")
            logging.info(f"Artifact - Test path: {data_ingestion_artifact.test_file_path}")

            # return the artifact
            return data_ingestion_artifact

        except Exception as e:
            logging.error(f"Error in initiate_data_ingestion: {str(e)}")
            raise NetworkSecurityException(e, sys)
