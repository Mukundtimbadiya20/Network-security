import os, sys
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.entity.config_entity import DataTransformationConfig
from networksecurity.utils import save_numpy_array_data, save_object, read_csv_file
from networksecurity.entity.artifact_entity import (
    DataTransformationArtifact,
    DataValidationArtifact,
)
from networksecurity.constants.training_pipline import (
    TARGET_COLUMN,
    DATA_TRANSFORMATION_IMPUTER_PARAMS,
)


class DataTransformation:
    def __init__(
        self,
        data_transformation_config: DataTransformationConfig,
        data_validation_artifact: DataValidationArtifact,
    ):
        try:
            self.data_transformation_config = data_transformation_config
            self.data_validation_artifact = data_validation_artifact

        except Exception as e:
            raise NetworkSecurityException(e, sys)

    # pipeline to transform the data and fill NaN values
    def get_data_transformer_object(self):
        """Create and return a preprocessing pipeline containing a KNN imputer.

        Returns:
            sklearn.pipeline.Pipeline: pipeline that imputes missing values.
        """
        try:
            logging.info("Creating data transformer object (KNNImputer)")
            imputer = KNNImputer(**DATA_TRANSFORMATION_IMPUTER_PARAMS)
            preprocessor = Pipeline(steps=[("imputer", imputer)])
            logging.debug(f"Imputer params: {DATA_TRANSFORMATION_IMPUTER_PARAMS}")
            return preprocessor
        except Exception as e:
            logging.error(f"Error while creating data transformer object: {str(e)}")
            raise NetworkSecurityException(e, sys)

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        """Run data transformation: read validated CSVs, apply preprocessing, and save outputs.

        Returns:
            DataTransformationArtifact: paths to transformed arrays and preprocessor object.
        """
        try:
            logging.info("Starting Data Transformation")

            # Read validated data
            logging.info("Reading validated train and test CSV files")
            train_df = read_csv_file(
                self.data_validation_artifact.valid_train_file_path
            )
            test_df = read_csv_file(self.data_validation_artifact.valid_test_file_path)
            logging.info(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")

            # Separate features and target for train data
            input_feature_train_df = train_df.drop(columns=[TARGET_COLUMN], axis=1)
            target_feature_train_df = train_df[TARGET_COLUMN]
            # Replace target label -1 with 0 for binary encoding
            target_feature_train_df = target_feature_train_df.replace(-1, 0)

            # Separate features and target for test data
            input_feature_test_df = test_df.drop(columns=[TARGET_COLUMN], axis=1)
            target_feature_test_df = test_df[TARGET_COLUMN]
            target_feature_test_df = target_feature_test_df.replace(-1, 0)

            # Get the data transformer object
            preprocessor = self.get_data_transformer_object()

            # Fit and transform the training data; transform the test data
            logging.info(
                "Fitting preprocessor on training features and transforming both train and test"
            )
            transformed_input_train_feature = preprocessor.fit_transform(
                input_feature_train_df
            )
            transformed_input_test_feature = preprocessor.transform(
                input_feature_test_df
            )

            # Combine transformed features with target variable
            train_array = np.c_[
                transformed_input_train_feature, np.array(target_feature_train_df)
            ]
            test_array = np.c_[
                transformed_input_test_feature, np.array(target_feature_test_df)
            ]

            # Save the transformed data arrays
            logging.info(
                f"Saving transformed train array to: {self.data_transformation_config.transformed_train_file_path}"
            )
            save_numpy_array_data(
                self.data_transformation_config.transformed_train_file_path,
                array=train_array,
            )
            logging.info(
                f"Saving transformed test array to: {self.data_transformation_config.transformed_test_file_path}"
            )
            save_numpy_array_data(
                self.data_transformation_config.transformed_test_file_path,
                array=test_array,
            )

            # Save the preprocessor object for future transforms
            logging.info(
                f"Saving preprocessing object to: {self.data_transformation_config.transformed_object_file_path}"
            )
            save_object(
                self.data_transformation_config.transformed_object_file_path,
                preprocessor,
            )

            # Prepare the data transformation artifact
            data_transformation_artifact = DataTransformationArtifact(
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_test_file_path=self.data_transformation_config.transformed_test_file_path,
                transformed_object_file_path=self.data_transformation_config.transformed_object_file_path,
            )

            logging.info("Data Transformation completed successfully")
            return data_transformation_artifact

        except Exception as e:
            logging.error(f"Error during data transformation: {str(e)}")
            raise NetworkSecurityException(e, sys)
