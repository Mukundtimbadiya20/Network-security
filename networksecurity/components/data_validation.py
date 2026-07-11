import os, sys
import pandas as pd
from scipy.stats import ks_2samp

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging

from networksecurity.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
)
from networksecurity.entity.config_entity import DataValidationConfig
from networksecurity.constants.training_pipline import SCHEMA_FILE_NAME
from networksecurity.utils import read_yaml_file, read_csv_file, write_yaml_file


class DataValidation:
    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig,
    ):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config
            self.schema_config = read_yaml_file(SCHEMA_FILE_NAME)
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def validate_no_of_columns(self, df: pd.DataFrame) -> bool:
        try:
            expected_no_of_columns = len(self.schema_config["columns"])
            actual_no_of_columns = len(df.columns)
            logging.info(
                f"Expected no of columns: {expected_no_of_columns}, Actual no of columns: {actual_no_of_columns}"
            )

            if expected_no_of_columns != actual_no_of_columns:
                logging.warning(
                    f"Column count mismatch! Expected {expected_no_of_columns} but got {actual_no_of_columns}"
                )
                return False

            logging.info("Column count validation passed")
            return True
        except Exception as e:
            logging.error(f"Error during column validation: {str(e)}")
            raise NetworkSecurityException(e, sys)

    def is_numarical_column_exist(self, df: pd.DataFrame) -> bool:
        try:
            logging.info("Starting numerical columns validation")
            # Fetch numerical columns from schema file
            numerical_columns = self.schema_config["numerical_columns"]
            logging.debug(f"Expected numerical columns: {numerical_columns}")

            # Fetch numerical columns from dataframe
            df_numerical_columns = df.select_dtypes(
                include=["int64", "float64"]
            ).columns.tolist()
            logging.debug(
                f"Found numerical columns in dataframe: {df_numerical_columns}"
            )

            # Log the comparison details
            logging.info(
                f"Numerical columns in schema: {len(numerical_columns)}, Numerical columns in dataframe: {len(df_numerical_columns)}"
            )

            # Check numerical columns presence
            missing_columns = []
            for col in numerical_columns:
                if col not in df_numerical_columns:
                    missing_columns.append(col)
                    logging.warning(f"Numerical column '{col}' is missing in dataframe")

            if missing_columns:
                logging.error(f"Missing numerical columns: {missing_columns}")
                return False

            logging.info("Numerical columns validation passed")
            return True

        except Exception as e:
            logging.error(f"Error during numerical columns validation: {str(e)}")
            raise NetworkSecurityException(e, sys)

    def detect_data_drift(
        self, base_df: pd.DataFrame, current_df: pd.DataFrame, threshold=0.05
    ) -> bool:
        """Detect data drift between base (train) and current (test) datasets using KS test"""
        try:
            logging.info(f"Starting data drift detection with threshold: {threshold}")
            drifing_report = {}
            drift_satatus = False

            for column in base_df.columns:
                base_column_data = base_df[column]
                current_column_data = current_df[column]

                # Perform Kolmogorov-Smirnov test to detect distribution changes
                is_same_distribution = ks_2samp(base_column_data, current_column_data)
                pvalue = is_same_distribution.pvalue

                # If p-value > threshold, distributions are similar (no drift)
                if threshold <= pvalue:
                    is_found = False
                    logging.debug(
                        f"Column '{column}': No drift detected (p-value: {pvalue:.4f})"
                    )
                else:
                    is_found = True
                    drift_satatus = True
                    logging.warning(
                        f"Column '{column}': Drift detected (p-value: {pvalue:.4f})"
                    )

                drifing_report.update(
                    {
                        column: {
                            "p_value": float(pvalue),
                            "drift_status": is_found,
                        }
                    }
                )

            # Write the drift report to file
            logging.info(f"Data Drift Status: {drift_satatus}")
            drift_report_file_path = self.data_validation_config.drift_report_file_path
            logging.info(f"Writing drift report to: {drift_report_file_path}")
            write_yaml_file(file_path=drift_report_file_path, content=drifing_report)
            logging.info("Drift report written successfully")

            return drift_satatus

        except Exception as e:
            logging.error(f"Error during data drift detection: {str(e)}")
            raise NetworkSecurityException(e, sys)

    def initiate_data_validation(self) -> DataValidationArtifact:
        """Execute complete data validation pipeline"""
        try:

            logging.info("Starting Data Validation Pipeline")

            # Get train and test file paths from data ingestion artifact
            train_file_path = self.data_ingestion_artifact.train_file_path
            test_file_path = self.data_ingestion_artifact.test_file_path
            logging.info(f"Train file path: {train_file_path}")
            logging.info(f"Test file path: {test_file_path}")

            # Read train and test CSV files
            logging.info("Reading train and test CSV files")
            train_df = read_csv_file(train_file_path)
            test_df = read_csv_file(test_file_path)
            logging.info(
                f"Train data shape: {train_df.shape}, Test data shape: {test_df.shape}"
            )

            # Step 1: Validate column count in train and test data
            logging.info("\n--- Step 1: Validating column count ---")
            train_status = self.validate_no_of_columns(train_df)
            test_status = self.validate_no_of_columns(test_df)
            logging.info(
                f"Train column validation: {train_status}, Test column validation: {test_status}"
            )

            # Step 2: Validate numerical columns presence
            logging.info("\n--- Step 2: Validating numerical columns ---")
            train_numerical_status = self.is_numarical_column_exist(train_df)
            test_numerical_status = self.is_numarical_column_exist(test_df)
            logging.info(
                f"Train numerical validation: {train_numerical_status}, Test numerical validation: {test_numerical_status}"
            )

            # Step 3: Detect data drift between train and test
            logging.info("\n--- Step 3: Detecting data drift ---")
            
            # drif_status is False when no drift is detected
            drift_status = self.detect_data_drift(base_df=train_df, current_df=test_df)
            logging.info(f"Data drift detected: {drift_status}")

            # Summary of all validation checks
            logging.info(
                f"\nValidation Summary - Train: {train_status}, Test: {test_status}, Train Numerical: {train_numerical_status}, Test Numerical: {test_numerical_status}, Drift: {drift_status}"
            )

            # Save valid and invalid data based on validation status
            # Data is valid only if all checks pass AND drift is detected
            if (
                train_status
                and test_status
                and train_numerical_status
                and test_numerical_status
                and not drift_status
            ):
                logging.info(
                    "\n--- Data Validation PASSED: Saving to valid data folder ---"
                )
                # Create valid data directory
                os.makedirs(self.data_validation_config.valid_data_dir, exist_ok=True)
                logging.info(
                    f"Created valid data directory: {self.data_validation_config.valid_data_dir}"
                )

                # Get valid file paths
                valid_train_file_path = (
                    self.data_validation_config.valid_train_file_path
                )
                valid_test_file_path = self.data_validation_config.valid_test_file_path

                # Save valid data to CSV
                train_df.to_csv(valid_train_file_path, index=False, header=True)
                test_df.to_csv(valid_test_file_path, index=False, header=True)
                logging.info(f"Valid train data saved to: {valid_train_file_path}")
                logging.info(f"Valid test data saved to: {valid_test_file_path}")

                # Create empty invalid data files
                os.makedirs(self.data_validation_config.invalid_data_dir, exist_ok=True)
                invalid_train_file_path = (
                    self.data_validation_config.invalid_train_file_path
                )
                invalid_test_file_path = (
                    self.data_validation_config.invalid_test_file_path
                )

                pd.DataFrame().to_csv(invalid_train_file_path, index=False, header=True)
                pd.DataFrame().to_csv(invalid_test_file_path, index=False, header=True)
                logging.info("Created empty invalid data files")
            else:
                logging.warning(
                    "\n--- Data Validation FAILED: Saving to invalid data folder ---"
                )
                # Create invalid data directory
                os.makedirs(self.data_validation_config.invalid_data_dir, exist_ok=True)
                logging.info(
                    f"Created invalid data directory: {self.data_validation_config.invalid_data_dir}"
                )

                # Get invalid file paths
                invalid_train_file_path = (
                    self.data_validation_config.invalid_train_file_path
                )
                invalid_test_file_path = (
                    self.data_validation_config.invalid_test_file_path
                )

                # Save invalid data to CSV
                train_df.to_csv(invalid_train_file_path, index=False, header=True)
                test_df.to_csv(invalid_test_file_path, index=False, header=True)
                logging.info(f"Invalid train data saved to: {invalid_train_file_path}")
                logging.info(f"Invalid test data saved to: {invalid_test_file_path}")

                # Create empty valid data files
                os.makedirs(self.data_validation_config.valid_data_dir, exist_ok=True)
                valid_train_file_path = (
                    self.data_validation_config.valid_train_file_path
                )
                valid_test_file_path = self.data_validation_config.valid_test_file_path

                pd.DataFrame().to_csv(valid_train_file_path, index=False, header=True)
                pd.DataFrame().to_csv(valid_test_file_path, index=False, header=True)
                logging.info("Created empty valid data files")

            # Prepare data validation artifact with final validation status
            validation_status = (
                train_status
                and test_status
                and train_numerical_status
                and test_numerical_status
                and not drift_status
            )

            data_validation_artifact = DataValidationArtifact(
                validation_status=validation_status,
                valid_train_file_path=self.data_validation_config.valid_train_file_path,
                valid_test_file_path=self.data_validation_config.valid_test_file_path,
                invalid_train_file_path=self.data_validation_config.invalid_train_file_path,
                invalid_test_file_path=self.data_validation_config.invalid_test_file_path,
                drift_report_file_path=self.data_validation_config.drift_report_file_path,
            )

            logging.info(f"\nFinal Validation Status: {validation_status}")

            logging.info("Data Validation Pipeline Completed")

            return data_validation_artifact

        except Exception as e:
            logging.error(f"Error in data validation pipeline: {str(e)}")
            raise NetworkSecurityException(e, sys)
