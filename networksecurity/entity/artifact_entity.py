from dataclasses import dataclass


"""Dataclasses used to pass artifacts (paths and statuses) between pipeline components.

These artifacts are simple containers (no behavior) used throughout the pipeline to
track file paths and validation/transformation status.
"""


@dataclass
class DataIngestionArtifact:
    # Paths produced by data ingestion component
    train_file_path: str
    test_file_path: str


@dataclass
class DataValidationArtifact:
    # Final validation flag and file paths for valid/invalid datasets and drift report
    validation_status: bool
    valid_train_file_path: str
    valid_test_file_path: str
    invalid_train_file_path: str
    invalid_test_file_path: str
    drift_report_file_path: str


@dataclass
class DataTransformationArtifact:
    # Paths to transformed numpy arrays and the preprocessor object
    transformed_train_file_path: str
    transformed_test_file_path: str
    transformed_object_file_path: str


@dataclass
class ClassificationMetricsArtifact:
    # Metrics for classification model evaluation
    accuracy: float
    f1_score: float
    precision_score: float
    recall_score: float


@dataclass
class ModelTrainerArtifact:
    # Paths and metrics related to the trained model
    trained_model_file_path: str
    train_metrics_artifact: ClassificationMetricsArtifact
    test_metrics_artifact: ClassificationMetricsArtifact
