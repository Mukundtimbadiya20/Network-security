import numpy as np

# Defining common constantsvariable for training pipeline
TARGET_COLUMN: str = "Result"
PIPELINE_NAME: str = "NetworkSecurity"
ARTIFACT_DIR: str = "artifacts"
FILE_NAME: str = "phishingData.csv"
TRAIN_FILE_NAME: str = "train.csv"
TEST_FILE_NAME: str = "test.csv"
SCHEMA_FILE_NAME: str = "networksecurity\\schema\\schema.yaml"
SAVE_MODEL_DIR: str = "saved_models"
MODEL_FILE_NAME: str = "model.pkl"

# Data Ingestion related constants
DATA_INGESTION_COLLECTION_NAME: str = "PhishingDataCollection"
DATA_INGESTION_DATABASE_NAME: str = "NetworkSecurityDB"
DATA_INGESTION_DIR_NAME: str = "data_ingestion"
DATA_INGESTION_INGESTED_DIR: str = "ingested_data"
DATA_INGESTION_FEATURE_STORE_DIR: str = "feature_store"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATION: float = 0.2


# Data Validation related constants
DATA_VALIDATION_DIR_NAME: str = "data_validation"
DATA_VALIDATION_VALID_DIR: str = "valid_data"
DATA_VALIDATION_INVALID_DIR: str = "invalid_data"
DATA_VALIDATION_DRIFT_REPORT_DIR: str = "drift_report"
DATA_VALIDATION_DRIFT_REPORT_FILE_NAME: str = "report.yaml"


# Data Transformation related constants
DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR: str = "transformed_data"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR: str = "transformed_object"
PREPROCESSING_OBJECT_FILE_NAME: str = "preprocessor.pkl"

# KNN Imputer parameters
DATA_TRANSFORMATION_IMPUTER_PARAMS: dict = {
    "missing_values": np.nan,
    "n_neighbors": 3,
    "weights": "uniform",
}

# Model Training related constants
MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR: str = "trained_model"
MODEL_TRAINER_TRAINED_MODEL_FILE_NAME: str = "model.pkl"
MODEL_TRAINER_EXPECTED_SCORE: float = 0.6
MODEL_TRAINER_OVERFITTING_UNDERFITTING_THRESHOLD: float = 0.05
MODEL_PARAMS: dict = {
    "LogisticRegression": {
        "penalty": ["l2", None],
        # "C": [0.001, 0.01, 0.1, 1, 10, 100],
        # "solver": ["lbfgs", "liblinear", "saga"],
        # "max_iter": [100, 500, 1000],
    },
    "KNeighborsClassifier": {
        "n_neighbors": [3, 5, 7, 9, 11, 15],
        # "weights": ["uniform", "distance"],
        # "metric": ["euclidean", "manhattan", "minkowski"],
        # "p": [1, 2],
    },
    "DecisionTreeClassifier": {
        # "criterion": ["gini", "entropy", "log_loss"],
        "max_depth": [None, 3, 5, 10, 20, 30],
        # "min_samples_split": [2, 5, 10],
        # "min_samples_leaf": [1, 2, 4],
        # "max_features": [None, "sqrt", "log2"],
    },
    "AdaBoostClassifier": {
        "n_estimators": [50, 100, 200, 300],
        # "learning_rate": [0.001, 0.01, 0.1, 1.0],
        # "algorithm": ["SAMME", "SAMME.R"],
    },
    "GradientBoostingClassifier": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.001, 0.01, 0.05, 0.1],
        # "max_depth": [3, 5, 7],
        # "subsample": [0.6, 0.8, 1.0],
        # "min_samples_split": [2, 5, 10],
        # "min_samples_leaf": [1, 2, 4],
    },
    "RandomForestClassifier": {
        "n_estimators": [100, 200, 300, 500],
        # "criterion": ["gini", "entropy", "log_loss"],
        "max_depth": [None, 5, 10, 20, 30],
        # "min_samples_split": [2, 5, 10],
        # "min_samples_leaf": [1, 2, 4],
        # "max_features": ["sqrt", "log2", None],
        # "bootstrap": [True, False],
    },
}

# Deployment related constants
TRAINING_BUCKET_NAME = "networksecurity" # which is not created actually