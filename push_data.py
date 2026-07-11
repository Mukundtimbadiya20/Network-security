import os
import sys
import json
import certifi
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from pymongo import MongoClient

# Load environment variables from a .env file
load_dotenv()

# Load Database URI from environment variable
DATABASE_URI = os.getenv("DATABASE_URI")

# Get the path to the CA bundle
ca = certifi.where()


# Define a class for network data extraction
class NetworkDataExctract:
    def __init__(self):
        try:
            pass
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    # Method to convert CSV data to JSON format
    def csv_to_json_convertor(self, file_path: str):
        try:
            # Read CSV file into a DataFrame
            data = pd.read_csv(file_path)

            # Reset already existing index
            data.reset_index(drop=True, inplace=True)

            # Convert DataFrame to JSON records by transposing and loading as JSON
            records = list(json.loads(data.T.to_json()).values())

            return records

        except Exception as e:
            raise NetworkSecurityException(e, sys)

    # Method to insert data into MongoDB
    def insert_data_to_db(self, records, database, collection):
        try:
            # Initialize class variables
            self.records = records
            self.database = database
            self.collection = collection

            # Establish MongoDB connection and insert records
            self.database_client = MongoClient(DATABASE_URI)
            self.database_handle = self.database_client[self.database]
            self.collection_handle = self.database_handle[self.collection]
            self.collection_handle.insert_many(self.records)

            return len(self.records)

        except Exception as e:
            raise NetworkSecurityException(e, sys)


if __name__ == "__main__":
    try:
        # Define file path, database and collection names
        FILE_PATH = "Network_Data\\phisingData.csv"
        DATABASE = "NetworkSecurityDB"
        COLLECTION = "PhishingDataCollection"

        # Create an instance of NetworkDataExctract and process the data
        networkobj = NetworkDataExctract()
        records = networkobj.csv_to_json_convertor(file_path=FILE_PATH)
        no_of_records = networkobj.insert_data_to_db(
            records=records, database=DATABASE, collection=COLLECTION
        )
        print(f"Number of records inserted: {no_of_records}")
    except Exception as e:
        raise NetworkSecurityException(e, sys)
