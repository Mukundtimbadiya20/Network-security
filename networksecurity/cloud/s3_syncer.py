import os
import sys
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging


# AWS S3 synchronization utility class for uploading and downloading artifacts
class S3Sync:
    def sync_folder_to_s3(self, folder, aws_bucker_url):
        """Sync local folder contents to AWS S3 bucket using AWS CLI."""
        try:
            logging.info(
                f"Starting S3 sync from local folder: {folder} to {aws_bucker_url}"
            )
            # Execute AWS CLI command to sync folder to S3
            command = f"aws s3 sync {folder} {aws_bucker_url}"
            os.system(command=command)
            logging.info(f"Successfully synced folder {folder} to S3")
        except Exception as e:
            logging.error(f"Error syncing folder to S3: {str(e)}")
            raise NetworkSecurityException(e, sys)

    def sync_folder_from_s3(self, folder, aws_bucket_url):
        """Sync AWS S3 bucket contents to local folder using AWS CLI."""
        try:
            logging.info(
                f"Starting S3 sync from {aws_bucket_url} to local folder: {folder}"
            )
            # Execute AWS CLI command to sync S3 to local folder
            command = f"aws s3 sync {aws_bucket_url} {folder}"
            os.system(command=command)
            logging.info(f"Successfully synced S3 bucket to local folder {folder}")
        except Exception as e:
            logging.error(f"Error syncing folder from S3: {str(e)}")
            raise NetworkSecurityException(e, sys)
