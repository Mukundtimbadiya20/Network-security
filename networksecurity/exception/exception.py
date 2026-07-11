class NetworkSecurityException(Exception):

    def __init__(self, error_message, error_details):
        self.error_message = error_message
        # exc_tb contains the traceback object with file and line information
        exc_info = error_details.exc_info()
        if exc_info and exc_info[2] is not None:
            _, _, exc_tb = exc_info
            self.line_number = exc_tb.tb_lineno
            self.file_name = exc_tb.tb_frame.f_code.co_filename
        else:
            self.line_number = None
            self.file_name = None

    def __str__(self):
        return f"Error occurred in script: {self.file_name} at line {self.line_number} which is {self.error_message}"
