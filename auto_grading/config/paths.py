import os

# Reset BASE_DIR to the current working directory where meta_info.json is located
BASE_DIR = os.getcwd()
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Create results directory if it doesn't exist
os.makedirs(RESULTS_DIR, exist_ok=True)

# Path to the meta_info.json file in the current directory
JSON_FILE_PATH = os.path.join(BASE_DIR, "Data_Sample", "meta_info.json")
RESULTS_PATH = os.path.join(RESULTS_DIR, "grading_results.json")

# Hyperparameters
INPUT_SIZE = 100  # Will be dynamically determined based on features
HIDDEN_SIZE1 = 64
HIDDEN_SIZE2 = 32
HIDDEN_SIZE3 = 16
NUM_CLASSES = 4