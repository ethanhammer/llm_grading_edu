import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

JSON_FILE_PATH = os.path.join(BASE_DIR, "Data_Sample", "meta_info_from_llm_train.json")
TEST_JSON_FILE_PATH = os.path.join(BASE_DIR, "Data_Sample", "meta_info_from_llm_ud.json")
GROUND_TRUTH_GRAPH_PATH = os.path.join(BASE_DIR, "Data_Sample", "reasoning_gt_graphs_train.json")
GROUND_TRUTH_TEST_GRAPH_PATH = os.path.join(BASE_DIR, "Data_Sample", "reasoning_gt_graphs_ud.json")
RESULTS_PATH = os.path.join(RESULTS_DIR, "grading_results.json")

INPUT_SIZE = 100
HIDDEN_SIZE1 = 64
HIDDEN_SIZE2 = 32
HIDDEN_SIZE3 = 16
NUM_CLASSES = 5