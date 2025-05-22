import os

# Model selection
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "openai")  # Options: "openai", "qwen"

# OpenAI API configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL_NAME = "gpt-4o"

# Qwen API configuration
QWEN_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL_NAME = "qwen2.5-vl-7b-instruct"

# File paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_DIR = os.path.join(BASE_DIR, "auto_grading","Data_Sample","img")
OUTPUT_DIR = os.path.join(BASE_DIR, "LLM","outputs")

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Image pattern to search for
IMAGE_PATTERN = "model2"

# Output paths
GRADING_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "grading_results.json")
REASONING_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "reasoning_results.json")

# Response format schemas
GRADING_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "grading_schema",
        "schema": {
            "type": "object",
            "properties": {
                "Drawing Elements": {"description": "List objects, symbols, and labels in the drawing", "type": "array", "items": {"type": "string"}},
                "Written Text": {"description": "Exact text written by student", "type": "string"},
                "Score": {"description": "The score assigned based on the rubric (0-3)", "type": "integer", "minimum": 0, "maximum": 3},
                "Relationships": {
                    "type": "object",
                    "properties": {
                        "Within Drawing": {"description": "How elements connect/interact in the drawing", "type": "string"},
                        "Text-Drawing Connection": {"description": "How written text relates to the drawing", "type": "string"}
                    }
                },
                "Reasoning": {"description": "Justification of the score based on the rubric", "type": "string"},
                "Drawing Grade": {"description": "Grade for the drawing (A, B, C, or D)", "type": "string", "enum": ["A", "B", "C", "D"]},
                "Writing Grade": {"description": "Grade for the written text (A, B, C, or D)", "type": "string", "enum": ["A", "B", "C", "D"]}
            },
            "required": ["Drawing Elements", "Written Text", "Score", "Relationships", "Reasoning", "Drawing Grade", "Writing Grade"],
            "additionalProperties": False
        }
    }
}

REASONING_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "reasoning_schema",
        "schema": {
            "type": "object",
            "properties": {
                "Extracted Variables": {"description": "List of all identified variables", "type": "array", "items": {"type": "string"}},
                "Final Causal Relationships": {"description": "List of causal relationships between variables", "type": "array", "items": {"type": "string"}},
                "Variable Classification": {
                    "type": "object",
                    "properties": {
                        "Land flooded or covered with water": {"type": "array", "items": {"type": "string"}},
                        "Changes in Squirrels": {"type": "array", "items": {"type": "string"}},
                        "Survival of Squirrels": {"type": "array", "items": {"type": "string"}},
                        "Not relevant": {"type": "array", "items": {"type": "string"}}
                    }
                }
            },
            "required": ["Extracted Variables", "Final Causal Relationships", "Variable Classification"],
            "additionalProperties": False
        }
    }
}