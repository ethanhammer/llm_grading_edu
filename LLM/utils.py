import base64
import json
import os
import sys

def encode_image(image_path):
    """Encode an image to base64 format"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def get_image_paths(directory, pattern):
    """Get paths of all images in directory containing the pattern"""
    return [
        os.path.join(root, file)
        for root, _, files in os.walk(directory)
        for file in files if pattern in file
    ]

def save_results(results, output_path):
    """Save results to a JSON file"""
    with open(output_path, "w", encoding="utf-8") as outfile:
        json.dump(results, outfile, indent=4, ensure_ascii=False)

def set_model_provider(provider=None):
    """Set the model provider via environment variable or argument"""
    if provider:
        os.environ["MODEL_PROVIDER"] = provider
        print(f"Model provider set to: {provider}")
    elif len(sys.argv) > 1:
        provider = sys.argv[1].lower()
        if provider in ["openai", "qwen"]:
            os.environ["MODEL_PROVIDER"] = provider
            print(f"Model provider set to: {provider}")
        else:
            print(f"Invalid provider: {provider}. Using default.")