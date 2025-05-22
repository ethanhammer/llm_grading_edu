import os
import sys

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Set model provider if provided as argument
if len(sys.argv) > 1:
    provider = sys.argv[1].lower()
    if provider in ["openai", "qwen"]:
        os.environ["MODEL_PROVIDER"] = provider
        print(f"Model provider set to: {provider}")
    else:
        print(f"Invalid provider: {provider}. Using default.")

# Import and run the main function
from LLM.main import main

if __name__ == "__main__":
    # Run the main function
    main()