from LLM.config import (
    IMAGE_DIR, IMAGE_PATTERN, 
    GRADING_OUTPUT_PATH, REASONING_OUTPUT_PATH,
    MODEL_PROVIDER, OPENAI_MODEL_NAME, QWEN_MODEL_NAME
)
from LLM.utils import get_image_paths, save_results, set_model_provider
from LLM.evaluation_service import EvaluationService

def main():
    """Main function to evaluate student submissions"""
    # Get model name based on provider
    model_name = OPENAI_MODEL_NAME if MODEL_PROVIDER == "openai" else QWEN_MODEL_NAME
    
    print(f"Initializing evaluation with {MODEL_PROVIDER.upper()} model: {model_name}")
    
    # Initialize the evaluation service
    evaluation_service = EvaluationService()
    
    # Get image paths
    image_paths = get_image_paths(IMAGE_DIR, IMAGE_PATTERN)
    print(f"Found {len(image_paths)} images to process")
    
    # Initialize results lists
    grading_results = []
    reasoning_results = []
    
    # Process each image
    for image_path in image_paths:
        print(f"Processing: {image_path}")
        
        # Get grading evaluation
        grading_result, grading_error = evaluation_service.evaluate_grading(image_path)
        if grading_error:
            print(f"Grading error for {image_path}: {grading_error}")
        else:
            grading_results.append(grading_result)
            save_results(grading_results, GRADING_OUTPUT_PATH)
            print(f"Grading completed for: {image_path}")
        
        # Get reasoning evaluation
        reasoning_result, reasoning_error = evaluation_service.evaluate_reasoning(image_path)
        if reasoning_error:
            print(f"Reasoning error for {image_path}: {reasoning_error}")
        else:
            reasoning_results.append(reasoning_result)
            save_results(reasoning_results, REASONING_OUTPUT_PATH)
            print(f"Reasoning analysis completed for: {image_path}")
    
    # Final save
    save_results(grading_results, GRADING_OUTPUT_PATH)
    save_results(reasoning_results, REASONING_OUTPUT_PATH)
    print(f"All done! Grading results saved to {GRADING_OUTPUT_PATH}")
    print(f"All done! Reasoning results saved to {REASONING_OUTPUT_PATH}")
    print(f"All done! Analysis completed using {MODEL_PROVIDER.upper()} model: {model_name}")

if __name__ == "__main__":
    main()