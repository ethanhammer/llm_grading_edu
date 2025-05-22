import json
from openai import OpenAI
from LLM.config import (
    MODEL_PROVIDER, 
    OPENAI_API_KEY, OPENAI_MODEL_NAME,
    QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL_NAME,
    GRADING_SCHEMA, REASONING_SCHEMA
)
from LLM.utils import encode_image
from LLM.prompt_template import GRADING_PROMPT, REASONING_GRAPH_PROMPT
import os
import requests

class EvaluationService:
    def __init__(self):
        """Initialize the appropriate API client based on configuration"""
        if MODEL_PROVIDER == "openai":
            self.client = OpenAI(api_key=OPENAI_API_KEY)
        elif MODEL_PROVIDER == "qwen":
            self.client = None  # We'll use requests directly for Qwen
        else:
            raise ValueError(f"Unsupported model provider: {MODEL_PROVIDER}")

    def evaluate_grading(self, image_path):
        """Evaluate student submission for grading"""
        try:
            base64_image = encode_image(image_path)
            
            if MODEL_PROVIDER == "openai":
                response = self.client.chat.completions.create(
                    model=OPENAI_MODEL_NAME,
                    messages=[
                        {"role": "system", "content": "You are an AI assistant that grades student submissions."},
                        {"role": "user", "content": [
                            {"type": "text", "text": GRADING_PROMPT},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                        ]}
                    ],
                    response_format=GRADING_SCHEMA
                )
                result = json.loads(response.choices[0].message.content)
            
            elif MODEL_PROVIDER == "qwen":
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {QWEN_API_KEY}"
                }
                
                payload = {
                    "model": QWEN_MODEL_NAME,
                    "messages": [
                        {"role": "system", "content": "You are an AI assistant that grades student submissions."},
                        {"role": "user", "content": [
                            {"type": "text", "text": GRADING_PROMPT},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                        ]}
                    ],
                    "response_format": GRADING_SCHEMA
                }
                
                response = requests.post(
                    f"{QWEN_BASE_URL}/chat/completions",
                    headers=headers,
                    json=payload
                )
                response_json = response.json()
                result = json.loads(response_json["choices"][0]["message"]["content"])
            
            # Add the image path to the result
            result["image_path"] = image_path
            
            return result, None
        except Exception as e:
            return None, str(e)

    def evaluate_reasoning(self, image_path):
        """Evaluate student submission for reasoning analysis"""
        try:
            base64_image = encode_image(image_path)
            
            if MODEL_PROVIDER == "openai":
                response = self.client.chat.completions.create(
                    model=OPENAI_MODEL_NAME,
                    messages=[
                        {"role": "system", "content": "You are an AI assistant that analyzes causal reasoning in student submissions."},
                        {"role": "user", "content": [
                            {"type": "text", "text": REASONING_GRAPH_PROMPT},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                        ]}
                    ],
                    response_format=REASONING_SCHEMA
                )
                result = json.loads(response.choices[0].message.content)
            
            elif MODEL_PROVIDER == "qwen":
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {QWEN_API_KEY}"
                }
                
                payload = {
                    "model": QWEN_MODEL_NAME,
                    "messages": [
                        {"role": "system", "content": "You are an AI assistant that analyzes causal reasoning in student submissions."},
                        {"role": "user", "content": [
                            {"type": "text", "text": REASONING_GRAPH_PROMPT},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                        ]}
                    ],
                    "response_format": REASONING_SCHEMA
                }
                
                response = requests.post(
                    f"{QWEN_BASE_URL}/chat/completions",
                    headers=headers,
                    json=payload
                )
                response_json = response.json()
                result = json.loads(response_json["choices"][0]["message"]["content"])
            
            # Add the image path to the result
            result["image_path"] = image_path
            
            return result, None
        except Exception as e:
            return None, str(e)