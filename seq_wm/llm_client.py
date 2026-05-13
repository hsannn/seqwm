"""
LLM client for Agent Guide.
Supports local HuggingFace models and OpenAI-compatible APIs.
"""

import json
import re
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class LLMClient:
    """Unified LLM client supporting local models and API endpoints."""

    def __init__(self, model_path: str, use_local: bool = True, api_key: str = None,
                 base_url: str = None, device: str = "cuda", torch_dtype: str = "float16"):
        self.model_path = model_path
        self.use_local = use_local

        if use_local:
            self._init_local(model_path, device, torch_dtype)
        else:
            self._init_api(model_path, api_key, base_url)

    def _init_local(self, model_path, device, torch_dtype):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        dt = dtype_map.get(torch_dtype, torch.float16)

        logger.info(f"Loading local model: {model_path} on {device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, device_map=device, trust_remote_code=True, dtype=dt
        )
        self.model.eval()
        self.device = device
        logger.info("Model loaded.")

    def _init_api(self, model, api_key, base_url):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.api_model = model

    def generate(self, messages: List[dict], temperature: float = 0.7, max_new_tokens: int = 512) -> str:
        if self.use_local:
            return self._generate_local(messages, temperature, max_new_tokens)
        else:
            return self._generate_api(messages, temperature, max_new_tokens)

    def _generate_local(self, messages, temperature, max_new_tokens) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else 1.0,
            )
        response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return response.strip()

    def _generate_api(self, messages, temperature, max_new_tokens) -> str:
        response = self.client.chat.completions.create(
            model=self.api_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_new_tokens,
        )
        return response.choices[0].message.content.strip()


def parse_behavior_probabilities(response: str, behavior_list: List[str]) -> Optional[Dict[str, float]]:
    """
    Parse LLM response to extract behavior probability distribution.
    Tries JSON parsing first, then regex fallback.
    """
    # Try to extract JSON object from response
    json_match = re.search(r'\{[^{}]+\}', response)
    if json_match:
        try:
            parsed = json.loads(json_match.group())
            # Validate: keys should be behaviors, values should be numbers
            result = {}
            for b in behavior_list:
                for key, val in parsed.items():
                    if b.lower() in key.lower():
                        result[b] = float(val)
                        break
            if result:
                # Normalize
                total = sum(result.values())
                if total > 0:
                    result = {k: v / total for k, v in result.items()}
                # Fill missing behaviors with 0
                for b in behavior_list:
                    if b not in result:
                        result[b] = 0.0
                return result
        except (json.JSONDecodeError, ValueError):
            pass

    # Regex fallback: look for "behavior: 0.XX" or "behavior - 0.XX" patterns
    result = {}
    for b in behavior_list:
        pattern = rf'{re.escape(b)}[:\s\-]+(\d*\.?\d+)'
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            result[b] = float(match.group(1))

    if result:
        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}
        for b in behavior_list:
            if b not in result:
                result[b] = 0.0
        return result

    return None
