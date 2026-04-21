"""
LLM Integration Module
Handles communication with Ollama local LLM with streaming support
"""

import ollama
import json
import re
from typing import Generator, Optional


class LLMClient:
    """Client for interacting with Ollama LLM"""
    
    def __init__(self, model: str, base_url: str = "http://localhost:11434",
                 temperature: float = 0.7, max_tokens: int = 2048):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = ollama.Client(host=base_url)
    
    def chat(self, messages: list[dict], temperature: Optional[float] = None) -> str:
        """Send chat messages and get response"""
        temp = temperature if temperature is not None else self.temperature
        response = self.client.chat(
            model=self.model,
            messages=messages,
            think=False,
            options={
                "temperature": temp,
                "num_predict": 4096,
                "num_ctx": 8192
            }
        )
        return response.message.content
    
    def generate(self, prompt: str, system: Optional[str] = None, temperature: Optional[float] = None) -> str:
        """Use generate API (faster for single-turn tasks)"""
        temp = temperature if temperature is not None else self.temperature
        response = self.client.generate(
            model=self.model,
            prompt=prompt,
            system=system,
            think=False,
            options={
                "temperature": temp,
                "num_predict": 4096,
                "num_ctx": 8192
            }
        )
        return response.get("response", "")
    
    def generate_json(self, system: str, user: str, temperature: float = 0.1) -> dict:
        """Generate structured JSON using fast chat API"""
        prompt = f"""{system}

用户输入：{user}

只返回JSON："""
        
        messages = [{"role": "user", "content": prompt}]
        
        for attempt in range(3):
            try:
                response = self.chat(messages, temperature=temperature)
                json_obj = self._extract_json(response)
                if json_obj:
                    return json_obj
            except Exception:
                continue
        
        return {}
    
    def chat_stream(self, messages: list[dict], temperature: Optional[float] = None) -> Generator[str, None, None]:
        """Send chat messages and stream response token by token"""
        temp = temperature if temperature is not None else self.temperature
        stream = self.client.chat(
            model=self.model,
            messages=messages,
            stream=True,
            think=False,
            options={
                "temperature": temp,
                "num_predict": 4096,
                "num_ctx": 8192
            }
        )
        for chunk in stream:
            content = chunk.message.content if hasattr(chunk, "message") else chunk.get("message", {}).get("content", "")
            if content:
                yield content
    
    def generate_json(self, system: str, user: str, temperature: float = 0.1) -> dict:
        """Generate structured JSON output with robust extraction"""
        prompt = f"""{system}

用户输入：{user}

请只返回JSON，不要任何额外文字或解释。"""
        
        messages = [{"role": "user", "content": prompt}]
        
        for attempt in range(3):
            try:
                response = self.chat(messages, temperature=temperature)
                # Try multiple extraction strategies
                json_obj = self._extract_json(response)
                if json_obj:
                    return json_obj
            except Exception:
                continue
        
        return {}
    
    def _extract_json(self, text: str) -> Optional[dict]:
        """Extract JSON from LLM response using multiple strategies"""
        # Strategy 1: Direct parse
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass
        
        # Strategy 2: Find JSON block
        try:
            # Find outermost matching braces
            start = text.index('{')
            depth = 0
            end = -1
            for i, c in enumerate(text[start:], start):
                if c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
            if end > 0:
                return json.loads(text[start:end])
        except (ValueError, json.JSONDecodeError):
            pass
        
        # Strategy 3: Clean common LLM artifacts
        try:
            cleaned = text.strip()
            # Remove markdown code blocks
            cleaned = re.sub(r'```json\s*', '', cleaned)
            cleaned = re.sub(r'```\s*$', '', cleaned)
            # Remove trailing commas (invalid JSON)
            cleaned = re.sub(r',(\s*[}\]])', r'\1', cleaned)
            # Remove comments
            cleaned = re.sub(r'//[^\n]*', '', cleaned)
            return json.loads(cleaned)
        except (json.JSONDecodeError, ValueError):
            pass
        
        return None
    
    def is_available(self) -> bool:
        """Check if Ollama service is available"""
        try:
            self.client.list()
            return True
        except Exception:
            return False
