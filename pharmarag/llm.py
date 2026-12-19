from openai import OpenAI
from . import config
import re

class LLM:
    """Talks to any OpenAI-compatible chat API: Ollama locally, or a hosted one."""

    def __init__(self, base_url=None, api_key=None, model=None):
        self.client = OpenAI(base_url=base_url or config.LLM_BASE_URL,
                             api_key=api_key or config.LLM_API_KEY)
        self.model = model or config.LLM_MODEL

    def chat(self, prompt: str, max_tokens: int = 256, temperature: float = 0.1) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        text = response.choices[0].message.content or ""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()