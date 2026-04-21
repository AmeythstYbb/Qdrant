from abc import ABC, abstractmethod


class BaseLLM(ABC):
    @abstractmethod
    def chat(self, prompt: str) -> str:
        pass


class OpenAILLM(BaseLLM):
    def __init__(self, model: str = "gpt-4o-mini"):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model

    def chat(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp.choices[0].message.content


class ClaudeLLM(BaseLLM):
    def __init__(self, model: str = "claude-sonnet-4-6"):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def chat(self, prompt: str) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp.content[0].text


class OllamaLLM(BaseLLM):
    """本地 Ollama，适合完全离线运行"""
    def __init__(self, model: str = "qwen2.5:7b"):
        import ollama
        self._ollama = ollama
        self.model = model

    def chat(self, prompt: str) -> str:
        resp = self._ollama.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp["message"]["content"]
