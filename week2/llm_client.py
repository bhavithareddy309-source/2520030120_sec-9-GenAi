
from abc import ABC, abstractmethod
from google import genai
import requests


class LLMProvider(ABC):

    @abstractmethod
    def generate(self, prompt):
        pass


class GeminiProvider(LLMProvider):

    def __init__(self, api_key):
        self.client = genai.Client(api_key=api_key)

    def generate(self, prompt):

        models = [
            "gemini-3.5-flash-lite",
            "gemini-3.7-flash",
            "gemini-3.8-flash"
        ]

        last_error = None

        for model in models:
            try:
                print(f"Trying Gemini model: {model}")

                response = self.client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                return response.text

            except Exception as e:
                last_error = e
                print(f"Model {model} failed: {e}")

                if "503" not in str(e) and "UNAVAILABLE" not in str(e):
                    raise

        raise RuntimeError(
            f"All Gemini models failed. Last error: {last_error}"
        )


class OllamaProvider(LLMProvider):

    def __init__(self, model="llama3.2"):
        self.model = model
        self.url = "http://localhost:11434/api/generate"

    def generate(self, prompt):

        response = requests.post(
            self.url,
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()

        return response.json()["response"]


class LLMClient:

    def __init__(self, provider):
        self.provider = provider

    def generate(self, prompt):
        return self.provider.generate(prompt)
