
from abc import ABC, abstractmethod
from google import genai
import requests
import time

from cost_calculator import calculate_cost


# =====================================
# ABSTRACT LLM PROVIDER
# =====================================

class LLMProvider(ABC):

    @abstractmethod
    def generate(self, prompt):
        pass


# =====================================
# GEMINI PROVIDER
# =====================================

class GeminiProvider(LLMProvider):

    def __init__(self, api_key):

        self.client = genai.Client(api_key=api_key)

        self.model = "gemini-3.8-flash"

    def generate(self, prompt):

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )

        input_tokens = 0
        output_tokens = 0

        if response.usage_metadata:

            input_tokens = (
                response.usage_metadata.prompt_token_count or 0
            )

            output_tokens = (
                response.usage_metadata.candidates_token_count or 0
            )

        return (
            response.text or "",
            input_tokens,
            output_tokens
        )


# =====================================
# OLLAMA PROVIDER
# =====================================

class OllamaProvider(LLMProvider):

    def __init__(self, model="llama3.2"):

        self.model = model

        self.url = "http://localhost:11434/api/generate"

    def generate(self, prompt):

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }

        response = requests.post(
            self.url,
            json=payload,
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        answer = result.get("response", "")

        input_tokens = result.get("prompt_eval_count", 0)

        output_tokens = result.get("eval_count", 0)

        return answer, input_tokens, output_tokens


# =====================================
# LLM CLIENT WITH MONITORING
# =====================================

class LLMClient:

    def __init__(self, provider, logger):

        self.provider = provider

        self.logger = logger

    def generate(self, prompt):

        max_attempts = 3

        for attempt in range(1, max_attempts + 1):

            start_time = time.perf_counter()

            try:

                answer, input_tokens, output_tokens = (
                    self.provider.generate(prompt)
                )

                latency_ms = (
                    time.perf_counter() - start_time
                ) * 1000

                provider_name = type(self.provider).__name__

                model_name = self.provider.model

                total_tokens = input_tokens + output_tokens

                cost = calculate_cost(
                    provider_name,
                    model_name,
                    input_tokens,
                    output_tokens
                )

                log_data = {
                    "provider": provider_name,
                    "model": model_name,
                    "prompt": prompt,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "latency_ms": round(latency_ms, 2),
                    "cost": cost,
                    "attempts": attempt,
                    "status": "success",
                    "error": None
                }

                self.logger.log_call(log_data)

                return answer

            except Exception as error:

                latency_ms = (
                    time.perf_counter() - start_time
                ) * 1000

                print(
                    f"Attempt {attempt} failed: {error}"
                )

                status_code = getattr(error, "code", None)

                if status_code is None:
                    status_code = getattr(
                        getattr(error, "response", None),
                        "status_code",
                        None
                    )

                retryable = (
                    isinstance(
                        error,
                        (
                            requests.exceptions.Timeout,
                            requests.exceptions.ConnectionError
                        )
                    )
                    or status_code == 429
                    or (
                        isinstance(status_code, int)
                        and status_code >= 500
                    )
                )

                if attempt < max_attempts and retryable:

                    wait_time = 2 ** attempt

                    print(
                        f"Retrying in {wait_time} seconds..."
                    )

                    time.sleep(wait_time)

                    continue

                provider_name = type(self.provider).__name__

                model_name = getattr(
                    self.provider,
                    "model",
                    "unknown"
                )

                log_data = {
                    "provider": provider_name,
                    "model": model_name,
                    "prompt": prompt,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "latency_ms": round(latency_ms, 2),
                    "cost": None,
                    "attempts": attempt,
                    "status": "failed",
                    "error": str(error)
                }

                self.logger.log_call(log_data)

                raise
