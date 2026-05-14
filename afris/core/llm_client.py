"""
Unified LLM client factory.
Supports OpenAI, Anthropic, Ollama (local), Google Gemini, and Hugging Face backends.
Swap provider via SETTINGS without changing agent code.
"""
from __future__ import annotations

import json
import re
from typing import Any

from core.config import settings
import structlog

log = structlog.get_logger(__name__)


class HuggingFaceInferenceResponse:
    def __init__(self, content: str):
        self.content = content


class HuggingFaceInferenceLLM:
    def __init__(
        self,
        model: str,
        api_token: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ):
        self.model = model
        self.api_token = api_token
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.endpoint = f"https://api-inference.huggingface.co/models/{self.model}"
        self.headers = {"Authorization": f"Bearer {self.api_token}"} if self.api_token else {}

    def _format_messages(self, messages: list | str) -> str:
        """Format messages using Mistral/Llama instruction chat template."""
        if isinstance(messages, str):
            return messages

        if not isinstance(messages, list):
            return str(messages)

        system_content = ""
        user_content = ""
        for msg in messages:
            role = getattr(msg, "type", None) or getattr(msg, "role", "human")
            content = getattr(msg, "content", str(msg)).strip()
            if role == "system":
                system_content = content
            else:
                user_content = content

        if system_content:
            return f"<s>[INST] <<SYS>>\n{system_content}\n<</SYS>>\n\n{user_content} [/INST]"
        return f"<s>[INST] {user_content} [/INST]"

    def _extract_text(self, payload: Any) -> str:
        if isinstance(payload, dict):
            if "generated_text" in payload:
                return payload["generated_text"].strip()
            if "error" in payload:
                raise RuntimeError(payload["error"])
            return str(payload)

        if isinstance(payload, list) and payload:
            first = payload[0]
            if isinstance(first, dict) and "generated_text" in first:
                return first["generated_text"].strip()
            return str(first)

        return str(payload)

    def invoke(self, messages):
        import httpx

        prompt = self._format_messages(messages)
        response = httpx.post(
            self.endpoint,
            headers=self.headers,
            json={
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": self.max_tokens,
                    "temperature": max(self.temperature, 0.01),  # HF API requires > 0
                    "return_full_text": False,  # Don't echo the prompt back
                },
            },
            timeout=60,
        )
        response.raise_for_status()
        return HuggingFaceInferenceResponse(self._extract_text(response.json()))

    async def ainvoke(self, messages):
        import httpx

        prompt = self._format_messages(messages)
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                self.endpoint,
                headers=self.headers,
                json={
                    "inputs": prompt,
                    "parameters": {
                        "max_new_tokens": self.max_tokens,
                        "temperature": max(self.temperature, 0.01),
                        "return_full_text": False,
                    },
                },
            )
            response.raise_for_status()
            return HuggingFaceInferenceResponse(self._extract_text(response.json()))


def get_llm_client():
    """
    Returns a LangChain-compatible chat model based on configured provider.
    All models share the same .invoke() / .ainvoke() interface.
    """
    provider = settings.llm_provider.lower()

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=settings.anthropic_model,
            api_key=settings.anthropic_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
        )

    elif provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=settings.google_model,
            google_api_key=settings.google_api_key,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_tokens,
        )

    elif provider == "huggingface":
        if not settings.huggingface_api_token:
            raise ValueError(
                "Hugging Face provider requires HUGGINGFACE_API_TOKEN"
            )
        return HuggingFaceInferenceLLM(
            model=settings.huggingface_model,
            api_token=settings.huggingface_api_token,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

    else:
        raise ValueError(
            f"Unsupported LLM provider: {provider}. "
            "Use 'openai', 'anthropic', 'ollama', 'google', or 'huggingface'."
        )


def parse_json_response(response_text: str) -> dict[str, Any]:
    """
    Robustly parse JSON from LLM output, handling markdown code fences.
    Falls back to empty dict on failure.
    """
    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?\s*", "", response_text).strip().rstrip("```").strip()

    # Attempt direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Try to extract first JSON object with regex
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    log.warning("Failed to parse JSON from LLM response", response_preview=response_text[:200])
    return {}
