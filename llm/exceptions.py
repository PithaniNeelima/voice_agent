"""Errors for the LLM package."""


class LLMError(Exception):
    """Ollama is not running, the model is missing, or the request failed."""
