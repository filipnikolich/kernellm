"""Pluggable Decision Model provider interface and built-in implementations."""

from .base import ChoiceResult, ChoiceSpec, DecisionProvider, NoulResult, NoulSpec, QuestionSpec
from .gemini import GeminiDecisionsProvider
from .jev import JevProvider
from .mock import MockDecisionProvider
from .openrouter import (
    OpenRouterChatClient,
    OpenRouterDecisionsProvider,
    get_thread_cost_usd,
    get_thread_input_tokens,
)

__all__ = [
    "ChoiceResult",
    "ChoiceSpec",
    "DecisionProvider",
    "GeminiDecisionsProvider",
    "JevProvider",
    "MockDecisionProvider",
    "NoulResult",
    "NoulSpec",
    "OpenRouterChatClient",
    "OpenRouterDecisionsProvider",
    "QuestionSpec",
    "get_thread_cost_usd",
    "get_thread_input_tokens",
]
