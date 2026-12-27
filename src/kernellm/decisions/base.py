"""Abstract interface for non-autoregressive System-1 Decision Models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class NoulSpec:
    """Binary calibrated probability question (P(true) in [0, 1])."""

    instructions: str
    true_criteria: str | None = None
    false_criteria: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ChoiceSpec:
    """Single-select categorical question over mutually exclusive option IDs."""

    instructions: str
    criteria: dict[str, str]
    metadata: dict[str, str] = field(default_factory=dict)


QuestionSpec = NoulSpec | ChoiceSpec


@dataclass(frozen=True)
class NoulResult:
    probability: float
    confidence: float


@dataclass(frozen=True)
class ChoiceResult:
    choice: str
    probabilities: dict[str, float]
    confidence: float


DecisionResult = NoulResult | ChoiceResult


class DecisionProvider(ABC):
    """Evaluates a batch of typed questions against a shared input prefix in one forward pass."""

    name: str = "base"

    @abstractmethod
    def evaluate(
        self,
        shared_input: str,
        questions: dict[str, QuestionSpec],
    ) -> dict[str, DecisionResult]:
        """Evaluate all questions against `shared_input` and return calibrated results."""
