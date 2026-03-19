from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Data structures matching the Interfaze paper's context schema
# ---------------------------------------------------------------------------

class ToolType(str, Enum):
    OCR = "ocr"
    ASR = "asr"
    OBJECT_DETECTION = "object_detection"
    WEB_CRAWL = "web_crawl"
    CODE_SANDBOX = "code_sandbox"
    RETRIEVAL = "retrieval"
    DIAGRAM_PARSE = "diagram_parse"
    TRANSLATION = "translation"
    GUI_PARSE = "gui_parse"
    STOP = "stop"  # explicit stop action for MCTS


@dataclass
class ContextState:
    """The four-field structured context from the Interfaze paper."""
    observations: list[str] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    relations: list[dict[str, Any]] = field(default_factory=list)
    provenance: list[dict[str, Any]] = field(default_factory=list)

    # Tracking
    tools_invoked: list[ToolType] = field(default_factory=list)
    total_tokens: int = 0
    total_cost: float = 0.0
    total_latency_ms: float = 0.0

    def token_count(self) -> int:
        # Rough estimate: 4 chars per token
        text = " ".join(self.observations)
        return len(text) // 4

    def copy(self) -> ContextState:
        return ContextState(
            observations=list(self.observations),
            entities=list(self.entities),
            relations=list(self.relations),
            provenance=list(self.provenance),
            tools_invoked=list(self.tools_invoked),
            total_tokens=self.total_tokens,
            total_cost=self.total_cost,
            total_latency_ms=self.total_latency_ms,
        )


@dataclass
class Query:
    """A user query entering the pipeline."""
    text: str
    modality: str = "text"  # text, image, audio, document, url
    raw_input: Any = None
    ingress_summary: str = ""
    difficulty_estimate: float = 0.5  # 0=trivial, 1=extremely hard


# ---------------------------------------------------------------------------
# Abstract interfaces for pluggable components
# ---------------------------------------------------------------------------

class ToolExecutor(ABC):
    """Executes a perception/retrieval tool and returns enriched context."""

    @abstractmethod
    def execute(self, tool: ToolType, query: Query, context: ContextState) -> ContextState:
        """Run the tool and return updated context with new observations/entities."""
        ...

    @abstractmethod
    def estimate_cost(self, tool: ToolType) -> float:
        """Estimated cost in dollars for invoking this tool."""
        ...

    @abstractmethod
    def estimate_latency(self, tool: ToolType) -> float:
        """Estimated latency in milliseconds."""
        ...


class ValueModel(ABC):
    """Lightweight model that estimates answer quality from context."""

    @abstractmethod
    def estimate_quality(self, query: Query, context: ContextState) -> float:
        """Score in [0, 1] estimating how well the current context can answer the query."""
        ...


class LLMInterface(ABC):
    """Interface to the final generalist LLM."""

    @abstractmethod
    def generate(self, query: Query, context: ContextState, **kwargs) -> str:
        """Generate a response given the distilled context."""
        ...

    @abstractmethod
    def generate_reasoning_steps(
        self, query: Query, partial_chain: list[str], n: int = 3
    ) -> list[str]:
        """Generate n candidate next reasoning steps."""
        ...


class DifficultyClassifier(ABC):
    """Classifies query difficulty to decide whether to invoke reasoning MCTS."""

    @abstractmethod
    def classify(self, query: Query, context: ContextState) -> float:
        """Return difficulty score in [0, 1]. High = should use reasoning MCTS."""
        ...
