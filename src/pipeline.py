"""Full MCTS-enhanced Interfaze pipeline orchestrator.

Wires together all three integration points:
1. MCTS Controller Routing  → optimal tool chain selection
2. MCTS Context Optimization → optimal context composition
3. MCTS Reasoning Search     → tree search over reasoning paths (hard queries)

Pipeline flow:
    Query → Ingress → MCTS Controller → Perception Stack → MCTS Context Opt
          → [if hard: MCTS Reasoning] → Final LLM → Structured Output → Validation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.models.interfaces import (
    ContextState,
    DifficultyClassifier,
    LLMInterface,
    Query,
    ToolExecutor,
    ValueModel,
)
from src.rewards.composite import CompositeReward, RewardWeights
from src.integration.controller import MCTSController
from src.integration.reasoning import MCTSReasoner
from src.integration.context import MCTSContextOptimizer


@dataclass
class PipelineConfig:
    """Configuration for the MCTS-enhanced pipeline."""
    # Controller MCTS
    controller_iterations: int = 50
    max_tools: int = 5
    token_budget: int = 4096

    # Reasoning MCTS
    reasoning_iterations: int = 100
    reasoning_branch_factor: int = 3
    reasoning_max_steps: int = 15
    difficulty_threshold: float = 0.6

    # Context optimization MCTS
    context_iterations: int = 30

    # Reward weights
    reward_weights: RewardWeights = field(default_factory=RewardWeights)


@dataclass
class PipelineResult:
    """Result from the pipeline."""
    answer: str
    context: ContextState
    used_reasoning_mcts: bool = False
    tools_invoked: list[str] = field(default_factory=list)
    reasoning_trace: dict[str, Any] | None = None
    controller_explanation: dict[str, Any] | None = None


class MCTSPipeline:
    """The full MCTS-enhanced Interfaze pipeline.

    This is the top-level orchestrator. In production, you'd instantiate this
    with real implementations of ToolExecutor, ValueModel, LLMInterface, and
    DifficultyClassifier. The pipeline handles the rest.
    """

    def __init__(
        self,
        tool_executor: ToolExecutor,
        value_model: ValueModel,
        llm: LLMInterface,
        difficulty_classifier: DifficultyClassifier,
        config: PipelineConfig | None = None,
    ):
        self.config = config or PipelineConfig()
        self.reward_fn = CompositeReward(self.config.reward_weights)

        # Integration Point 1: MCTS Controller
        self.controller = MCTSController(
            tool_executor=tool_executor,
            value_model=value_model,
            reward_fn=self.reward_fn,
            num_iterations=self.config.controller_iterations,
            max_tools=self.config.max_tools,
            token_budget=self.config.token_budget,
        )

        # Integration Point 2: MCTS Reasoner
        self.reasoner = MCTSReasoner(
            llm=llm,
            reward_fn=self.reward_fn,
            num_iterations=self.config.reasoning_iterations,
            branch_factor=self.config.reasoning_branch_factor,
            max_steps=self.config.reasoning_max_steps,
            difficulty_threshold=self.config.difficulty_threshold,
        )

        # Integration Point 3: MCTS Context Optimizer
        self.context_optimizer = MCTSContextOptimizer(
            value_model=value_model,
            reward_fn=self.reward_fn,
            num_iterations=self.config.context_iterations,
            token_budget=self.config.token_budget,
        )

        self.llm = llm
        self.difficulty_classifier = difficulty_classifier

    def run(self, query: Query) -> PipelineResult:
        """Execute the full pipeline on a query.

        Flow:
        1. MCTS Controller selects optimal tool chain
        2. MCTS Context Optimizer refines the context composition
        3. Difficulty classifier decides whether to invoke reasoning MCTS
        4. Final LLM generates answer from optimized context
        """
        # --- Stage 1: MCTS Controller Routing ---
        context, controller_explanation = self.controller.route_with_explanation(query)

        # --- Stage 2: MCTS Context Optimization ---
        optimized_context = self.context_optimizer.optimize(
            query=query,
            observations=context.observations,
            entities=context.entities,
            relations=context.relations,
        )
        # Carry over cost/latency tracking from controller stage
        optimized_context.tools_invoked = context.tools_invoked
        optimized_context.total_cost = context.total_cost
        optimized_context.total_latency_ms = context.total_latency_ms

        # --- Stage 3: Difficulty Gating → Reasoning MCTS ---
        difficulty = self.difficulty_classifier.classify(query, optimized_context)
        query.difficulty_estimate = difficulty

        reasoning_trace = None
        used_reasoning = False

        if self.reasoner.should_activate(query):
            answer, reasoning_trace = self.reasoner.reason_with_trace(
                query, optimized_context
            )
            used_reasoning = True
        else:
            # Standard path: direct LLM generation
            answer = self.llm.generate(query, optimized_context)

        return PipelineResult(
            answer=answer,
            context=optimized_context,
            used_reasoning_mcts=used_reasoning,
            tools_invoked=[t.value for t in optimized_context.tools_invoked],
            reasoning_trace=reasoning_trace,
            controller_explanation=controller_explanation,
        )
