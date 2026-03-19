"""Demo: MCTS-enhanced Interfaze pipeline vs greedy baseline.

This demo uses mock implementations to show how MCTS explores tool chains
and reasoning paths. In production, you'd replace the mocks with real
JigsawStack perception models, LLMs, and value models.

Run: python -m examples.demo
"""

from __future__ import annotations

import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.interfaces import (
    ContextState,
    DifficultyClassifier,
    LLMInterface,
    Query,
    ToolExecutor,
    ToolType,
    ValueModel,
)
from src.rewards.composite import CompositeReward, RewardWeights
from src.integration.controller import MCTSController
from src.integration.reasoning import MCTSReasoner
from src.pipeline import MCTSPipeline, PipelineConfig


# ---------------------------------------------------------------------------
# Mock implementations for demonstration
# ---------------------------------------------------------------------------

class MockToolExecutor(ToolExecutor):
    """Simulates tool execution with realistic cost/latency profiles."""

    TOOL_PROFILES = {
        ToolType.OCR: {"cost": 0.005, "latency": 200, "quality_boost": 0.15},
        ToolType.ASR: {"cost": 0.008, "latency": 500, "quality_boost": 0.10},
        ToolType.OBJECT_DETECTION: {"cost": 0.003, "latency": 150, "quality_boost": 0.08},
        ToolType.WEB_CRAWL: {"cost": 0.010, "latency": 800, "quality_boost": 0.20},
        ToolType.CODE_SANDBOX: {"cost": 0.015, "latency": 1000, "quality_boost": 0.25},
        ToolType.RETRIEVAL: {"cost": 0.002, "latency": 100, "quality_boost": 0.18},
        ToolType.DIAGRAM_PARSE: {"cost": 0.006, "latency": 300, "quality_boost": 0.12},
        ToolType.TRANSLATION: {"cost": 0.004, "latency": 200, "quality_boost": 0.05},
        ToolType.GUI_PARSE: {"cost": 0.005, "latency": 250, "quality_boost": 0.07},
    }

    def execute(self, tool: ToolType, query: Query, context: ContextState) -> ContextState:
        profile = self.TOOL_PROFILES.get(tool, {"cost": 0.01, "latency": 300, "quality_boost": 0.05})
        new_ctx = context.copy()
        new_ctx.tools_invoked.append(tool)
        new_ctx.total_cost += profile["cost"]
        new_ctx.total_latency_ms += profile["latency"]
        new_ctx.observations.append(f"[{tool.value}] Extracted data for: {query.text[:50]}")
        return new_ctx

    def estimate_cost(self, tool: ToolType) -> float:
        return self.TOOL_PROFILES.get(tool, {}).get("cost", 0.01)

    def estimate_latency(self, tool: ToolType) -> float:
        return self.TOOL_PROFILES.get(tool, {}).get("latency", 300)


class MockValueModel(ValueModel):
    """Simulates quality estimation. More relevant tools = higher quality."""

    TOOL_RELEVANCE = {
        "math": {ToolType.CODE_SANDBOX, ToolType.RETRIEVAL},
        "document": {ToolType.OCR, ToolType.DIAGRAM_PARSE, ToolType.RETRIEVAL},
        "web": {ToolType.WEB_CRAWL, ToolType.RETRIEVAL},
        "code": {ToolType.CODE_SANDBOX, ToolType.RETRIEVAL, ToolType.WEB_CRAWL},
        "default": {ToolType.RETRIEVAL},
    }

    def estimate_quality(self, query: Query, context: ContextState) -> float:
        # Determine query type from keywords
        query_type = "default"
        text_lower = query.text.lower()
        if any(w in text_lower for w in ["solve", "calculate", "math", "integral"]):
            query_type = "math"
        elif any(w in text_lower for w in ["document", "pdf", "chart", "diagram"]):
            query_type = "document"
        elif any(w in text_lower for w in ["search", "web", "find online"]):
            query_type = "web"
        elif any(w in text_lower for w in ["code", "function", "bug", "implement"]):
            query_type = "code"

        relevant_tools = self.TOOL_RELEVANCE[query_type]
        tools_used = set(context.tools_invoked)

        # Base quality from relevant tools
        relevant_found = len(tools_used & relevant_tools)
        base = 0.3 + 0.25 * min(relevant_found, 2)

        # Penalty for irrelevant tools (over-building)
        irrelevant = len(tools_used - relevant_tools)
        penalty = 0.05 * irrelevant

        # Diminishing returns after 3 tools
        if len(tools_used) > 3:
            penalty += 0.1 * (len(tools_used) - 3)

        return max(0.0, min(1.0, base - penalty + random.uniform(-0.05, 0.05)))


class MockLLM(LLMInterface):
    def generate(self, query: Query, context: ContextState, **kwargs) -> str:
        return f"Answer to '{query.text}' based on {len(context.observations)} observations."

    def generate_reasoning_steps(
        self, query: Query, partial_chain: list[str], n: int = 3
    ) -> list[str]:
        step_num = len(partial_chain) + 1
        steps = []
        for i in range(n):
            if step_num >= 4 and i == 0:
                steps.append(f"Step {step_num}: Therefore, the answer is 42.")
            else:
                steps.append(
                    f"Step {step_num} (approach {i+1}): "
                    f"Analyzing '{query.text[:30]}' using method {i+1}..."
                )
        return steps


class MockDifficultyClassifier(DifficultyClassifier):
    def classify(self, query: Query, context: ContextState) -> float:
        text_lower = query.text.lower()
        if any(w in text_lower for w in ["prove", "aime", "olympiad", "integral"]):
            return 0.9
        if any(w in text_lower for w in ["solve", "calculate", "derive"]):
            return 0.7
        return 0.3


# ---------------------------------------------------------------------------
# Demo scenarios
# ---------------------------------------------------------------------------

def demo_controller_routing():
    """Show MCTS controller vs greedy for different query types."""
    print("=" * 70)
    print("DEMO 1: MCTS Controller Routing")
    print("=" * 70)

    tool_executor = MockToolExecutor()
    value_model = MockValueModel()
    reward_fn = CompositeReward()

    controller = MCTSController(
        tool_executor=tool_executor,
        value_model=value_model,
        reward_fn=reward_fn,
        num_iterations=50,
        max_tools=5,
    )

    queries = [
        Query(text="Parse this PDF document and extract the chart data", modality="document"),
        Query(text="Solve this integral: ∫x²dx", modality="text"),
        Query(text="Search the web for recent AI papers", modality="text"),
        Query(text="What is 2+2?", modality="text"),  # trivial — should use few tools
    ]

    for q in queries:
        print(f"\nQuery: {q.text}")
        print("-" * 50)

        # Greedy baseline: invoke all potentially relevant tools
        greedy_ctx = ContextState()
        for tool in [ToolType.OCR, ToolType.RETRIEVAL, ToolType.WEB_CRAWL, ToolType.DIAGRAM_PARSE]:
            greedy_ctx = tool_executor.execute(tool, q, greedy_ctx)

        greedy_quality = value_model.estimate_quality(q, greedy_ctx)
        greedy_reward = reward_fn.compute(
            quality=greedy_quality,
            cost=greedy_ctx.total_cost,
            latency_ms=greedy_ctx.total_latency_ms,
            token_count=greedy_ctx.token_count(),
        )

        print(f"  Greedy: {len(greedy_ctx.tools_invoked)} tools, "
              f"cost=${greedy_ctx.total_cost:.3f}, "
              f"latency={greedy_ctx.total_latency_ms:.0f}ms, "
              f"reward={greedy_reward:.3f}")

        # MCTS controller
        context, explanation = controller.route_with_explanation(q)
        mcts_quality = value_model.estimate_quality(q, context)
        mcts_reward = reward_fn.compute(
            quality=mcts_quality,
            cost=context.total_cost,
            latency_ms=context.total_latency_ms,
            token_count=context.token_count(),
        )

        tools_str = [t.value for t in context.tools_invoked]
        print(f"  MCTS:   {len(context.tools_invoked)} tools {tools_str}, "
              f"cost=${context.total_cost:.3f}, "
              f"latency={context.total_latency_ms:.0f}ms, "
              f"reward={mcts_reward:.3f}")


def demo_reasoning_search():
    """Show MCTS reasoning on a hard query."""
    print("\n" + "=" * 70)
    print("DEMO 2: MCTS Reasoning Search (Hard Query)")
    print("=" * 70)

    llm = MockLLM()
    reasoner = MCTSReasoner(
        llm=llm,
        num_iterations=30,
        branch_factor=3,
        max_steps=8,
        difficulty_threshold=0.5,
    )

    query = Query(
        text="Solve AIME 2025 Problem 7: Find all integers n...",
        difficulty_estimate=0.9,
    )
    context = ContextState(observations=["Problem statement parsed via OCR"])

    print(f"\nQuery: {query.text}")
    print(f"Difficulty: {query.difficulty_estimate}")
    print(f"MCTS activated: {reasoner.should_activate(query)}")
    print("-" * 50)

    answer, trace = reasoner.reason_with_trace(query, context)

    print(f"  Answer: {answer}")
    print(f"  Paths explored: {trace['total_paths_explored']}")
    print(f"  Consistency ratio: {trace['consistency_ratio']:.2f}")
    print(f"  Best path ({len(trace['best_path_steps'])} steps):")
    for i, step in enumerate(trace["best_path_steps"][:5]):
        print(f"    {i+1}. {step[:80]}")


def demo_full_pipeline():
    """Show the full MCTS-enhanced pipeline."""
    print("\n" + "=" * 70)
    print("DEMO 3: Full MCTS-Enhanced Pipeline")
    print("=" * 70)

    config = PipelineConfig(
        controller_iterations=30,
        reasoning_iterations=20,
        context_iterations=15,
        difficulty_threshold=0.6,
    )

    pipeline = MCTSPipeline(
        tool_executor=MockToolExecutor(),
        value_model=MockValueModel(),
        llm=MockLLM(),
        difficulty_classifier=MockDifficultyClassifier(),
        config=config,
    )

    queries = [
        Query(text="What is the capital of France?", modality="text"),
        Query(text="Prove that √2 is irrational (AIME-level)", modality="text"),
        Query(text="Parse this chart and summarize the trends", modality="document"),
    ]

    for q in queries:
        print(f"\nQuery: {q.text}")
        print("-" * 50)
        result = pipeline.run(q)
        print(f"  Answer: {result.answer[:80]}")
        print(f"  Tools: {result.tools_invoked}")
        print(f"  Used reasoning MCTS: {result.used_reasoning_mcts}")
        print(f"  Context observations: {len(result.context.observations)}")


if __name__ == "__main__":
    random.seed(42)
    demo_controller_routing()
    demo_reasoning_search()
    demo_full_pipeline()
    print("\n" + "=" * 70)
    print("All demos completed.")
    print("=" * 70)
