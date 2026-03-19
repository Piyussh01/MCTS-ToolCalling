"""Integration Point 1: MCTS-Enhanced Controller Routing.

Replaces the greedy tool chain selection in Interfaze's controller with
principled tree search. The key innovation is the STOP action — MCTS
naturally learns when adding more tools yields diminishing returns,
directly solving the "over-building context" problem.

Current Interfaze approach:
    controller picks chain with min(cost) s.t. quality >= threshold
    if chain fails → linear fallback to next-best chain

MCTS approach:
    root = (query, empty_context)
    actions = {OCR, ASR, retrieval, code_sandbox, web_crawl, ..., STOP}
    state = accumulated context after tool invocations
    reward = quality_estimate - cost_penalty - latency_penalty
    → search tree explores tool combinations, backpropagates rewards
    → STOP action terminates a branch (no more tools)
"""

from __future__ import annotations

from src.mcts.node import MCTSNode
from src.mcts.tree import Expander, MCTSTree, Simulator
from src.mcts.policies import PUCT
from src.models.interfaces import (
    ContextState,
    Query,
    ToolExecutor,
    ToolType,
    ValueModel,
)
from src.rewards.composite import CompositeReward


class ControllerExpander(Expander):
    """Generates child nodes by trying each available tool (+ STOP)."""

    def __init__(
        self,
        tool_executor: ToolExecutor,
        available_tools: list[ToolType] | None = None,
        max_tools: int = 5,
    ):
        self.tool_executor = tool_executor
        self.available_tools = available_tools or [
            ToolType.OCR,
            ToolType.ASR,
            ToolType.OBJECT_DETECTION,
            ToolType.WEB_CRAWL,
            ToolType.CODE_SANDBOX,
            ToolType.RETRIEVAL,
            ToolType.DIAGRAM_PARSE,
        ]
        self.max_tools = max_tools

    def expand(self, node: MCTSNode) -> list[MCTSNode]:
        query: Query = node.metadata.get("query") or self._find_query(node)
        context: ContextState = node.state

        if self.is_terminal(node):
            return []

        children = []

        # Add STOP action — always available
        stop_context = context.copy()
        child = node.add_child(
            state=stop_context,
            action=ToolType.STOP,
            prior=0.3,  # moderate prior for stopping
            query=query,
        )
        children.append(child)

        # Add each tool that hasn't been invoked yet
        for tool in self.available_tools:
            if tool in context.tools_invoked:
                continue  # don't re-invoke same tool

            new_context = self.tool_executor.execute(tool, query, context)
            prior = 1.0 / (1.0 + self.tool_executor.estimate_cost(tool))
            child = node.add_child(
                state=new_context,
                action=tool,
                prior=prior,
                query=query,
            )
            children.append(child)

        return children

    def is_terminal(self, node: MCTSNode) -> bool:
        if node.action == ToolType.STOP:
            return True
        context: ContextState = node.state
        if len(context.tools_invoked) >= self.max_tools:
            return True
        return False

    def _find_query(self, node: MCTSNode) -> Query | None:
        """Walk up to root to find the query metadata."""
        current = node
        while current is not None:
            q = current.metadata.get("query")
            if q is not None:
                return q
            current = current.parent
        return None


class ControllerSimulator(Simulator):
    """Estimates value of a context state using a lightweight value model."""

    def __init__(
        self,
        value_model: ValueModel,
        reward_fn: CompositeReward,
        token_budget: int = 4096,
    ):
        self.value_model = value_model
        self.reward_fn = reward_fn
        self.token_budget = token_budget

    def simulate(self, node: MCTSNode) -> float:
        query: Query = node.metadata.get("query") or self._find_query(node)
        context: ContextState = node.state

        quality = self.value_model.estimate_quality(query, context)
        return self.reward_fn.compute(
            quality=quality,
            cost=context.total_cost,
            latency_ms=context.total_latency_ms,
            token_count=context.token_count(),
            token_budget=self.token_budget,
        )

    def _find_query(self, node: MCTSNode) -> Query | None:
        current = node
        while current is not None:
            q = current.metadata.get("query")
            if q is not None:
                return q
            current = current.parent
        return None


class MCTSController:
    """Drop-in replacement for Interfaze's greedy controller.

    Usage:
        controller = MCTSController(tool_executor, value_model)
        best_context = controller.route(query)
        # best_context now has the optimal set of tools invoked
    """

    def __init__(
        self,
        tool_executor: ToolExecutor,
        value_model: ValueModel,
        reward_fn: CompositeReward | None = None,
        num_iterations: int = 50,
        max_tools: int = 5,
        token_budget: int = 4096,
        exploration_constant: float = 2.5,
    ):
        self.reward_fn = reward_fn or CompositeReward()
        self.expander = ControllerExpander(
            tool_executor=tool_executor,
            max_tools=max_tools,
        )
        self.simulator = ControllerSimulator(
            value_model=value_model,
            reward_fn=self.reward_fn,
            token_budget=token_budget,
        )
        self.tree = MCTSTree(
            expander=self.expander,
            simulator=self.simulator,
            policy=PUCT(exploration_constant=exploration_constant),
            max_depth=max_tools + 1,
        )
        self.num_iterations = num_iterations

    def route(self, query: Query) -> ContextState:
        """Find the optimal tool chain for this query via MCTS.

        Returns the context state produced by the best tool chain.
        """
        initial_context = ContextState()

        best_node, search_root = self.tree.search_with_trace(
            root_state=initial_context,
            num_iterations=self.num_iterations,
            root_metadata={"query": query},
        )

        return best_node.state

    def route_with_explanation(self, query: Query) -> tuple[ContextState, dict]:
        """Route with additional diagnostics for debugging / logging."""
        initial_context = ContextState()

        best_node, search_root = self.tree.search_with_trace(
            root_state=initial_context,
            num_iterations=self.num_iterations,
            root_metadata={"query": query},
        )

        explanation = {
            "action_distribution": self.tree.get_action_distribution(search_root),
            "top_paths": self.tree.get_top_k_paths(search_root, k=3),
            "tools_selected": best_node.state.tools_invoked,
            "estimated_cost": best_node.state.total_cost,
            "total_iterations": self.num_iterations,
        }

        return best_node.state, explanation
