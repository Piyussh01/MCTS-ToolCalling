from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .node import MCTSNode
from .policies import SelectionPolicy, UCB1


class Expander(ABC):
    """Domain-specific expansion logic. Generates child states from a parent."""

    @abstractmethod
    def expand(self, node: MCTSNode) -> list[MCTSNode]:
        """Generate and attach children to the node. Return the new children."""
        ...

    @abstractmethod
    def is_terminal(self, node: MCTSNode) -> bool:
        """Check if a node represents a terminal state (no further expansion)."""
        ...


class Simulator(ABC):
    """Domain-specific simulation/rollout logic."""

    @abstractmethod
    def simulate(self, node: MCTSNode) -> float:
        """Estimate the value of a node via rollout or value network.
        Returns a reward in [0, 1]."""
        ...


class MCTSTree:
    """Domain-agnostic MCTS engine.

    Pluggable components:
    - SelectionPolicy: how to pick which child to explore (UCB1, PUCT)
    - Expander: how to generate new states (domain-specific)
    - Simulator: how to estimate value of unexplored states (domain-specific)
    """

    def __init__(
        self,
        expander: Expander,
        simulator: Simulator,
        policy: SelectionPolicy | None = None,
        max_depth: int = 20,
    ):
        self.expander = expander
        self.simulator = simulator
        self.policy = policy or UCB1()
        self.max_depth = max_depth

    def search(
        self,
        root_state: Any,
        num_iterations: int = 100,
        root_metadata: dict[str, Any] | None = None,
    ) -> MCTSNode:
        """Run MCTS from root_state and return the best action's node.

        The four phases per iteration:
        1. SELECT  — walk down the tree using the selection policy
        2. EXPAND  — add children to the selected leaf
        3. SIMULATE — estimate value via rollout or value network
        4. BACKPROPAGATE — update statistics up to root
        """
        root = MCTSNode(state=root_state, metadata=root_metadata or {})

        for _ in range(num_iterations):
            # --- SELECT ---
            node = self._select(root)

            # --- EXPAND ---
            if not self.expander.is_terminal(node) and node.visit_count > 0:
                children = self.expander.expand(node)
                if children:
                    node = children[0]  # pick first new child for simulation

            # --- SIMULATE ---
            reward = self.simulator.simulate(node)

            # --- BACKPROPAGATE ---
            node.backpropagate(reward)

        return root.most_visited_child()

    def search_with_trace(
        self,
        root_state: Any,
        num_iterations: int = 100,
        root_metadata: dict[str, Any] | None = None,
    ) -> tuple[MCTSNode, MCTSNode]:
        """Like search(), but also returns the root for inspection."""
        root = MCTSNode(state=root_state, metadata=root_metadata or {})

        for _ in range(num_iterations):
            node = self._select(root)
            if not self.expander.is_terminal(node) and node.visit_count > 0:
                children = self.expander.expand(node)
                if children:
                    node = children[0]
            reward = self.simulator.simulate(node)
            node.backpropagate(reward)

        return root.most_visited_child(), root

    def _select(self, node: MCTSNode) -> MCTSNode:
        """Walk down the tree using the selection policy until we reach a leaf
        or hit max depth."""
        depth = 0
        while not node.is_leaf and depth < self.max_depth:
            node = self.policy.select(node)
            depth += 1
        return node

    def get_action_distribution(self, root: MCTSNode) -> dict[Any, float]:
        """Return visit-count distribution over actions from root."""
        total = sum(c.visit_count for c in root.children)
        if total == 0:
            return {}
        return {c.action: c.visit_count / total for c in root.children}

    def get_top_k_paths(self, root: MCTSNode, k: int = 3) -> list[list[Any]]:
        """Extract top-k paths by following most-visited children."""
        paths = []
        candidates = sorted(root.children, key=lambda c: c.visit_count, reverse=True)

        for child in candidates[:k]:
            path = [child.action]
            node = child
            while not node.is_leaf:
                node = node.most_visited_child()
                path.append(node.action)
            paths.append(path)
        return paths
