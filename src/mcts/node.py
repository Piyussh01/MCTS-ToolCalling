from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MCTSNode:
    """A node in the Monte Carlo search tree.

    Each node represents a state in the search space. For controller routing,
    this is the accumulated context after a sequence of tool invocations. For
    reasoning search, this is a partial reasoning chain.
    """

    state: Any
    action: Any = None  # action that led to this node
    parent: MCTSNode | None = None
    children: list[MCTSNode] = field(default_factory=list)

    visit_count: int = 0
    total_reward: float = 0.0
    prior: float = 0.0  # prior probability from policy network / heuristic

    # Domain-specific metadata
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def q_value(self) -> float:
        """Mean reward (exploitation term)."""
        if self.visit_count == 0:
            return 0.0
        return self.total_reward / self.visit_count

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def is_root(self) -> bool:
        return self.parent is None

    @property
    def depth(self) -> int:
        d = 0
        node = self
        while node.parent is not None:
            node = node.parent
            d += 1
        return d

    def add_child(self, state: Any, action: Any, prior: float = 0.0, **meta) -> MCTSNode:
        child = MCTSNode(
            state=state,
            action=action,
            parent=self,
            prior=prior,
            metadata=meta,
        )
        self.children.append(child)
        return child

    def best_child(self, exploration_weight: float = 1.414) -> MCTSNode:
        """Select best child using UCB1."""
        if not self.children:
            raise ValueError("No children to select from")

        best = None
        best_score = -math.inf
        for child in self.children:
            if child.visit_count == 0:
                return child  # always explore unvisited
            exploit = child.q_value
            explore = exploration_weight * math.sqrt(
                math.log(self.visit_count) / child.visit_count
            )
            score = exploit + explore
            if score > best_score:
                best_score = score
                best = child
        return best

    def most_visited_child(self) -> MCTSNode:
        """Return child with highest visit count (robust selection)."""
        if not self.children:
            raise ValueError("No children to select from")
        return max(self.children, key=lambda c: c.visit_count)

    def backpropagate(self, reward: float) -> None:
        """Propagate reward up to root."""
        node = self
        while node is not None:
            node.visit_count += 1
            node.total_reward += reward
            node = node.parent

    def __repr__(self) -> str:
        return (
            f"MCTSNode(action={self.action}, "
            f"Q={self.q_value:.3f}, N={self.visit_count}, "
            f"children={len(self.children)})"
        )
