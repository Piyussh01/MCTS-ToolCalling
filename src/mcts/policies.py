from __future__ import annotations

import math
from abc import ABC, abstractmethod

from .node import MCTSNode


class SelectionPolicy(ABC):
    """Base class for MCTS selection policies."""

    @abstractmethod
    def score(self, node: MCTSNode, parent: MCTSNode) -> float:
        ...

    def select(self, parent: MCTSNode) -> MCTSNode:
        if not parent.children:
            raise ValueError("No children to select from")
        best = None
        best_score = -math.inf
        for child in parent.children:
            if child.visit_count == 0:
                return child
            s = self.score(child, parent)
            if s > best_score:
                best_score = s
                best = child
        return best


class UCB1(SelectionPolicy):
    """Upper Confidence Bound 1 — the classic MCTS selection policy.

    score = Q(n)/N(n) + c * sqrt(ln(N(parent)) / N(n))

    Good default for problems where we have no prior knowledge about
    action quality. Used for controller routing where tool chains are
    treated as interchangeable until evidence says otherwise.
    """

    def __init__(self, exploration_constant: float = 1.414):
        self.c = exploration_constant

    def score(self, node: MCTSNode, parent: MCTSNode) -> float:
        exploit = node.q_value
        explore = self.c * math.sqrt(math.log(parent.visit_count) / node.visit_count)
        return exploit + explore


class PUCT(SelectionPolicy):
    """Predictor + UCT — AlphaZero-style selection with learned priors.

    score = Q(n) + c * P(n) * sqrt(N(parent)) / (1 + N(n))

    Used when we have a prior estimate of action quality (e.g., from the
    controller's existing quality model or a policy network). The prior
    guides early exploration toward promising actions, while UCT ensures
    all actions get explored eventually.
    """

    def __init__(self, exploration_constant: float = 2.5):
        self.c = exploration_constant

    def score(self, node: MCTSNode, parent: MCTSNode) -> float:
        exploit = node.q_value
        explore = self.c * node.prior * math.sqrt(parent.visit_count) / (1 + node.visit_count)
        return exploit + explore
