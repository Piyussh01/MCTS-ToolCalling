"""Tests for the core MCTS engine."""

import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mcts.node import MCTSNode
from src.mcts.tree import MCTSTree, Expander, Simulator
from src.mcts.policies import UCB1, PUCT


# ---------------------------------------------------------------------------
# Simple domain for testing: find the maximum in a binary tree of numbers
# ---------------------------------------------------------------------------

class NumberExpander(Expander):
    """Binary tree: each node splits into (value-1, value+2)."""

    def __init__(self, max_depth: int = 4):
        self.max_depth = max_depth

    def expand(self, node: MCTSNode) -> list[MCTSNode]:
        value = node.state
        children = []
        children.append(node.add_child(state=value - 1, action="left", prior=0.4))
        children.append(node.add_child(state=value + 2, action="right", prior=0.6))
        return children

    def is_terminal(self, node: MCTSNode) -> bool:
        return node.depth >= self.max_depth


class NumberSimulator(Simulator):
    """Reward is the normalized value (higher is better)."""

    def simulate(self, node: MCTSNode) -> float:
        # Normalize to [0, 1] range assuming values between -10 and 20
        return max(0.0, min(1.0, (node.state + 10) / 30))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestMCTSNode:
    def test_create_node(self):
        node = MCTSNode(state=0)
        assert node.state == 0
        assert node.visit_count == 0
        assert node.total_reward == 0.0
        assert node.is_leaf
        assert node.is_root
        assert node.depth == 0

    def test_add_child(self):
        root = MCTSNode(state=0)
        child = root.add_child(state=1, action="go", prior=0.5)
        assert len(root.children) == 1
        assert child.parent is root
        assert child.action == "go"
        assert child.prior == 0.5
        assert not root.is_leaf
        assert child.is_leaf
        assert child.depth == 1

    def test_backpropagate(self):
        root = MCTSNode(state=0)
        child = root.add_child(state=1, action="a")
        grandchild = child.add_child(state=2, action="b")

        grandchild.backpropagate(0.8)
        assert grandchild.visit_count == 1
        assert grandchild.total_reward == 0.8
        assert child.visit_count == 1
        assert child.total_reward == 0.8
        assert root.visit_count == 1
        assert root.total_reward == 0.8

    def test_q_value(self):
        node = MCTSNode(state=0)
        assert node.q_value == 0.0  # no visits
        node.visit_count = 4
        node.total_reward = 2.0
        assert node.q_value == 0.5

    def test_most_visited_child(self):
        root = MCTSNode(state=0)
        c1 = root.add_child(state=1, action="a")
        c2 = root.add_child(state=2, action="b")
        c1.visit_count = 10
        c2.visit_count = 20
        assert root.most_visited_child() is c2


class TestPolicies:
    def test_ucb1_prefers_unvisited(self):
        policy = UCB1()
        root = MCTSNode(state=0)
        root.visit_count = 10
        c1 = root.add_child(state=1, action="a")
        c1.visit_count = 5
        c1.total_reward = 2.0
        c2 = root.add_child(state=2, action="b")
        c2.visit_count = 0  # unvisited
        assert policy.select(root) is c2

    def test_ucb1_scores(self):
        policy = UCB1(exploration_constant=1.414)
        root = MCTSNode(state=0)
        root.visit_count = 100
        child = MCTSNode(state=1, parent=root)
        child.visit_count = 10
        child.total_reward = 7.0  # Q = 0.7

        score = policy.score(child, root)
        expected_exploit = 0.7
        expected_explore = 1.414 * math.sqrt(math.log(100) / 10)
        assert abs(score - (expected_exploit + expected_explore)) < 0.01

    def test_puct_uses_prior(self):
        policy = PUCT(exploration_constant=2.5)
        root = MCTSNode(state=0)
        root.visit_count = 50

        c1 = root.add_child(state=1, action="a", prior=0.9)
        c1.visit_count = 5
        c1.total_reward = 2.0

        c2 = root.add_child(state=2, action="b", prior=0.1)
        c2.visit_count = 5
        c2.total_reward = 2.0

        # Same Q and N, but c1 has higher prior → higher score
        assert policy.score(c1, root) > policy.score(c2, root)


class TestMCTSTree:
    def test_search_finds_high_values(self):
        tree = MCTSTree(
            expander=NumberExpander(max_depth=4),
            simulator=NumberSimulator(),
            policy=UCB1(exploration_constant=1.414),
        )
        best = tree.search(root_state=5, num_iterations=200)
        # Optimal path: always go right (+2 each level)
        # After 4 levels: 5 + 2*4 = 13
        # The search should prefer the "right" action
        assert best.action == "right"

    def test_search_with_trace(self):
        tree = MCTSTree(
            expander=NumberExpander(max_depth=3),
            simulator=NumberSimulator(),
            policy=UCB1(),
        )
        best, root = tree.search_with_trace(root_state=5, num_iterations=100)
        assert root.visit_count == 100
        assert best in root.children
        assert root.children  # root was expanded

    def test_action_distribution(self):
        tree = MCTSTree(
            expander=NumberExpander(max_depth=3),
            simulator=NumberSimulator(),
        )
        _, root = tree.search_with_trace(root_state=5, num_iterations=100)
        dist = tree.get_action_distribution(root)
        assert "left" in dist or "right" in dist
        assert abs(sum(dist.values()) - 1.0) < 0.01

    def test_top_k_paths(self):
        tree = MCTSTree(
            expander=NumberExpander(max_depth=3),
            simulator=NumberSimulator(),
        )
        _, root = tree.search_with_trace(root_state=5, num_iterations=100)
        paths = tree.get_top_k_paths(root, k=2)
        assert len(paths) <= 2
        assert all(isinstance(p, list) for p in paths)


# ---------------------------------------------------------------------------
# Run with pytest or directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
