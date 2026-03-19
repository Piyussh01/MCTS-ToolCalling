from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardWeights:
    """Tunable weights for the composite reward function.

    R = alpha * quality - beta * cost - gamma * latency + delta * brevity

    Default values favor quality over cost, with mild penalties for
    over-spending tokens or time. Adjust per deployment:
    - Cost-sensitive: increase beta
    - Latency-sensitive: increase gamma
    - Quality-first: increase alpha
    """
    alpha: float = 1.0    # quality weight
    beta: float = 0.3     # cost penalty weight
    gamma: float = 0.1    # latency penalty weight
    delta: float = 0.05   # brevity bonus weight (reward compact context)


class CompositeReward:
    """Multi-objective reward function for MCTS.

    Balances answer quality against resource consumption. The key insight
    is that MCTS with this reward naturally learns to STOP adding tools
    when marginal quality gain < marginal cost — directly solving the
    "over-building context" problem identified in the Interfaze paper.
    """

    def __init__(self, weights: RewardWeights | None = None):
        self.w = weights or RewardWeights()

    def compute(
        self,
        quality: float,
        cost: float,
        latency_ms: float,
        token_count: int,
        token_budget: int = 4096,
    ) -> float:
        """Compute the composite reward.

        Args:
            quality: Answer quality estimate in [0, 1].
            cost: Total tool invocation cost in dollars.
            latency_ms: Total pipeline latency in milliseconds.
            token_count: Total tokens in the constructed context.
            token_budget: Target token budget.

        Returns:
            Scalar reward, typically in [-1, 1].
        """
        # Normalize cost (assume $0.01 per tool call avg, cap at 10 calls)
        normalized_cost = min(cost / 0.10, 1.0)

        # Normalize latency (assume 5000ms is the upper acceptable bound)
        normalized_latency = min(latency_ms / 5000.0, 1.0)

        # Brevity bonus: reward staying under token budget
        token_ratio = token_count / max(token_budget, 1)
        brevity = max(0.0, 1.0 - token_ratio)

        reward = (
            self.w.alpha * quality
            - self.w.beta * normalized_cost
            - self.w.gamma * normalized_latency
            + self.w.delta * brevity
        )

        return max(-1.0, min(1.0, reward))

    def compute_reasoning_reward(
        self,
        correctness: float,
        consistency: float,
        steps: int,
        max_steps: int = 15,
    ) -> float:
        """Reward for reasoning MCTS (Integration Point 2).

        Args:
            correctness: Verified answer correctness in [0, 1].
            consistency: Self-consistency ratio across rollouts in [0, 1].
            steps: Number of reasoning steps taken.
            max_steps: Maximum allowed steps.
        """
        # Heavily weight correctness
        quality = 0.7 * correctness + 0.3 * consistency

        # Mild penalty for long reasoning chains
        step_penalty = 0.05 * (steps / max(max_steps, 1))

        return max(0.0, min(1.0, quality - step_penalty))
