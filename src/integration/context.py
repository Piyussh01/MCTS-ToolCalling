"""Integration Point 3: MCTS Context Optimization.

Searches over what to include in the constructed context within the
token budget. Instead of fixed heuristic scoring, MCTS explores
different context compositions and evaluates them against downstream
answer quality.

Current Interfaze approach:
    "Each field has a fixed token budget, and the compiler uses simple
     learned scoring models plus heuristics to stay within that budget."

MCTS approach:
    root = (all_candidate_observations, all_entities, all_relations)
    actions = include/exclude items, reallocate token budget across fields
    state = current context composition
    reward = value_model(query, composed_context) - token_penalty
    → finds the most informative context subset within budget
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum

from src.mcts.node import MCTSNode
from src.mcts.tree import Expander, MCTSTree, Simulator
from src.mcts.policies import UCB1
from src.models.interfaces import ContextState, Query, ValueModel
from src.rewards.composite import CompositeReward


class ContextAction(str, Enum):
    INCLUDE_OBSERVATION = "include_observation"
    EXCLUDE_OBSERVATION = "exclude_observation"
    INCLUDE_ENTITY = "include_entity"
    INCLUDE_RELATION = "include_relation"
    FINALIZE = "finalize"


@dataclass
class ContextOptState:
    """State for context optimization search."""
    query: Query
    candidate_observations: list[str]
    candidate_entities: list[dict]
    candidate_relations: list[dict]

    # Current selection (indices into candidate lists)
    selected_obs: set[int] = field(default_factory=set)
    selected_ent: set[int] = field(default_factory=set)
    selected_rel: set[int] = field(default_factory=set)

    token_budget: int = 4096

    def to_context_state(self) -> ContextState:
        return ContextState(
            observations=[self.candidate_observations[i] for i in sorted(self.selected_obs)],
            entities=[self.candidate_entities[i] for i in sorted(self.selected_ent)],
            relations=[self.candidate_relations[i] for i in sorted(self.selected_rel)],
        )

    def current_token_count(self) -> int:
        text = " ".join(self.candidate_observations[i] for i in self.selected_obs)
        return len(text) // 4

    def copy(self) -> ContextOptState:
        return ContextOptState(
            query=self.query,
            candidate_observations=self.candidate_observations,
            candidate_entities=self.candidate_entities,
            candidate_relations=self.candidate_relations,
            selected_obs=set(self.selected_obs),
            selected_ent=set(self.selected_ent),
            selected_rel=set(self.selected_rel),
            token_budget=self.token_budget,
        )


class ContextExpander(Expander):
    """Generates context composition variants by including/excluding items."""

    def __init__(self, max_depth: int = 20):
        self.max_depth = max_depth

    def expand(self, node: MCTSNode) -> list[MCTSNode]:
        state: ContextOptState = node.state

        if self.is_terminal(node):
            return []

        children = []

        # Add FINALIZE action
        final_state = state.copy()
        child = node.add_child(
            state=final_state,
            action=ContextAction.FINALIZE,
            prior=0.2,
        )
        children.append(child)

        # Try including unselected observations
        unselected_obs = [
            i for i in range(len(state.candidate_observations))
            if i not in state.selected_obs
        ]
        for idx in unselected_obs[:3]:  # limit branching factor
            new_state = state.copy()
            new_state.selected_obs.add(idx)
            if new_state.current_token_count() <= new_state.token_budget:
                child = node.add_child(
                    state=new_state,
                    action=(ContextAction.INCLUDE_OBSERVATION, idx),
                    prior=0.5,
                )
                children.append(child)

        # Try including unselected entities
        unselected_ent = [
            i for i in range(len(state.candidate_entities))
            if i not in state.selected_ent
        ]
        for idx in unselected_ent[:2]:
            new_state = state.copy()
            new_state.selected_ent.add(idx)
            child = node.add_child(
                state=new_state,
                action=(ContextAction.INCLUDE_ENTITY, idx),
                prior=0.3,
            )
            children.append(child)

        # Try excluding already-selected observations (prune noisy ones)
        for idx in list(state.selected_obs)[:2]:
            new_state = state.copy()
            new_state.selected_obs.discard(idx)
            child = node.add_child(
                state=new_state,
                action=(ContextAction.EXCLUDE_OBSERVATION, idx),
                prior=0.1,
            )
            children.append(child)

        return children

    def is_terminal(self, node: MCTSNode) -> bool:
        if node.action == ContextAction.FINALIZE:
            return True
        if node.depth >= self.max_depth:
            return True
        return False


class ContextSimulator(Simulator):
    """Evaluates a context composition using the value model."""

    def __init__(
        self,
        value_model: ValueModel,
        reward_fn: CompositeReward,
    ):
        self.value_model = value_model
        self.reward_fn = reward_fn

    def simulate(self, node: MCTSNode) -> float:
        state: ContextOptState = node.state
        context = state.to_context_state()

        quality = self.value_model.estimate_quality(state.query, context)
        return self.reward_fn.compute(
            quality=quality,
            cost=0.0,  # context optimization has no tool cost
            latency_ms=0.0,
            token_count=state.current_token_count(),
            token_budget=state.token_budget,
        )


class MCTSContextOptimizer:
    """Optimizes context composition via MCTS.

    Given all candidate observations/entities/relations from the perception
    stack, searches for the subset that maximizes downstream answer quality
    while respecting the token budget.
    """

    def __init__(
        self,
        value_model: ValueModel,
        reward_fn: CompositeReward | None = None,
        num_iterations: int = 30,
        token_budget: int = 4096,
    ):
        self.value_model = value_model
        self.reward_fn = reward_fn or CompositeReward()
        self.num_iterations = num_iterations
        self.token_budget = token_budget

        self.expander = ContextExpander()
        self.simulator = ContextSimulator(value_model, self.reward_fn)
        self.tree = MCTSTree(
            expander=self.expander,
            simulator=self.simulator,
            policy=UCB1(exploration_constant=1.414),
        )

    def optimize(
        self,
        query: Query,
        observations: list[str],
        entities: list[dict],
        relations: list[dict],
    ) -> ContextState:
        """Find the optimal context composition."""
        initial_state = ContextOptState(
            query=query,
            candidate_observations=observations,
            candidate_entities=entities,
            candidate_relations=relations,
            token_budget=self.token_budget,
        )

        best_node = self.tree.search(
            root_state=initial_state,
            num_iterations=self.num_iterations,
        )

        state: ContextOptState = best_node.state
        return state.to_context_state()
