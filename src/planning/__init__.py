"""MPC planning module."""

from typing import Any

from .cost import goal_cost, memory_cost
from .mpc import MPCPlanner
from .td_mpc_planner import TDMPCPlanner


def build_planner(planner_type: str, dynamics_model: Any, **kwargs):
    """
    Factory for planner variants.

    Args:
        planner_type: One of {"latent_mpc", "td_mpc"}.
        dynamics_model: DynamicsHead instance.
        **kwargs: Planner constructor kwargs.
    """
    if planner_type == "latent_mpc":
        return MPCPlanner(dynamics_model=dynamics_model, **kwargs)
    if planner_type == "td_mpc":
        return TDMPCPlanner(dynamics_model=dynamics_model, **kwargs)
    raise ValueError(f"Unknown planner_type: {planner_type}. Choose from 'latent_mpc' or 'td_mpc'")

__all__ = ["goal_cost", "memory_cost", "MPCPlanner", "TDMPCPlanner", "build_planner"]

