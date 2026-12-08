"""Lazy learner/actor factories for the algorithm fixed in a run configuration."""
from __future__ import annotations

from .algorithm_configs import ALGORITHM_NAMES, algorithm_label


def create_agent(observation_dim, config, device="cpu", seed=0):
    """Construct only the selected implementation; old configs select SAC."""
    name = config.algorithm
    algorithm_label(name)
    if name == "sac_lexicographic":
        from .lexicographic_sac import LexicographicSACAgent
        return LexicographicSACAgent(observation_dim, config.algorithm_config, device,
                                     seed=seed, multiobjective=config.multiobjective)
    if name == "sac":
        from .sac import SACAgent
        return SACAgent(observation_dim, config.algorithm_config, device, seed=seed,
                        cuda_graphs=bool(getattr(config.training, "cuda_graph_updates", False)))
    elif name == "ppo":
        from .ppo import PPOAgent
        cls = PPOAgent
    elif name == "d3po":
        from .d3po import D3POAgent
        return D3POAgent(observation_dim, config.algorithm_config, device, seed=seed,
                         objectives=config.reward.objective_names)
    elif name == "td3":
        from .td3 import TD3Agent
        return TD3Agent(observation_dim, config.algorithm_config, device, seed=seed,
                        cuda_graphs=bool(getattr(config.training, "cuda_graph_updates", False)))
    else:
        from .tqc import TQCAgent
        cls = TQCAgent
    return cls(observation_dim, config.algorithm_config, device, seed=seed)


def actor_from_spec(spec, device="cpu"):
    if spec.get("architecture") == "torchrl_tanh_normal_preference_mlp_v1":
        from .d3po import preference_actor_from_spec
        return preference_actor_from_spec(spec, device=device)
    if spec.get("architecture") == "deterministic_tanh_mlp_v1":
        from .td3 import td3_actor_from_spec
        return td3_actor_from_spec(spec, device=device)
    from .sac import actor_from_spec as stochastic_actor
    return stochastic_actor(spec, device=device)


def actor_action(actor, observation, deterministic=False):
    # TensorDict deterministic actors and TanhNormal probabilistic actors share
    # the observation/action contract; only the latter sample a distribution.
    from .sac import actor_action as action
    return action(actor, observation, deterministic=deterministic)
