"""Tests for config constants."""
import pytest
from marless_experiments.config import (
    NETWORK_HIDDEN_SIZES_DEFAULT,
    NETWORK_HIDDEN_SIZES_SMAC,
    REPLAY_BUFFER_CAPACITY_DEFAULT,
    REPLAY_BUFFER_CAPACITY_SMAC,
    REPLAY_BUFFER_CAPACITY_VDN,
    REPLAY_BUFFER_ALPHA,
    REPLAY_BUFFER_BETA,
    SLIDING_WINDOW_SIZE,
    INITIAL_NUM_POLICY,
    ADVERSARY_AGENT_PREFIX,
    RedisKeys,
    get_experiment_config,
)


class TestNetworkSizes:
    def test_default_network_has_two_layers(self):
        assert len(NETWORK_HIDDEN_SIZES_DEFAULT) == 2

    def test_smac_network_has_two_layers(self):
        assert len(NETWORK_HIDDEN_SIZES_SMAC) == 2

    def test_smac_network_is_larger(self):
        assert sum(NETWORK_HIDDEN_SIZES_SMAC) > sum(NETWORK_HIDDEN_SIZES_DEFAULT)


class TestReplayBufferConfig:
    def test_smac_buffer_larger_than_default(self):
        assert REPLAY_BUFFER_CAPACITY_SMAC > REPLAY_BUFFER_CAPACITY_DEFAULT

    def test_alpha_in_valid_range(self):
        assert 0 < REPLAY_BUFFER_ALPHA <= 1

    def test_beta_in_valid_range(self):
        assert 0 < REPLAY_BUFFER_BETA <= 1

    def test_vdn_buffer_capacity_positive(self):
        assert REPLAY_BUFFER_CAPACITY_VDN > 0


class TestTrainingConstants:
    def test_sliding_window_size_positive(self):
        assert SLIDING_WINDOW_SIZE > 0

    def test_initial_num_policy_positive(self):
        assert INITIAL_NUM_POLICY > 0

    def test_adversary_prefix_is_string(self):
        assert isinstance(ADVERSARY_AGENT_PREFIX, str)
        assert len(ADVERSARY_AGENT_PREFIX) > 0


class TestRedisKeys:
    def test_keys_have_marless_prefix(self):
        assert RedisKeys.NO_SCALING.startswith('marless:')
        assert RedisKeys.POLICY_TO_AGENT.startswith('marless:')
        assert RedisKeys.NUM_ACTOR.startswith('marless:')


class TestGetExperimentConfig:
    def test_returns_dict_with_required_keys(self):
        config = get_experiment_config('PPO', 'simple_spread')
        assert 'lr' in config
        assert 'tolerant' in config
        assert 'beta' in config
        assert 'gamma' in config

    def test_ppo_simple_spread_uses_specific_config(self):
        config = get_experiment_config('PPO', 'simple_spread')
        assert config['gamma'] == 0.1

    def test_ppo_simple_adversary_uses_specific_config(self):
        config = get_experiment_config('PPO', 'simple_adversary')
        assert config['gamma'] == 0.1

    def test_unknown_combo_uses_defaults(self):
        config = get_experiment_config('UNKNOWN', 'unknown_env')
        assert config['tolerant'] == 10
        assert config['beta'] == 0.5

    def test_smac_task_overrides_env(self):
        config = get_experiment_config('PPO', 'smac', '8m')
        assert config['gamma'] == -1
