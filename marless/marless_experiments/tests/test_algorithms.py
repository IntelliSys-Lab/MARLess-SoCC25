"""Tests for algorithm factory."""
import pytest

pytest.importorskip("ray")
from marless_experiments.algorithms import (
    SUPPORTED_ALGORITHMS,
    _get_network_hidden_sizes,
    _get_replay_buffer_capacity,
)
from marless_experiments.config import (
    NETWORK_HIDDEN_SIZES_DEFAULT,
    NETWORK_HIDDEN_SIZES_SMAC,
    REPLAY_BUFFER_CAPACITY_DEFAULT,
    REPLAY_BUFFER_CAPACITY_SMAC,
)


class TestSupportedAlgorithms:
    def test_ppo_supported(self):
        assert 'PPO' in SUPPORTED_ALGORITHMS

    def test_dqn_supported(self):
        assert 'DQN' in SUPPORTED_ALGORITHMS

    def test_mappo_supported(self):
        assert 'MAPPO' in SUPPORTED_ALGORITHMS

    def test_vdn_supported(self):
        assert 'VDN' in SUPPORTED_ALGORITHMS


class TestGetNetworkHiddenSizes:
    def test_smac_returns_smac_sizes(self):
        result = _get_network_hidden_sizes('smac')
        assert result == NETWORK_HIDDEN_SIZES_SMAC

    def test_non_smac_returns_default_sizes(self):
        result = _get_network_hidden_sizes('simple_spread')
        assert result == NETWORK_HIDDEN_SIZES_DEFAULT

    def test_other_env_returns_default(self):
        result = _get_network_hidden_sizes('simple_adversary')
        assert result == NETWORK_HIDDEN_SIZES_DEFAULT


class TestGetReplayBufferCapacity:
    def test_smac_returns_smac_capacity(self):
        result = _get_replay_buffer_capacity('smac')
        assert result == REPLAY_BUFFER_CAPACITY_SMAC

    def test_non_smac_returns_default_capacity(self):
        result = _get_replay_buffer_capacity('simple_spread')
        assert result == REPLAY_BUFFER_CAPACITY_DEFAULT
