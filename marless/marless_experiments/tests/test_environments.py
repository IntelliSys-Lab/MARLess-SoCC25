"""Tests for environment factory."""
import pytest
from argparse import Namespace

pytest.importorskip("pettingzoo")
from marless_experiments.environments import get_env_creator, SUPPORTED_ENVIRONMENTS


class TestGetEnvCreator:
    def test_supported_environments_list(self):
        assert 'simple_spread' in SUPPORTED_ENVIRONMENTS
        assert 'simple_adversary' in SUPPORTED_ENVIRONMENTS
        assert 'smac' in SUPPORTED_ENVIRONMENTS

    def test_simple_spread_returns_callable(self):
        args = Namespace(env='simple_spread', num_agents=3, parallel=False)
        creator = get_env_creator(args)
        assert callable(creator)

    def test_simple_adversary_returns_callable(self):
        args = Namespace(env='simple_adversary', num_agents=2, parallel=False)
        creator = get_env_creator(args)
        assert callable(creator)

    def test_parallel_flag_works(self):
        args_seq = Namespace(env='simple_spread', num_agents=3, parallel=False)
        args_par = Namespace(env='simple_spread', num_agents=3, parallel=True)
        creator_seq = get_env_creator(args_seq)
        creator_par = get_env_creator(args_par)
        assert callable(creator_seq)
        assert callable(creator_par)

    def test_unknown_env_raises_error(self):
        args = Namespace(env='unknown_env', num_agents=2, parallel=False)
        with pytest.raises(ValueError, match="Unknown environment"):
            get_env_creator(args)

    def test_error_message_includes_supported_envs(self):
        args = Namespace(env='bad_env', num_agents=2, parallel=False)
        with pytest.raises(ValueError, match="Supported"):
            get_env_creator(args)
