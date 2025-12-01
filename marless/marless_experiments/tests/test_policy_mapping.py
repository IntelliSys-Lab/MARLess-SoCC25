"""Tests for policy mapping functions."""
import pytest
from marless.policy_mapping import no_sharing_fn, static_sharing_fn, get_policy_mapping_fn


class TestNoSharingFn:
    def test_returns_agent_id_with_policy_suffix(self):
        assert no_sharing_fn("agent_0") == "agent_0_policy"
        assert no_sharing_fn("agent_1") == "agent_1_policy"
        assert no_sharing_fn("adversary_0") == "adversary_0_policy"

    def test_ignores_episode_and_worker_params(self):
        assert no_sharing_fn("agent_0", episode=None, worker=None) == "agent_0_policy"
        assert no_sharing_fn("agent_0", episode="dummy", worker="dummy") == "agent_0_policy"


class TestStaticSharingFn:
    def test_returns_prefix_sharing_policy(self):
        assert static_sharing_fn("agent_0", None, None) == "agent_sharing_policy"
        assert static_sharing_fn("agent_1", None, None) == "agent_sharing_policy"
        assert static_sharing_fn("adversary_0", None, None) == "adversary_sharing_policy"

    def test_groups_agents_by_prefix(self):
        policy_0 = static_sharing_fn("agent_0", None, None)
        policy_1 = static_sharing_fn("agent_1", None, None)
        policy_2 = static_sharing_fn("agent_2", None, None)
        assert policy_0 == policy_1 == policy_2

    def test_different_prefixes_map_to_different_policies(self):
        agent_policy = static_sharing_fn("agent_0", None, None)
        adversary_policy = static_sharing_fn("adversary_0", None, None)
        assert agent_policy != adversary_policy


class TestGetPolicyMappingFn:
    def test_no_sharing_mode(self):
        result = get_policy_mapping_fn(None, "simple_spread", "no_sharing")
        assert len(result) == 1
        assert result[0]("agent_0", None, None) == "agent_0_policy"

    def test_static_sharing_mode(self):
        result = get_policy_mapping_fn(None, "simple_spread", "static_sharing")
        assert len(result) == 1
        assert result[0]("agent_0", None, None) == "agent_sharing_policy"

    def test_dynamic_sharing_mode_returns_two_functions(self):
        result = get_policy_mapping_fn(None, "simple_spread", "dynamic_sharing")
        assert len(result) == 2
        assert result[0]("agent_0", None, None) == "agent_0_policy"
        assert result[1]("agent_0", None, None) == "agent_sharing_policy"

    def test_invalid_mode_raises_error(self):
        with pytest.raises(ValueError, match="Unknown sharing mode"):
            get_policy_mapping_fn(None, "simple_spread", "invalid_mode")
