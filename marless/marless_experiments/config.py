NETWORK_HIDDEN_SIZES_DEFAULT = [64, 64]
NETWORK_HIDDEN_SIZES_SMAC = [128, 256]

REPLAY_BUFFER_CAPACITY_DEFAULT = 60000
REPLAY_BUFFER_CAPACITY_SMAC = 600000
REPLAY_BUFFER_CAPACITY_VDN = 600000

REPLAY_BUFFER_ALPHA = 0.6
REPLAY_BUFFER_BETA = 0.4

# Training loop constants
SLIDING_WINDOW_SIZE = 10
INITIAL_NUM_POLICY = 2
BOOST_SCORE_WEIGHT = 1

# Agent type constants
ADVERSARY_AGENT_PREFIX = 'adversary'

# Redis key constants
class RedisKeys:
    NO_SCALING = 'marless:no_scaling'
    POLICY_TO_AGENT = 'marless:policy_to_agent'
    NUM_ACTOR = 'marless:num_actor'


IPPOSimpleSpreadConfig = {
    'lr': 5e-4,
    'tolerant': 10,
    'beta': 0.5,
    'gamma': 0.1,
}

IPPOSimpleAdversaryConfig = {
    'lr': 5e-4,
    'tolerant': 10,
    'beta': 0.5,
    'gamma': 0.1,
}

IPPO_8M_Config = {
    'lr': 5e-4,
    'tolerant': 10,
    'beta': -1,
    'gamma': -1,
    'num_policy': 3
}

IPPO_3S5Z_Config = {
    'lr': 5e-4,
    'tolerant': 10,
    'beta': -1,
    'gamma': -1,
    'num_policy': 3
}

IDQNSimpleSpreadConfig = {
    'lr': 3e-4,
    'tolerant': 10,
    'beta': 0.5,
    'gamma': 0.1,
}

IDQNSimpleAdversaryConfig = {
    'lr': 3e-4,
    'tolerant': 10,
    'beta': 0.5,
    'gamma': -0.1,
}

IDQN_8M_Config = {
    'lr': 5e-4,
    'tolerant': 10,
    'beta': -1,
    'gamma': -1,
    'num_policy': 3
}

IDQN_3S5Z_Config = {
    'lr': 5e-4,
    'tolerant': 10,
    'beta': -1,
    'gamma': -1,
    'num_policy': 3
}

MAPPOSimpleSpreadConfig = {
    'lr': 5e-4,
    'tolerant': 10,
    'beta': 0.5,
    'gamma': 0.1,
}

MAPPOSimpleAdversaryConfig = {
    'lr': 5e-4,
    'tolerant': 10,
    'beta': 0.5,
    'gamma': 0.1,
}

MAPPO_8M_Config = {
    'lr': 5e-4,
    'tolerant': 10,
    'beta': -1,
    'gamma': -1,
    'num_policy': 3
}

MAPPO_3S5Z_Config = {
    'lr': 5e-4,
    'tolerant': 10,
    'beta': -1,
    'gamma': -1,
    'num_policy': 3
}

VDNSimpleSpreadConfig = {
    'lr': 3e-5,
}

VDN_8M_Config = {
    'lr': 5e-4,
    'start_scaling': 10
}

VDN_3S5Z_Config = {
    'lr': 5e-4,
}

# Default config values
DEFAULT_CONFIG = {
    'lr': 5e-5,
    'tolerant': 10,
    'beta': 0.5,
    'gamma': 0.1,
}

# Config mapping by algorithm and environment
_CONFIG_MAP = {
    ('PPO', 'simple_spread'): IPPOSimpleSpreadConfig,
    ('PPO', 'simple_adversary'): IPPOSimpleAdversaryConfig,
    ('PPO', '8m'): IPPO_8M_Config,
    ('PPO', '3s5z'): IPPO_3S5Z_Config,
    ('DQN', 'simple_spread'): IDQNSimpleSpreadConfig,
    ('DQN', 'simple_adversary'): IDQNSimpleAdversaryConfig,
    ('DQN', '8m'): IDQN_8M_Config,
    ('DQN', '3s5z'): IDQN_3S5Z_Config,
    ('MAPPO', 'simple_spread'): MAPPOSimpleSpreadConfig,
    ('MAPPO', 'simple_adversary'): MAPPOSimpleAdversaryConfig,
    ('MAPPO', '8m'): MAPPO_8M_Config,
    ('MAPPO', '3s5z'): MAPPO_3S5Z_Config,
    ('VDN', 'simple_spread'): VDNSimpleSpreadConfig,
    ('VDN', '8m'): VDN_8M_Config,
    ('VDN', '3s5z'): VDN_3S5Z_Config,
}


def get_experiment_config(algo: str, env: str, task: str = None) -> dict:
    key = (algo, task if task else env)
    config = _CONFIG_MAP.get(key, DEFAULT_CONFIG)
    return {**DEFAULT_CONFIG, **config}
