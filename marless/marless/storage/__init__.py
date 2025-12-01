import pickle
from time import sleep
import cloudpickle
from ray.rllib.utils.typing import PolicyState
import redis
import os

# redis_address = os.environ.get('MARLESS_REDIS_ADDRESS') or '172.31.14.4'
redis_address = os.environ.get('MARLESS_REDIS_ADDRESS') or 'localhost'
redis_db = os.environ.get('MARLESS_REDIS_DB') or 0
redis_pwd = os.environ.get('MARLESS_REDIS_PWD') or '123321'


def get_redis_connection():
    # return redis.Redis(host=redis_address, port=6379, db=redis_db, password=redis_pwd)
    return redis.Redis(host=redis_address, port=6379, db=redis_db)


def get_policy_state(redis, policy_id):
    return pickle.loads(redis.get('marless:policy:policy_state:' + policy_id))


def set_policy_state(redis, policy_id, state: PolicyState):
    return redis.set('marless:policy:policy_state:' + policy_id,
                     cloudpickle.dumps(state))


def add_trajectories(redis: redis.Redis, samples):
    print('adding trajectories to redis...')
    return redis.rpush('marless:trajectories', pickle.dumps(samples))


def get_all_trajectories(redis):
    # print(f"trajectories length: {redis.llen('trajectories')}")
    return [pickle.loads(_) for _ in redis.lrange('marless:trajectories', 0, -1)]


def clear_trajectories(redis):
    return redis.ltrim('marless:trajectories', 1, 0)


def add_profiling_trace(redis, name, start_time, end_time, mem_usage):
    return redis.rpush(f'marless:tracing', pickle.dumps((name, start_time, end_time, mem_usage)))


def clear_profiling_traces(redis):
    return redis.ltrim('marless:tracing', 1, 0)


def get_all_traces(redis):
    return [pickle.loads(_) for _ in redis.lrange('marless:tracing', 0, -1)]


def add_eigen_ratio(redis, policy_id, eigen_ratio):
    return redis.set(f'marless:eigen_ratio:{policy_id}', str(eigen_ratio))


def get_eigen_ratio(redis, policy_id):
    return redis.get(f'marless:eigen_ratio:{policy_id}')


def set_agent_to_index(redis, agents):
    agent_to_index = {}
    for idx, agent in enumerate(agents):
        agent_to_index[agent] = idx
    redis.set('marless:agent_to_index', pickle.dumps(agent_to_index))


def get_agent_to_index(redis):
    agent_to_index = redis.get('marless:agent_to_index')
    if agent_to_index:
        return pickle.loads(agent_to_index)
    else:
        return None


def set_agent_similarity(redis, agents, kl_matrix):
    redis.set('marless:agent_similarity', pickle.dumps((agents, kl_matrix)))


def get_agent_similarity(redis):
    # while not get_similarity_status(redis):
    #     print('wating for silimarity computation...')
    #     sleep(0.1)
    if redis.get('marless:agent_similarity'):
        (agents, kl_matrix) = pickle.loads(redis.get('marless:agent_similarity'))
        return agents, kl_matrix
    else:
        return None, None


def get_similarity_status(redis):
    return int(redis.get('marless:similarity_status')) if redis.get('marless:similarity_status') else None


def set_similarity_status(redis, status):
    # 1 means ready
    # 0 means processing
    return redis.set('marless:similarity_status', status)
    # r = get_redis_connection()

    # t = r.lrange('trajectories',0,-1)
    # for _ in t:
    #     print(pickle.loads(_))

    # r.ltrim('test', 0, 0)

    # for _ in range(5):
    #     r.rpush('test', _)

    # print(r.lrange('test', 0, -1))

    # for _ in range(6):
    #     print(r.lpop('test'))
