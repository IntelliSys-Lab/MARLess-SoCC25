import copy
import math
import time
from marless.scalable_actors.pyhessian.hessian import hessian
from marless.utils.tracing import marless_tracing
import numpy as np

from ray.rllib.policy.policy import Policy, PolicyState
from statsmodels.stats.weightstats import DescrStatsW
import ray


def estimate_hessian_density(
    model,
    criterion,
    dist_class,
    estimate_batch,
    device,
    policy
):
    # with marless_tracing('AgentLearner:calculating_hessian_eigen:eval_hessian:estimate_hessian_density:construct_hessian', start=time.time()):
    hes = hessian(
        model=model,
        criterion=criterion,
        dist_class=dist_class,
        estimate_batch=estimate_batch,
        device=device,
        policy=policy
    )
    # with marless_tracing('AgentLearner:calculating_hessian_eigen:eval_hessian:estimate_hessian_density:get_eigen', start=time.time()):
    eigen_list_full, weight_list_full = hes.density(iter=100)

    def density_generate(
        eigenvalues,
        weights,
        num_bins=10000,
        sigma_squared=1e-5,
        overhead=0.01
    ):
        eigenvalues = np.array(eigenvalues)
        weights = np.array(weights)

        lambda_max = np.mean(np.max(eigenvalues, axis=1), axis=0) + overhead
        lambda_min = np.mean(np.min(eigenvalues, axis=1), axis=0) - overhead

        grids = np.linspace(lambda_min, lambda_max, num=num_bins)
        sigma = sigma_squared * max(1, (lambda_max - lambda_min))

        num_runs = eigenvalues.shape[0]
        density_output = np.zeros((num_runs, num_bins))

        for i in range(num_runs):
            for j in range(num_bins):
                x = grids[j]
                tmp_result = gaussian(eigenvalues[i, :], x, sigma)
                density_output[i, j] = np.sum(tmp_result * weights[i, :])
        density = np.mean(density_output, axis=0)
        normalization = np.sum(density) * (grids[1] - grids[0])
        density = density / normalization
        return density, grids

    def gaussian(x, x0, sigma_squared):
        return np.exp(-(x0 - x)**2 / (2.0 * sigma_squared)) / np.sqrt(2 * np.pi * sigma_squared)
    # with marless_tracing('AgentLearner:calculating_hessian_eigen:eval_hessian:estimate_hessian_density:density_generate', start=time.time()):
    density, grids = density_generate(eigen_list_full, weight_list_full)
    return grids, density


def eval_hessian(
    policy_state: Policy,
    estimate_batch,
    device='cpu'
):
    # Deep copy the policy first
    policy_state_cp = copy.deepcopy(policy_state)
    policy = Policy.from_state(policy_state_cp)
    print(device)
    # Compute eigenvalue density of Hessian
    # with marless_tracing('AgentLearner:calculating_hessian_eigen:eval_hessian:estimate_hessian_density', start=time.time()):
    eigenvalue_list, density_list = estimate_hessian_density(
        model=policy.model,
        criterion=policy.loss,
        dist_class=policy.dist_class,
        estimate_batch=estimate_batch,
        device=device,
        policy=policy
    )
    # with marless_tracing('AgentLearner:calculating_hessian_eigen:eval_hessian:further_calculation', start=time.time()):
    eigenvalue_list = np.real(eigenvalue_list)
    density_list = np.real(density_list)
    dsw = DescrStatsW(eigenvalue_list, density_list)
    hessian_eigen_cv = abs(dsw.std / dsw.mean)
    hessian_eigen_ratio = - max(eigenvalue_list) / min(eigenvalue_list)

    # Reload policy state
    # policy.set_state(policy_state_cp)

    return hessian_eigen_cv, hessian_eigen_ratio


@ray.remote
def remote_eval_hessian(
    policy_state: Policy,
    estimate_batch,
    device='cpu'
):
    return eval_hessian(policy_state, estimate_batch, device)[1]


def compute_boost_score(ratio_history):
    if len(ratio_history) > 1:
        # Min-max normalization
        R_max = np.max(ratio_history)
        R_min = np.min(ratio_history)
        R = ratio_history[-1]
        boost_score = (R - R_min) / (R_max - R_min)
    else:
        boost_score = 1.0
    return boost_score


def compute_boost_score_by_policy(ratio_dict: dict[str, list[str]], decay: float):
    policy_scores = {}
    for policy_id, ratio_history in ratio_dict.items():
        policy_scores[policy_id] = compute_boost_score(ratio_history) * decay

    print(policy_scores)
    return policy_scores


def compute_final_actor_num(policy_to_agent: dict, policy_scores: dict[str, float], max_num: int, min_num: int, beta: float = 0.5):
    actor_num_list = []
    for policy_id, policy_score in policy_scores.items():
        actor_num = policy_score * max_num

        # agent_num = len(policy_to_agent[policy_id])
        # actor_num = actor_num // agent_num
        try:
            actor_num = max(actor_num, min_num)
            actor_num = min(actor_num, max_num)

            actor_num_list.append(actor_num)
        except:
            print(actor_num, min_num, max_num)

    final_actor_num = sum(actor_num_list) // len(actor_num_list)
    if final_actor_num >= beta * (max_num - min_num):
        final_actor_num = max(actor_num_list)
    # elif final_actor_num <= 0.3 * (max_num - min_num):
    #     final_actor_num = min(actor_num_list)
    # final_actor_num = max(actor_num_list)

    print('actor_num_list', actor_num_list)

    return max(int(final_actor_num), 1)
