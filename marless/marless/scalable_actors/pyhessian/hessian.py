# *
# @file Different utility functions
# Copyright (c) Zhewei Yao, Amir Gholami
# All rights reserved.
# This file is part of PyHessian library.
#
# PyHessian is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# PyHessian is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with PyHessian.  If not, see <http://www.gnu.org/licenses/>.
# *

import torch
import math
from torch.autograd import Variable
import numpy as np
from ray.rllib.policy.sample_batch import SampleBatch, MultiAgentBatch

from marless.scalable_actors.pyhessian.utils import group_product, group_add, normalization, get_params_grad, hessian_vector_product, orthnormal


class hessian():
    """
    The class used to compute :
        i) the top 1 (n) eigenvalue(s) of the neural network
        ii) the trace of the entire neural network
        iii) the estimated eigenvalue density
    """

    def __init__(self, model, criterion, dist_class, estimate_batch, device, policy):
        """
        model: the model that needs Hessain information
        criterion: the loss function
        data: a single batch of data, including inputs and its corresponding labels
        dataloader: the data loader including bunch of batches of data
        """

        self.model = model.eval()  # make model is in evaluation model
        self.criterion = criterion
        self.dist_class = dist_class
        if isinstance(estimate_batch, MultiAgentBatch):
            self.estimate_batch = estimate_batch.as_sample_batch()
        else:
            self.estimate_batch = estimate_batch
        self.estimate_batch = self.estimate_batch.to_device(device)
        self.device = device
        self.policy = policy

        # pre-processing for single batch case to simplify the computation.
        # if we only compute the Hessian information for a single batch data, we can re-use the gradients.
        try:
            # For PPO-like loss
            loss = self.criterion(self.model, self.dist_class, self.estimate_batch)
        except TypeError:
            # For DQN-like loss
            from marless.centralized_value import JointQPolicy
            if isinstance(self.policy, JointQPolicy):
                # print(self.estimate_batch)
                samples=estimate_batch
                obs_batch, action_mask, env_global_state = self.policy._unpack_observation(
                    samples[SampleBatch.CUR_OBS])
                (next_obs_batch, next_action_mask,
                next_env_global_state) = self.policy._unpack_observation(
                    samples[SampleBatch.NEXT_OBS])
                group_rewards = self.policy._get_group_rewards(samples[SampleBatch.INFOS])

                input_list = [
                    group_rewards, action_mask, next_action_mask,
                    samples[SampleBatch.ACTIONS], samples[SampleBatch.DONES],
                    obs_batch, next_obs_batch
                ]
                if self.policy.has_env_global_state:
                    input_list.extend([env_global_state, next_env_global_state])
                
                from ray.rllib.policy.rnn_sequencing import chop_into_sequences
                output_list, _, seq_lens = \
                    chop_into_sequences(
                        episode_ids=samples[SampleBatch.EPS_ID],
                        unroll_ids=samples[SampleBatch.UNROLL_ID],
                        agent_indices=samples[SampleBatch.AGENT_INDEX],
                        feature_columns=input_list,
                        state_columns=[],  # RNN states not used here
                        max_seq_len=self.policy.config["model"]["max_seq_len"],
                        dynamic_max=True)
                # These will be padded to shape [B * T, ...]
                if self.policy.has_env_global_state:
                    (rew, action_mask, next_action_mask, act, dones, obs, next_obs,
                    env_global_state, next_env_global_state) = output_list
                else:
                    (rew, action_mask, next_action_mask, act, dones, obs,
                    next_obs) = output_list
                B, T = len(seq_lens), max(seq_lens)

                def to_batches(arr, dtype):
                    new_shape = [B, T] + list(arr.shape[1:])
                    return torch.as_tensor(
                        np.reshape(arr, new_shape), dtype=dtype, device=self.device)

                # reduce the scale of reward for small variance. This is also
                # because we copy the global reward to each agent in rllib_env
                rewards = to_batches(rew, torch.float) / self.policy.n_agents
                if self.policy.reward_standardize:
                    rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

                actions = to_batches(act, torch.long)
                obs = to_batches(obs, torch.float).reshape(
                    [B, T, self.policy.n_agents, self.policy.obs_size])
                action_mask = to_batches(action_mask, torch.float)
                next_obs = to_batches(next_obs, torch.float).reshape(
                    [B, T, self.policy.n_agents, self.policy.obs_size])
                next_action_mask = to_batches(next_action_mask, torch.float)
                if self.policy.has_env_global_state:
                    env_global_state = to_batches(env_global_state, torch.float)
                    next_env_global_state = to_batches(next_env_global_state,
                                                    torch.float)

                terminated = to_batches(dones, torch.float).unsqueeze(2).expand(
                    B, T, self.policy.n_agents)

                # Create mask for where index is < unpadded sequence length
                filled = np.reshape(
                    np.tile(np.arange(T, dtype=np.float32), B),
                    [B, T]) < np.expand_dims(seq_lens, 1)
                mask = torch.as_tensor(
                    filled, dtype=torch.float, device=self.device).unsqueeze(2).expand(
                    B, T, self.policy.n_agents)

                # Compute loss
                loss, mask, masked_td_error, chosen_action_qvals, targets = (
                    self.criterion(rewards, actions, terminated, mask, obs, next_obs,
                            action_mask, next_action_mask, env_global_state,
                            next_env_global_state))
            else:
                loss = self.criterion(self.policy, self.model, None, self.estimate_batch)
        loss.backward(create_graph=True)

        # this step is used to extract the parameters from the model
        params, gradsH = get_params_grad(self.model)
        self.params = params
        self.gradsH = gradsH  # gradient used for Hessian computation

    def eigenvalues(self, maxIter=100, tol=1e-3, top_n=1):
        """
        compute the top_n eigenvalues using power iteration method
        maxIter: maximum iterations used to compute each single eigenvalue
        tol: the relative tolerance between two consecutive eigenvalue computations from power iteration
        top_n: top top_n eigenvalues will be computed
        """

        assert top_n >= 1

        device = self.device

        eigenvalues = []
        eigenvectors = []

        computed_dim = 0

        while computed_dim < top_n:
            eigenvalue = None
            v = [torch.randn(p.size()).to(device) for p in self.params
                 ]  # generate random vector
            v = normalization(v)  # normalize the vector

            for i in range(maxIter):
                v = orthnormal(v, eigenvectors)
                self.model.zero_grad()

                Hv = hessian_vector_product(self.gradsH, self.params, v)
                tmp_eigenvalue = group_product(Hv, v).cpu().item()

                v = normalization(Hv)

                if eigenvalue == None:
                    eigenvalue = tmp_eigenvalue
                else:
                    if abs(eigenvalue - tmp_eigenvalue) / (abs(eigenvalue) +
                                                           1e-6) < tol:
                        break
                    else:
                        eigenvalue = tmp_eigenvalue
            eigenvalues.append(eigenvalue)
            eigenvectors.append(v)
            computed_dim += 1

        return eigenvalues, eigenvectors

    def trace(self, maxIter=100, tol=1e-3):
        """
        compute the trace of hessian using Hutchinson's method
        maxIter: maximum iterations used to compute trace
        tol: the relative tolerance
        """

        device = self.device
        trace_vhv = []
        trace = 0.

        for i in range(maxIter):
            self.model.zero_grad()
            v = [
                torch.randint_like(p, high=2, device=device)
                for p in self.params
            ]
            # generate Rademacher random variables
            for v_i in v:
                v_i[v_i == 0] = -1

            Hv = hessian_vector_product(self.gradsH, self.params, v)
            trace_vhv.append(group_product(Hv, v).cpu().item())
            if abs(np.mean(trace_vhv) - trace) / (abs(trace) + 1e-6) < tol:
                return trace_vhv
            else:
                trace = np.mean(trace_vhv)

        return trace_vhv

    def density(self, iter=100, n_v=1):
        """
        Compute estimated eigenvalue density using stochastic Lanczos algorithm (SLQ).

        Parameters:
        - iter: Number of iterations used to compute trace.
        - n_v: Number of SLQ runs (parallelizable).

        Returns:
        - eigen_list_full: List of eigenvalues from all SLQ runs.
        - weight_list_full: List of weights corresponding to the eigenvalues.
        """

        device = self.device

        # Function to run a single SLQ instance
        def lanczos_run():
            # Generate Rademacher random variables and normalize
            v = [torch.randint_like(p, high=2, device=device) for p in self.params]
            for v_i in v:
                v_i[v_i == 0] = -1
            v = normalization(v)

            # Pre-allocate space for Lanczos vectors and scalars
            v_list = [v]
            alpha_list = []
            beta_list = []

            # Pre-allocate tensors for intermediate computations
            w_prime = [torch.zeros_like(p, device=device) for p in self.params]

            for i in range(iter):
                self.model.zero_grad()

                # Compute Hessian-vector product
                w_prime = hessian_vector_product(self.gradsH, self.params, v)

                # Compute alpha
                alpha = group_product(w_prime, v)
                alpha_list.append(alpha.cpu().item())

                if i > 0:
                    # Compute beta
                    beta = torch.sqrt(group_product(w, w))
                    beta_list.append(beta.cpu().item())
                    if beta_list[-1] != 0.:
                        # Orthogonalize to existing Lanczos vectors
                        v = orthnormal(w, v_list)
                        v_list.append(v)
                    else:
                        # Generate a new random vector if reorthogonalization fails
                        w = [torch.randn_like(p, device=device) for p in self.params]
                        v = orthnormal(w, v_list)
                        v_list.append(v)
                else:
                    beta = None  # No beta in the first iteration

                # Update w for the next iteration
                w_tmp = group_add(w_prime, v, alpha=-alpha)
                if i > 0:
                    w = group_add(w_tmp, v_list[-2], alpha=-beta)
                else:
                    w = w_tmp

            # Construct the tridiagonal matrix T
            T = torch.zeros(iter, iter, device=device)
            for i, alpha in enumerate(alpha_list):
                T[i, i] = alpha
                if i < len(alpha_list) - 1:
                    T[i + 1, i] = beta_list[i]
                    T[i, i + 1] = beta_list[i]

            # Eigen-decomposition of T
            a_, b_ = torch.linalg.eig(T)
            eigenvalues = a_.real.cpu().numpy()
            weights = torch.pow(b_.real, 2).cpu().numpy()

            return eigenvalues, weights

        # Parallelize SLQ runs if n_v > 1
        results = [lanczos_run() for _ in range(n_v)]
        eigen_list_full, weight_list_full = zip(*results)

        return list(eigen_list_full), list(weight_list_full)
