def actor_loss(
    self,
    curr_action_dist,
    prev_action_dist,
    logp_ratio,
    advantages,
    curr_entropy,
    mean_kl_loss,
    reduce_mean_valid: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Compute the actor (policy) portion of the PPO loss."""
    # Surrogate clipped objective.
    surrogate_loss = torch.min(
        advantages * logp_ratio,
        advantages * torch.clamp(
            logp_ratio, 1 - self.config["clip_param"], 1 + self.config["clip_param"]
        ),
    )

    # The policy loss term is the negative surrogate (to maximize the surrogate,
    # we minimize the negative).
    # Add entropy penalty to encourage exploration.
    actor_loss = reduce_mean_valid(-surrogate_loss - self.entropy_coeff * curr_entropy)

    # Add KL penalty if required.
    if self.config["kl_coeff"] > 0.0:
        actor_loss += self.kl_coeff * mean_kl_loss

    return actor_loss


def critic_loss(
    self,
    value_fn_out: torch.Tensor,
    value_targets: torch.Tensor,
    reduce_mean_valid: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """Compute the critic (value) portion of the PPO loss."""
    if self.config["use_critic"]:
        vf_loss = torch.pow(value_fn_out - value_targets, 2.0)
        vf_loss_clipped = torch.clamp(vf_loss, 0, self.config["vf_clip_param"])
        mean_vf_loss = reduce_mean_valid(vf_loss_clipped)
        return self.config["vf_loss_coeff"] * mean_vf_loss, mean_vf_loss
    else:
        # If critic is not used, return zero loss.
        zero = torch.tensor(0.0, device=value_fn_out.device)
        return zero, zero


def loss(
    self,
    model: ModelV2,
    dist_class: Type[ActionDistribution],
    train_batch: SampleBatch,
) -> Union[TensorType, List[TensorType]]:
    """Compute loss for Proximal Policy Objective using separate actor/critic losses."""

    logits, state = model(train_batch)
    curr_action_dist = dist_class(logits, model)

    # RNN case: Mask away 0-padded chunks at the end of time axis.
    if state:
        B = len(train_batch[SampleBatch.SEQ_LENS])
        max_seq_len = logits.shape[0] // B
        mask = sequence_mask(
            train_batch[SampleBatch.SEQ_LENS],
            max_seq_len,
            time_major=model.is_time_major(),
        )
        mask = torch.reshape(mask, [-1])
        num_valid = torch.sum(mask)

        def reduce_mean_valid(t):
            return torch.sum(t[mask]) / num_valid
    else:
        # non-RNN case: No masking.
        reduce_mean_valid = torch.mean

    prev_action_dist = dist_class(train_batch[SampleBatch.ACTION_DIST_INPUTS], model)

    logp_ratio = torch.exp(
        curr_action_dist.logp(train_batch[SampleBatch.ACTIONS])
        - train_batch[SampleBatch.ACTION_LOGP]
    )

    # KL loss (if needed).
    if self.config["kl_coeff"] > 0.0:
        action_kl = prev_action_dist.kl(curr_action_dist)
        mean_kl_loss = reduce_mean_valid(action_kl)
        warn_if_infinite_kl_divergence(self, mean_kl_loss)
    else:
        mean_kl_loss = torch.tensor(0.0, device=logp_ratio.device)

    curr_entropy = curr_action_dist.entropy()
    mean_entropy = reduce_mean_valid(curr_entropy)

    # Compute value function loss.
    if self.config["use_critic"]:
        value_fn_out = model.value_function()
        vf_loss_term, mean_vf_loss = self.critic_loss(
            value_fn_out,
            train_batch[Postprocessing.VALUE_TARGETS],
            reduce_mean_valid
        )
    else:
        value_fn_out = torch.tensor(0.0).to(logp_ratio.device)
        vf_loss_term, mean_vf_loss = torch.tensor(0.0).to(logp_ratio.device), torch.tensor(0.0).to(logp_ratio.device)

    # Compute actor (policy) loss.
    actor_loss_term = self.actor_loss(
        curr_action_dist,
        prev_action_dist,
        logp_ratio,
        train_batch[Postprocessing.ADVANTAGES],
        curr_entropy,
        mean_kl_loss,
        reduce_mean_valid
    )

    # Combine losses if needed (for reference).
    # total_loss = actor_loss_term + vf_loss_term

    # Here, we return both separately so the caller could optimize them separately if desired.
    # If you still want a total_loss, you can add them here.
    total_loss = actor_loss_term + vf_loss_term

    # Store stats.
    model.tower_stats["total_loss"] = total_loss
    model.tower_stats["mean_policy_loss"] = reduce_mean_valid(-torch.min(
        train_batch[Postprocessing.ADVANTAGES] * logp_ratio,
        train_batch[Postprocessing.ADVANTAGES] * torch.clamp(
            logp_ratio, 1 - self.config["clip_param"], 1 + self.config["clip_param"]
        )
    ))
    model.tower_stats["mean_vf_loss"] = mean_vf_loss
    model.tower_stats["vf_explained_var"] = explained_variance(
        train_batch[Postprocessing.VALUE_TARGETS], value_fn_out
    )
    model.tower_stats["mean_entropy"] = mean_entropy
    model.tower_stats["mean_kl_loss"] = mean_kl_loss

    # Return separate actor and critic losses if desired. For compatibility,
    # you could return a tuple or a dict.
    return total_loss  # or (actor_loss_term, vf_loss_term)
