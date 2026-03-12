import math

import torch
import torch.nn.functional as F

from transformers.models.llama.modeling_llama import repeat_kv


class LookaheadKVCluster:
    def __init__(
        self,
        lookahead_size=32,
        window_size=32,
        max_capacity_prompt=128,
        kernel_size=5,
        pooling="mean",
        reduction="mean",
    ):
        self.lookahead_size = lookahead_size
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.reduction = reduction

    def reset(
        self,
        lookahead_size=8,
        window_size=32,
        max_capacity_prompt=128,
        kernel_size=5,
        pooling="mean",
        reduction="mean",
    ):
        self.lookahead_size = lookahead_size
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.reduction = reduction

    def update_kv(
        self,
        key_states,
        query_states,
        value_states,
        attention_mask,
        num_key_value_groups,
    ):
        # Divide projection states
        query_states_l = query_states[:, :, -self.lookahead_size :, :]
        key_states_l = key_states[:, :, -self.lookahead_size :, :]

        key_states_o = key_states[:, :, : -self.lookahead_size, :]
        value_states_o = value_states[:, :, : -self.lookahead_size, :]

        # Get shape info
        bsz, num_heads, lookahead_size, head_dim = query_states_l.shape
        _, num_kv_heads, seq_len, _ = key_states_o.shape
        if seq_len < self.max_capacity_prompt:
            return key_states_o, value_states_o
        else:
            # For proper attention score calculation we need the full key states (prompt key states + lookahead key states)
            key_states_all = torch.cat([key_states_o, key_states_l], dim=-2)

            # Make it per kv head instead of per head to use with GQA
            num_queries_in_group = num_heads // num_kv_heads
            key_states_repeat = repeat_kv(key_states_all, num_queries_in_group)

            attn_weights = torch.matmul(
                query_states_l, key_states_repeat.transpose(2, 3)
            ) / math.sqrt(head_dim)
            mask = torch.full(
                (lookahead_size, lookahead_size),
                torch.finfo(attn_weights.dtype).min,
                device=attn_weights.device,
            )
            mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
            mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
            mask = mask.to(attn_weights.device)
            attention_mask = mask[None, None, :, :]
            attn_weights[:, :, -lookahead_size:, -lookahead_size:] += attention_mask

            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
                query_states_l.dtype
            )
            attn_weights_sum = attn_weights[
                :, :, -lookahead_size:, :-lookahead_size
            ].sum(dim=-2)

            # Reduce over each KV group for GQA
            if self.reduction == "mean":
                attn_weights_sum = attn_weights_sum.view(
                    (bsz, num_kv_heads, num_queries_in_group, -1)
                ).mean(dim=-2)
            elif self.reduction == "max":
                attn_weights_sum = (
                    attn_weights_sum.view((bsz, num_kv_heads, num_queries_in_group, -1))
                    .max(dim=-2)
                    .values
                )
            else:
                raise ValueError("Reduction method not supported")

            # Apply 1D pooling
            if self.pooling == "avgpool":
                attn_cache = F.avg_pool1d(
                    attn_weights_sum,
                    kernel_size=self.kernel_size,
                    padding=self.kernel_size // 2,
                    stride=1,
                )
            elif self.pooling == "maxpool":
                attn_cache = F.max_pool1d(
                    attn_weights_sum,
                    kernel_size=self.kernel_size,
                    padding=self.kernel_size // 2,
                    stride=1,
                )
            else:
                raise ValueError("Pooling method not supported")

            indices = attn_cache.topk(self.max_capacity_prompt, dim=-1).indices
            indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
            key_states_compress = key_states_o.gather(dim=2, index=indices)
            value_states_compress = value_states_o.gather(dim=2, index=indices)

            return key_states_compress, value_states_compress


def init_lookaheadkv_cluster(self):
    for attr in [
        "lookahead_size",
        "max_capacity_prompt",
        "kernel_size",
        "pooling",
        "reduction",
    ]:
        if not hasattr(self.config, attr):
            raise ValueError(f"Config does not contain attribute: {attr}")

    self.lookaheadkv_cluster = LookaheadKVCluster(
        lookahead_size=self.config.lookahead_size,
        max_capacity_prompt=self.config.max_capacity_prompt,
        kernel_size=self.config.kernel_size,
        pooling=self.config.pooling,
        reduction=self.config.reduction,
    )
