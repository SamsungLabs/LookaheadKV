import transformers

from .llama_utils import (
    LlamaModelLookaheadKV,
    LlamaAttentionLookaheadKV,
    LlamaMLPLookaheadKV,
)
from .qwen3_utils import (
    Qwen3ModelLookaheadKV,
    Qwen3AttentionLookaheadKV,
    Qwen3MLPLookaheadKV,
)


def patch_model_lookaheadkv():
    """
    Patch the model config for LookaheadKV.
    """

    transformers.models.llama.modeling_llama.LlamaAttention = LlamaAttentionLookaheadKV
    transformers.models.qwen3.modeling_qwen3.Qwen3Attention = Qwen3AttentionLookaheadKV
    transformers.models.llama.modeling_llama.LlamaMLP = LlamaMLPLookaheadKV
    transformers.models.qwen3.modeling_qwen3.Qwen3MLP = Qwen3MLPLookaheadKV
    transformers.models.llama.modeling_llama.LlamaModel = LlamaModelLookaheadKV
    transformers.models.qwen3.modeling_qwen3.Qwen3Model = Qwen3ModelLookaheadKV


def set_config_lookaheadkv(config, args: dict):
    """
    Set the model config for LookaheadKV.
    """

    if not hasattr(config, "lookahead_size"):
        print("Config must include lookahead_size, which is the number of lookahead tokens. Set lookahead_size to 32 by default.")
        config.lookahead_size = 32
    
    if not hasattr(config, "lora"):
        print("Config must specify active lora layers. Set lora to all layers by default.")
        config.lora = ["q", "v", "k", "o", "up", "down", "gate"]
    
    if not hasattr(config, "lora_rank"):
        print("Config must specify corresponding lora rank. Set lora_rank to 8 by default.")
        config.lora_rank = 8
    
    assert args.kernel_size % 2 == 1, f"Kernel size must be odd."

    config.max_capacity_prompt = args.max_capacity_prompts
    config.reduction = args.reduction
    config.pooling = args.pooling
    config.kernel_size = args.kernel_size
    config.use_cache = args.use_cache

    return config
