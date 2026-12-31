from typing import Any, Literal

from huggingface_hub.dataclasses import strict
from transformers import PretrainedConfig


@strict
class OuroConfig(PretrainedConfig):
    """Configuration of Ouro, a Qwen2-style decoder whose layers run as one recurrent block.

    The fields follow ByteDance's Ouro configuration and the Loop-SGLang Hugging Face forks.
    The defaults describe Ouro-1.4B.
    Transformers runs the `validate_*` checks when the config is created and checks field types on assignment.
    """

    model_type = "ouro"
    keys_to_ignore_at_inference = ["past_key_values"]
    default_theta = 1_000_000.0

    vocab_size: int = 49152
    hidden_size: int = 2048
    intermediate_size: int = 5632
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int | None = 16
    # None uses hidden_size // num_attention_heads.
    head_dim: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 65536
    initializer_range: float | int = 0.02
    rms_norm_eps: float | int = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = False
    rope_parameters: dict | None = None
    use_sliding_window: bool = False
    sliding_window: int | None = None
    max_window_layers: int = 24
    layer_types: list[str] | None = None
    attention_dropout: float | int = 0.0
    pad_token_id: int | None = None
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    # The number of recurrent steps Ouro was trained with.
    total_ut_steps: int = 4
    early_exit_threshold: float | int = 1.0
    # The forks add the exit gate variant and an optional minimum number of recurrent steps.
    exit_gate_type: Literal["early_exit", "lookahead", "preloop"] = "early_exit"
    min_loop_steps: int | None = None

    def __post_init__(self, **kwargs: Any) -> None:
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if not self.use_sliding_window:
            self.sliding_window = None
        if self.layer_types is None:
            self.layer_types = [
                (
                    "sliding_attention"
                    if self.sliding_window is not None and i >= self.max_window_layers
                    else "full_attention"
                )
                for i in range(self.num_hidden_layers)
            ]
        super().__post_init__(**kwargs)

    def validate_layer_type(self) -> None:
        super().validate_layer_type()
        if self.layer_types is not None and "sliding_attention" in self.layer_types:
            raise ValueError("Ouro does not support sliding window attention")

    @property
    def loop_steps(self) -> int:
        return self.total_ut_steps
