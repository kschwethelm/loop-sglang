from typing import Any

from huggingface_hub.dataclasses import strict
from transformers import PretrainedConfig


@strict
class HuginnConfig(PretrainedConfig):
    """Configuration of Huginn, whose prelude, recurrent core, and coda layers are stacked in order.

    The fields follow the Loop-SGLang Hugging Face fork of Huginn-0125, which renames the original Raven fields.
    The defaults describe Huginn-0125.
    Transformers runs the `validate_*` checks when the config is created and checks field types on assignment.
    """

    model_type = "huginn_raven"
    default_theta = 50_000.0

    vocab_size: int = 65536
    hidden_size: int = 5280
    intermediate_size: int = 17920
    num_hidden_layers: int = 8
    num_attention_heads: int = 55
    num_key_value_heads: int | None = None
    # None uses hidden_size // num_attention_heads.
    head_dim: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 4096
    rms_norm_eps: float | int = 1e-6
    rope_parameters: dict | None = None
    # Huginn rotates interleaved pairs of channels.
    rope_is_neox: bool = False
    tie_word_embeddings: bool = True
    # The query/key/value projection bias, and the bias of the other linear layers.
    attention_bias: bool = True
    bias: bool = False
    num_prelude_layers: int = 2
    num_core_layers: int = 4
    num_coda_layers: int = 2
    # The default number of recurrent steps.
    loop_steps: int = 16
    # How the recurrent state starts: "zero", or random with the standard deviation in init_values.
    state_init: str = "like-init"
    init_values: dict[str, float | int] | None = None
    # Training statistics of the recurrent depth.
    effective_expected_depth: int | None = None
    mean_backprop_depth: int | None = None
    pad_token_id: int | None = 65509
    bos_token_id: int | None = 65504
    eos_token_id: int | list[int] | None = 65505

    def __post_init__(self, **kwargs: Any) -> None:
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.init_values is None:
            self.init_values = {
                "embed_scale": 72.6636084983398,
                "embedding": 0.008703882797784892,
                "out_proj": 0.0005356869554443541,
                "std": 0.008703882797784892,
            }
        super().__post_init__(**kwargs)

    def validate_architecture(self) -> None:
        super().validate_architecture()
        if (
            self.num_prelude_layers + self.num_core_layers + self.num_coda_layers
            != self.num_hidden_layers
        ):
            raise ValueError("Huginn prelude, core, and coda layers must sum to num_hidden_layers")
        if self.init_values is None or not {"embed_scale", "std"} <= self.init_values.keys():
            raise ValueError("Huginn init_values must define embed_scale and std")
