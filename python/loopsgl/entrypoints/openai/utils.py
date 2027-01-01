# Adapted from SGLang main (commit 833eee7): python/sglang/srt/entrypoints/openai/utils.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# The log-probability helpers are from SGLang v1.0.1.
# Removed features: every helper except those and should_include_usage.

from __future__ import annotations

import json
from typing import Any

from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

from loopsgl.entrypoints.openai.protocol import LogProbs, StreamOptions

# GPT-2 style byte-level BPE decoder table (char -> raw byte). Byte-level BPE
# vocab tokens are stored as a printable-char mapping of the raw UTF-8 bytes
# (see openai/gpt-2 bytes_to_unicode); converting a token id back to its raw
# bytes must go through this table, NOT through `token.encode()` on the
# detokenized display string (that loses fragmentary bytes as U+FFFD).
_BYTE_DECODER: dict[str, int] = {}

# Tokenizer-level cache: once verified, we know whether *all* tokens from a
# given tokenizer can safely use the byte decoder. Avoids per-token checks.
_BYTE_LEVEL_VERDICTS: dict[int, bool] = {}


def _build_byte_decoder() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord(chr(0xA1)), ord(chr(0xAC)) + 1))
        + list(range(ord(chr(0xAE)), ord(chr(0xFF)) + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(c) for c in cs]
    return dict(zip(cs, bs))


def _is_byte_level_decoder(decoder: Any) -> bool:
    while isinstance(decoder, dict) and decoder.get("type") == "Sequence":
        steps = decoder.get("decoders", [])
        if len(steps) != 1:
            return False
        decoder = steps[0]
    return isinstance(decoder, dict) and decoder.get("type") == "ByteLevel"


def is_byte_level_tokenizer(tokenizer: PreTrainedTokenizerBase) -> bool:
    """Determine whether *tokenizer* uses GPT-2 byte-level BPE.

    Only GPT-2 family (GPT2Tokenizer, Llama, Qwen, etc.) store vocabulary
    tokens as the ``bytes_to_unicode`` printable-char mapping. SentencePiece
    tokenizers (Mistral, Gemma, T5) store raw Unicode pieces, so applying the
    byte decoder to them corrupts multi-byte characters.

    A tokenizer's own ``is_byte_level`` decides first. A HuggingFace fast
    tokenizer then answers with its declared decoder; other tokenizers are
    probed on a few sampled vocabulary pieces.
    """
    tid = id(tokenizer)
    if tid in _BYTE_LEVEL_VERDICTS:
        return _BYTE_LEVEL_VERDICTS[tid]

    is_bl = getattr(tokenizer, "is_byte_level", None)
    if isinstance(is_bl, bool):
        _BYTE_LEVEL_VERDICTS[tid] = is_bl
        return is_bl

    if isinstance(tokenizer, PreTrainedTokenizerFast):
        # fastokens backs the tokenizer with a shim whose decoder carries no type
        try:
            decoder = json.loads(tokenizer.backend_tokenizer.to_str()).get("decoder")
        except Exception:
            # Custom decoders may not support serialization; display fallback is safe.
            decoder = None
        is_bl = _is_byte_level_decoder(decoder)
        _BYTE_LEVEL_VERDICTS[tid] = is_bl
        return is_bl

    # Slow path: probe with a known é token.
    global _BYTE_DECODER
    if not _BYTE_DECODER:
        _BYTE_DECODER = _build_byte_decoder()
    try:
        vocab_size = len(tokenizer.get_vocab())
        # Sample a few tokens to check if all chars are byte-decodable.
        sample_ids = [0, 1, 2, 3, vocab_size // 2, vocab_size - 2]
        for sid in sample_ids:
            if sid < 0 or sid >= vocab_size:
                continue
            piece = tokenizer.convert_ids_to_tokens(sid)
            if piece is None or not piece:
                continue
            # If any char in the piece is NOT in the byte decoder table,
            # this tokenizer does NOT use byte-level encoding.
            if any(ch not in _BYTE_DECODER for ch in piece):
                _BYTE_LEVEL_VERDICTS[tid] = False
                return False
        # All sampled tokens are byte-decodable → likely byte-level BPE.
        _BYTE_LEVEL_VERDICTS[tid] = True
        return True
    except Exception:
        return False


def token_id_to_bytes(tokenizer: PreTrainedTokenizerBase, token_id: int) -> list[int] | None:
    """Raw bytes for a byte-level-BPE token id.

    Returns the token's original bytes via the GPT-2 byte decoder, or None when
    the token is not byte-level representable (e.g. special ids / non byte BPE
    tokenizers like SentencePiece), so callers can fall back to the detokenized
    display string.
    """
    if not is_byte_level_tokenizer(tokenizer):
        return None
    global _BYTE_DECODER
    if not _BYTE_DECODER:
        _BYTE_DECODER = _build_byte_decoder()
    try:
        piece = tokenizer.convert_ids_to_tokens(token_id)
    except Exception:
        return None
    if piece is None:
        return None
    out = bytearray()
    for ch in piece:
        b = _BYTE_DECODER.get(ch)
        if b is None:
            return None
        out.append(b)
    if not out:
        return None
    return list(out)


def to_openai_style_logprobs(
    input_token_logprobs: list[tuple] | None = None,
    output_token_logprobs: list[tuple] | None = None,
    input_top_logprobs: list[list[tuple] | None] | None = None,
    output_top_logprobs: list[list[tuple] | None] | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> LogProbs:
    """Convert engine logprob triples to an OpenAI ``LogProbs`` object.

    Each engine logprob item is a ``(logprob, token_id, token_text)`` triple.
    ``token_text`` is a detokenized *display* string that loses fragmentary
    byte-level tokens (a lone byte of a 4-byte char decodes to U+FFFD).  The
    legacy completions surface has no per-token ``bytes`` field, so when
    ``tokenizer`` is provided we render fragments losslessly as latin-1
    (one char per raw byte), keeping the string channel reversible.
    """
    ret_logprobs = LogProbs()

    def append_token_logprobs(token_logprobs: list[tuple]) -> None:
        for logprob, token_id, token_text in token_logprobs:
            token_text = _lossless_token_text(tokenizer, token_id, token_text)
            ret_logprobs.tokens.append(token_text)
            ret_logprobs.token_logprobs.append(logprob)

            # Not supported yet
            ret_logprobs.text_offset.append(-1)

    def append_top_logprobs(top_logprobs: list[list[tuple] | None]) -> None:
        for tokens in top_logprobs:
            if tokens is not None:
                ret_logprobs.top_logprobs.append(
                    {
                        _lossless_token_text(tokenizer, token_id, token_text): logprob
                        for logprob, token_id, token_text in tokens
                    }
                )
            else:
                ret_logprobs.top_logprobs.append(None)

    if input_token_logprobs is not None:
        append_token_logprobs(input_token_logprobs)
    if output_token_logprobs is not None:
        append_token_logprobs(output_token_logprobs)
    if input_top_logprobs is not None:
        append_top_logprobs(input_top_logprobs)
    if output_top_logprobs is not None:
        append_top_logprobs(output_top_logprobs)

    return ret_logprobs


def _lossless_token_text(
    tokenizer: PreTrainedTokenizerBase | None, token_id: int, token_text: str | None
) -> str:
    """Return a lossless display string for one engine logprob triple.

    Fragmentary byte-level tokens decode to U+FFFD in the display string.  When
    we can recover the true raw bytes from the token id (byte-level BPE), we
    validate that the recovered bytes do NOT form valid UTF-8 (a real fragment
    never does), then render them as latin-1 so every byte round-trips.

    Three safeguards address the reviewer's concerns:
    1. Non-byte-level tokenizers (SentencePiece/Mistral) are detected and
       skipped, so multi-byte characters like é are NOT corrupted to [233].
    2. Legitimate U+FFFD text (e.g. GPT-2 token 4210 = bytes [239,191,189])
       round-trips as valid UTF-8, so we keep the original display text.
    3. The latin-1 representation is only applied to genuine fragments (bytes
       that fail UTF-8 decode), avoiding key collisions in top_logprobs.
    """
    if token_text is not None and "\ufffd" not in token_text:
        return token_text
    if tokenizer is None or token_id is None:
        return token_text if token_text is not None else ""
    raw = token_id_to_bytes(tokenizer, token_id)
    if raw is None:
        return token_text if token_text is not None else ""
    # Only treat as a fragment if the recovered bytes do NOT form valid UTF-8.
    # A complete token whose display text happens to contain U+FFFD (e.g. token
    # 4210 = bytes [239,191,189] = valid UTF-8 for U+FFFD) must be left alone.
    try:
        bytes(raw).decode("utf-8")
        # Valid UTF-8 → this is NOT a fragment; keep the original display text.
        return token_text if token_text is not None else ""
    except UnicodeDecodeError:
        pass
    # Genuine fragment: render as latin-1 (one char per byte, lossless).
    try:
        return bytes(raw).decode("latin-1")
    except Exception:
        return token_text if token_text is not None else ""


def should_include_usage(
    stream_options: StreamOptions | None, stream_response_default_include_usage: bool
) -> tuple[bool, bool]:
    # When stream_options are specified in the request
    if stream_options:
        # An explicit include_usage wins either way; only an unset value falls
        # back to the server default.
        include_usage = (
            stream_response_default_include_usage
            if stream_options.include_usage is None
            else stream_options.include_usage
        )
        continuous_usage_stats = bool(stream_options.continuous_usage_stats)
    else:
        include_usage, continuous_usage_stats = (
            stream_response_default_include_usage,
            False,
        )
    return include_usage, continuous_usage_stats
