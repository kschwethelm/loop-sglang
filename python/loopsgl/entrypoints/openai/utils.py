# Adapted from SGLang main (commit 833eee7): python/sglang/srt/entrypoints/openai/utils.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: every helper except should_include_usage.

from __future__ import annotations

from loopsgl.entrypoints.openai.protocol import StreamOptions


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
