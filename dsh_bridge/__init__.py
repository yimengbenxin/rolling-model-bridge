"""DeepSeek Harness dual-mode bridge package (Rolling Parametric Memory Bridge v2.0)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    'BridgeServerRuntime': ('.colab_server', 'BridgeServerRuntime'),
    'HttpError': ('.colab_server', 'HttpError'),
    'create_server': ('.colab_server', 'create_server'),
    'validate_bridge_zero_history': ('.colab_server', 'validate_bridge_zero_history'),
    'CompletedTurnPayload': ('.nl_structurer', 'CompletedTurnPayload'),
    'STRUCTURER_HEADER': ('.nl_structurer', 'STRUCTURER_HEADER'),
    'structure_completed_turns': ('.nl_structurer', 'structure_completed_turns'),
    'build_fixed_header': ('.tool_codec', 'build_fixed_header'),
    'parse_assistant_output': ('.tool_codec', 'parse_assistant_output'),
    'split_turn_for_adapter': ('.tool_codec', 'split_turn_for_adapter'),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
