"""Public contracts for the rolling model bridge."""

from dataclasses import dataclass, replace
from typing import NamedTuple

import torch


@dataclass(frozen=True)
class BaseAdapterConfig:
    model_dir: str
    probe_layer: int | None = None
    zone2_layers: tuple[int, ...] | None = None
    lex_layers: tuple[int, ...] | None = None
    cuda_memory_fraction: float = 0.95
    enable_thinking: bool = False

    def __post_init__(self):
        if not 0.1 <= self.cuda_memory_fraction <= 0.98:
            raise ValueError('CUDA memory fraction must be in [0.1, 0.98]')

    def resolve_topology(self, n):
        probe = n // 2 - 1 if self.probe_layer is None else self.probe_layer
        lex = tuple(range(n - 4, n) if self.lex_layers is None else self.lex_layers)
        zone = tuple(range(probe + 1, n) if self.zone2_layers is None else self.zone2_layers)
        if not (probe >= 0 and lex and set(lex) <= set(zone) <= set(range(probe + 1, n))):
            raise ValueError('Invalid layer topology')
        return replace(self, probe_layer=probe, lex_layers=lex, zone2_layers=zone)


class ModelGeometry(NamedTuple):
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    rms_weight: torch.Tensor
    unembed_weight: torch.Tensor
    embed_weight: torch.Tensor
    down_proj_rms: dict[int, torch.Tensor]

    @property
    def inverse_rms(self):
        g_eff = self.rms_weight.float()
        return g_eff / (g_eff.square() + 1e-6)

    @staticmethod
    def inspect_model(model):
        backbone = getattr(model, 'model', model)
        decoder = getattr(backbone, 'language_model', backbone)
        config = getattr(model, 'config', None)
        text = getattr(config, 'text_config', config)
        kinds = tuple(getattr(text, 'layer_types', None) or ('full_attention',) * len(decoder.layers))
        if len(kinds) != len(decoder.layers):
            raise ValueError('Invalid layer topology')
        return decoder, getattr(text, 'model_type', 'qwen3'), kinds

    @classmethod
    def from_model(cls, model, decoder, lex_layers, model_type):
        embed, head = (getattr(model, f'get_{k}_embeddings')().weight.detach() for k in ('input', 'output'))
        w = decoder.norm.weight.detach()
        if callable(decoder.norm):
            with torch.no_grad():
                ones = torch.ones((1, 1, embed.shape[1]), device=w.device, dtype=w.dtype)
                w = decoder.norm(ones).reshape(-1).detach()
        else:
            w = (1.0 + w.float()).to(w.dtype) if model_type.startswith('qwen3_5') else w
        first, *lex = (getattr(decoder.layers[i].mlp.down_proj, 'base_layer', decoder.layers[i].mlp.down_proj)
                       for i in (0, *lex_layers))
        rms = {i: torch.linalg.vector_norm(p.weight.detach(), dtype=torch.float32) / embed.shape[1] ** 0.5
               for i, p in zip(lex_layers, lex)}
        return cls(embed.shape[1], first.in_features, head.shape[0], w, head, embed, rms)


from .base_adapter import QwenRollingAdapter
from .session_runner import AdapterForwardResult, FixedHeader, SessionRunner, SingleTurnInput
from .ec_gate import (ConformalThreshold, ECGate, GateCalibrationConfig, GateKeyBank,
                      GateLatchState, GateStepDecision, ProviderGateParams)
from .sandbox_suites import (ActionCheckResult, EvalTurnSpec, HistoryTurn, RollingSessionSpec,
                             SuiteBuildConfig, TrajectorySuite, assert_no_dim2_leakage, build_rolling_suites,
                             load_suite_dir, verify_turn_action)
from .state_engine import ExtractionReceipt, RollingBridgeState, RollingTurnEvent, extract_turn_assertions, step_update
from .value_routes import (ByteLedger, CompiledUnitValue, PrefixCursorState, RouteSpec,
                           build_provider_shared_basis, compile_unit, compute_byte_ledger, compute_layer_delta,
                           compute_layer_delta_step)

_ARENA_EXPORTS = ('ArenaRunConfig', 'ArenaSummaryJSON', 'RollingArena',
                  'audit_history_injection', 'grade_arena', 'summarize_arena',
                  'WashFidelityMetrics', 'measure_wash_fidelity', 'PhysicsProbeReceipt', 'MergedArenaReceipt',
                  'probe_physics', 'merge_shards')
_PROVIDER_EXPORTS = ('SyntheticCalibrationConfig', 'ProviderCalibrationArtifact', 'calibrate_provider',
                     'save_calibration_artifact', 'load_calibration_artifact')

__all__ = (
    'AdapterForwardResult', 'BaseAdapterConfig', 'FixedHeader', 'ModelGeometry', 'QwenRollingAdapter', 'SingleTurnInput',
    'ConformalThreshold', 'ECGate', 'GateCalibrationConfig', 'GateKeyBank', 'GateLatchState', 'GateStepDecision',
    'ActionCheckResult', 'EvalTurnSpec', 'HistoryTurn', 'RollingSessionSpec', 'SuiteBuildConfig', 'TrajectorySuite',
    'assert_no_dim2_leakage', 'build_rolling_suites', 'verify_turn_action', 'ExtractionReceipt',
    'RollingBridgeState', 'RollingTurnEvent', 'extract_turn_assertions', 'step_update', 'ByteLedger',
    'CompiledUnitValue', 'PrefixCursorState', 'RouteSpec', 'build_provider_shared_basis', 'compile_unit',
    'compute_byte_ledger', 'compute_layer_delta', 'compute_layer_delta_step', 'ProviderGateParams', 'load_suite_dir',
    'SessionRunner', *_ARENA_EXPORTS, *_PROVIDER_EXPORTS,
)


def __getattr__(name):
    if name in _ARENA_EXPORTS:
        from . import agent_arena
        return getattr(agent_arena, name)
    if name in _PROVIDER_EXPORTS:
        from . import provider_calibrator
        return getattr(provider_calibrator, name)
    raise AttributeError(name)
