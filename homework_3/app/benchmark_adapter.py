"""Adapter for the role 2 runner: every system is created through the shared registry.

    python -m benchmark.runner data/benchmark/dev/D1.jsonl \\
        --systems dense,hybrid_rerank,llm_baseline_1,llm_baseline_2 \\
        --adapter app.benchmark_adapter --out results/benchmark

All systems share one Registry, so A1/A2/A3 reuse one index and the models are loaded once.
Setup failures and crashes come back as `QAResponse.error` and are scored as errors.
"""

from .contracts import QARequest, QAResponse
from .registry import SPECS, Registry

_registry: Registry | None = None


def get_registry() -> Registry:
    global _registry
    if _registry is None:
        _registry = Registry()
    return _registry


class RegistryAssistant:
    def __init__(self, system_id: str, registry: Registry):
        self.system_id = system_id
        self.registry = registry

    def answer(self, request: QARequest) -> QAResponse:
        return self.registry.ask(self.system_id, request.question, language=request.language,
                                 task_payload=request.task_payload, request_id=request.request_id)


def make_assistant(system_id: str) -> RegistryAssistant:
    if system_id not in SPECS:
        raise ValueError(f"Unknown system ID {system_id!r}; known: {', '.join(SPECS)}")
    return RegistryAssistant(system_id, get_registry())
