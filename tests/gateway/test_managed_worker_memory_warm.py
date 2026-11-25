"""The managed worker pays its memory provider's native import on its own thread, before the
store, watch and controls threads start.

Agent construction resolves ``memory.provider`` through ``plugins.memory``; an HRR or
embedding-backed provider loads a native extension there. On Windows that first-time import
deadlocks when it races another thread's import chain (#58083), the same race ``hermes acp`` avoids
by warming the modules before its ACP threads start. Every kanban lane spawn is this worker, so a
provider-backed profile wedged at ``worker_bound`` with the worker's log stopping right after
``OpenAI client created``.

Regression for #58083 on the kanban worker path.
"""
import pytest

from agent import managed_worker


class _Reached(Exception):
    """Raised by a stubbed collaborator: reaching it ends the observed window."""


def _frame():
    return {'home': '/tmp/hermes-home',
            'scope': {'session_id': 'sess', 'execution_id': 'exec', 'epoch': 3, 'generation': 1},
            'route': 'route', 'policy': {}}


def test_execute_warms_the_memory_provider_before_the_store_thread(monkeypatch):
    """The warm import must land between adopting the process authority and starting the store
    reader thread, which is the thread whose import chain races the native load."""
    calls = []

    monkeypatch.setattr(managed_worker, 'bind_worker_policy', lambda frame: None)
    monkeypatch.setattr(managed_worker, '_warm_memory_provider_import', lambda: calls.append('warm'))

    class _Rpc:
        def __init__(self, home):
            self.home = home

        def __call__(self, method, **kwargs):
            return {'owner_epoch': 3}  # matches the frame's scope epoch

    def _reached_store(*args, **kwargs):
        calls.append('store')
        raise _Reached

    monkeypatch.setattr('agent.runtime_session_store.WorkerRPC', _Rpc)
    monkeypatch.setattr('agent.runtime_session_store.RuntimeSessionStore', _reached_store)

    with pytest.raises(_Reached):
        managed_worker.execute(_frame(), channel=None)

    assert calls == ['warm', 'store'], (
        'the provider import must be paid before the store thread starts; '
        f'order observed: {calls}'
    )


def test_warm_import_resolves_this_profiles_provider_and_survives_a_miss(monkeypatch):
    """No provider name is passed: the worker resolves ``memory.provider`` from its own profile.
    A provider that cannot be imported is agent init's to report, never a failed turn."""
    seen = []
    from plugins import memory as memory_plugins

    monkeypatch.setattr(memory_plugins, 'import_memory_provider_module',
                        lambda name=None: seen.append(name) or False, raising=True)

    managed_worker._warm_memory_provider_import()

    assert seen == [None], f'expected one config-resolved warm import, got {seen}'
