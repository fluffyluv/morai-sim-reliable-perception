"""Only definite, pre-dispatch service absence can be retried after a reload."""
from types import SimpleNamespace

import pytest

from morai_reliable.simulator.mrp import MRPBackend


class ServiceException(Exception):
    pass


def parked_backend(monkeypatch, errors):
    clock = [10.0]
    monkeypatch.setattr('morai_reliable.simulator.mrp.time.monotonic', lambda: clock[0])
    monkeypatch.setattr('morai_reliable.simulator.mrp.time.sleep',
                        lambda seconds: clock.__setitem__(0, clock[0]+seconds))
    calls, brakes = [], []
    class Service:
        def __init__(self, client, name, typename):
            assert name == '/Service_MoraiEventCmd'
        def call(self, request, timeout):
            calls.append((request, timeout))
            error = errors.pop(0) if errors else None
            if error:
                raise error
            return {'response': {'gear': 1}}
    module = SimpleNamespace(Service=Service, ServiceRequest=dict, ServiceException=ServiceException)
    backend = MRPBackend({'stationary_hold_s': 0}, _roslibpy=module)
    backend._client = object()
    backend._wait_ego = lambda *_args: None
    backend._fresh_ego = lambda: {'speed_mps': 0, 'ego_received_monotonic': clock[0]}
    backend._brake = lambda: brakes.append(clock[0])
    return backend, calls, brakes


def test_missing_park_service_retries_inside_original_deadline(monkeypatch):
    missing = ServiceException('Service /Service_MoraiEventCmd does not exist')
    backend, calls, brakes = parked_backend(monkeypatch, [missing, missing])
    report = backend.park_and_check(timeout_s=1)
    assert report['park_verified'] and report['service_attempts'] == 3
    assert len(calls) == 3 and len(brakes) >= 4
    assert calls[0][1] > calls[-1][1]
    assert all(call[0]['request']['gear'] == 1 for call in calls)


@pytest.mark.parametrize('error', [TimeoutError('no reply'),
    ServiceException('remote handler failed'), RuntimeError('Service /Service_MoraiEventCmd does not exist')])
def test_ambiguous_or_untyped_errors_are_not_replayed(monkeypatch, error):
    backend, calls, _ = parked_backend(monkeypatch, [error])
    with pytest.raises(type(error), match=str(error)):
        backend.park_and_check(timeout_s=1)
    assert len(calls) == 1


def test_permanently_missing_service_remains_a_bounded_failure(monkeypatch):
    errors = [ServiceException('Service /Service_MoraiEventCmd does not exist') for _ in range(20)]
    backend, calls, _ = parked_backend(monkeypatch, errors)
    with pytest.raises(RuntimeError, match='unavailable before deadline'):
        backend.park_and_check(timeout_s=.25)
    assert 1 <= len(calls) <= 3
