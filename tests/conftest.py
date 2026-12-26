"""Test-suite configuration.

qassert ships two engine adapters that are loaded as plugins (``aer`` when
qiskit-aer is installed, ``mps`` always; see ``qassert.engines.registry``).
The tests were written against, and pin the behaviour of, the built-in engines
alone, so every test runs with ``QASSERT_DISABLE_ENGINES=aer,mps`` (inherited
by the subprocesses some tests start) unless it is marked
``@pytest.mark.bundled_engines``; the tests of the adapters themselves are.
"""

from __future__ import annotations

import pytest

BUNDLED_ENGINES = ("aer", "mps")


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers", "bundled_engines: run with qassert's bundled engine adapters (aer, mps) enabled"
    )


@pytest.fixture(autouse=True)
def _engine_set(request, monkeypatch):
    from qassert.engines import registry

    if request.node.get_closest_marker("bundled_engines"):
        monkeypatch.delenv("QASSERT_DISABLE_ENGINES", raising=False)
    else:
        monkeypatch.setenv("QASSERT_DISABLE_ENGINES", ",".join(BUNDLED_ENGINES))
    registry.refresh()
    yield
    registry.refresh()
