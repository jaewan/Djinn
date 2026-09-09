"""Regression guard for the subgraph-materialize timeout fix (commit 1122e92).

The bug: coordinator.execute_remote_subgraph hardcoded timeout=300 and
lazy_tensor passed a hardcoded 300, so a stalled worker (e.g. a slice over a
parked state_input that returns neither RESULT nor ERROR) hung ~300s and no
caller/test could shorten it to fail-closed faster.

The fix: the timeout resolves from performance.operation_timeout
(GENIE_OPERATION_TIMEOUT), default still 300s. These cheap, CPU-only guards catch
a re-hardcoding regression; the behavioural end-to-end gate is
scripts/park_slice_repro.py (slice[:4] must fail-closed within the configured
timeout, not hang).
"""
import inspect
import re

from djinn.core.coordinator import DjinnCoordinator
from djinn.frontend.core.lazy_tensor import LazyTensor


def test_execute_remote_subgraph_timeout_default_is_none_not_hardcoded():
    """The default must be None (resolve-from-config), never a literal number.
    A literal default is exactly the re-hardcoding regression this guards."""
    sig = inspect.signature(DjinnCoordinator.execute_remote_subgraph)
    default = sig.parameters["timeout"].default
    assert default is None, (
        f"execute_remote_subgraph timeout default is {default!r}; it must be None "
        "so the timeout resolves from performance.operation_timeout. A hardcoded "
        "default reintroduces the 300s parked-state-slice hang (commit 1122e92)."
    )


def test_timeout_resolves_from_config_and_message_names_the_cause():
    """The method must resolve None from config and the timeout error must name
    'no result / possible stalling op over a state input', not blame size."""
    src = inspect.getsource(DjinnCoordinator.execute_remote_subgraph)
    # Resolves from config when not given.
    assert "self._central_config.performance.operation_timeout" in src, (
        "execute_remote_subgraph must resolve the timeout from config when None."
    )
    # No stray hardcoded 300 default reintroduced in the signature line.
    assert "timeout: float = 300" not in src and "timeout=300" not in src, (
        "a hardcoded 300 timeout reappeared -- see commit 1122e92."
    )
    # The timeout message names the real cause rather than only blaming size.
    assert "state input" in src and "No result from worker" in src, (
        "the timeout message must name the no-result/stalling-op-over-state-input "
        "cause, not just 'large subgraph'."
    )


def test_lazy_tensor_call_site_does_not_hardcode_a_finite_timeout():
    """Finding 4.3: guarding only the coordinator default is insufficient -- the
    original bug was ALSO a hardcoded 300 at the lazy_tensor call site, and
    re-hardcoding it there would pass the coordinator-only guards. Assert the
    _materialize_remote call passes timeout=None (resolve-from-config), never a
    numeric literal. (The behavioural end-to-end gate is scripts/park_slice_repro.py:
    a slice over a parked state_input must fail-closed within the configured
    timeout, not hang ~300s.)"""
    src = inspect.getsource(LazyTensor._materialize_remote)
    assert "execute_remote_subgraph(" in src, (
        "could not find the execute_remote_subgraph call in _materialize_remote"
    )
    # Must pass timeout=None (resolve-from-config) ...
    assert re.search(r"timeout\s*=\s*None", src), (
        "lazy_tensor must pass timeout=None to execute_remote_subgraph so the "
        "timeout resolves from performance.operation_timeout."
    )
    # ... and never a numeric literal (the re-hardcoding regression 4.3 guards).
    bad = re.search(r"timeout\s*=\s*\d", src)
    assert not bad, (
        "lazy_tensor passes a hardcoded numeric timeout to execute_remote_subgraph; "
        "it must pass None. A hardcoded value reintroduces the parked-state-slice "
        "hang (commit 1122e92)."
    )
