from djinn.server.model_step import ModelStepError, ModelStepIdentity, ModelStepLedger
import pytest


def ident(epoch, sequence, base):
    return ModelStepIdentity('worker', 'session', epoch, sequence, base, sequence - 1)


def test_active_senders_are_bounded_across_session_incarnations():
    ledger = ModelStepLedger(max_sessions=1)
    first, _ = ledger.begin(ident(1, 1, 0), 'a')
    first.validate_publication(0)
    first.committed_publication(1)
    ledger.finish(first, {'result': 'one'}, 'segments', 'charge')
    assert ledger.borrow(first)
    with pytest.raises(ModelStepError, match='capacity'):
        ledger.inspect(ident(2, 1, 0), 'b')
    assert ledger.release_borrow(first) is None
    second, previous = ledger.begin(ident(2, 1, 0), 'b')
    assert previous is first and first.retired
    assert ledger.retire(first)[0] == 'charge'
    assert len(ledger.records()) == 1 and ledger.records()[0] is second
