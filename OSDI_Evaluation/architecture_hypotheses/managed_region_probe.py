"""Evaluation-only composition of existing group/materialize/release APIs.

This is not fused worker publication, automatic escape analysis or a production
region API. Private session metadata is inspected to measure the proposed scope.
"""
from dataclasses import dataclass
from torch.utils import _pytree
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2


@dataclass
class Outputs:
    retain: object = None
    observe: object = None


class RegionFailure(RuntimeError):
    def __init__(self, stage, committed, ambiguous):
        self.stage = stage
        self.execution_committed = committed
        self.ambiguous = ambiguous
        super().__init__(f'region failed during {stage}; execution_committed={committed}; ambiguous={ambiguous}')


def run_region(session, function, *inputs):
    """Preserve preexisting handles, export declared roots, retire new temporaries.

    observe results are independent CPU snapshots. All errors after group commit
    explicitly report that fact; this multi-request composition is not atomic.
    On failure issue no speculative cleanup/replay; close remains the backstop.
    """
    stage,committed='capture',False
    with session._lock:
        existing=set(session._views)
        try:
            with session.group():
                outputs=function(*inputs)
                if not isinstance(outputs,Outputs):raise TypeError('explicit Outputs required')
                for value in _pytree.tree_leaves((outputs.retain,outputs.observe)):
                    if value is None:continue
                    if not isinstance(value,RemoteTensorV2) or value.runtime_id!=session.runtime_id:
                        raise TypeError('only owned tensor outputs or empty trees supported')
                    info=session._views.get(value.handle_id)
                    if info is None or info['storage_id']!=value.storage_id:
                        raise ValueError('output is not a live region reference')
                stage='group'
            committed=True
            retained={t.handle_id for t in _pytree.tree_leaves(outputs.retain) if t is not None}
            stage='observe'
            # Repeated occurrences receive independent snapshots; retaining a
            # remote alias and observing it are deliberately different contracts.
            observed=_pytree.tree_map(lambda t:None if t is None else t.materialize(),outputs.observe)
            stage='retire'
            retired=set(session._views)-existing-retained
            if retired:
                values=[RemoteTensorV2._from_handle(session,h,session._views[h]['storage_id']) for h in sorted(retired)]
                session.release(*values)
            return Outputs(outputs.retain,observed)
        except Exception as error:
            known=committed if committed else (None if session._ambiguous else False)
            raise RegionFailure(stage,known,session._ambiguous) from error
