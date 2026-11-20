"""Optional compatibility shape-cache warmup, never run during import.

Managed sessions do not use this cache. Callers may request warmup explicitly;
completion is recorded only after successful inference.
"""
import threading

_warmup_complete = False
_warmup_lock = threading.Lock()


def _warmup_shape_inference():
    global _warmup_complete
    with _warmup_lock:
        if _warmup_complete:
            return
        from djinn.frontend.core.shape_inference import ShapeInference

        for operation, shapes in (
            ("aten::matmul", [(2, 2), (2, 2)]),
            ("aten::add", [(2, 2), (2, 2)]),
        ):
            if ShapeInference.infer_shape(operation, shapes) is None:
                raise RuntimeError(f"shape warmup did not infer {operation}")
        _warmup_complete = True
