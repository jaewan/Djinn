import pytest

from djinn.core.enhanced_model_manager import EnhancedModelManager
from djinn.errors import StaleEpochError


@pytest.mark.asyncio
async def test_execute_via_cache_preserves_public_exception_type():
    class Coordinator:
        async def execute_remote_model(self, **_kwargs):
            raise StaleEpochError("current epoch is 2")

    manager = object.__new__(EnhancedModelManager)
    manager.registered_models = {"fingerprint": {}}
    manager.coordinator = Coordinator()
    manager._last_execution_metrics = {}

    with pytest.raises(StaleEpochError, match="current epoch is 2"):
        await manager._execute_via_cache("fingerprint", {})
