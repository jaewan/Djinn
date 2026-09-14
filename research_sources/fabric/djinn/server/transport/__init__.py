"""Backward-compat shim package: transport moved to djinn.wire.transport."""
from djinn.wire.transport.base import Transport  # noqa: F401
from djinn.wire.transport.connection_pool import ConnectionPool, Connection  # noqa: F401
