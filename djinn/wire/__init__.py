"""Djinn neutral wire layer.

CUDA-free tensor serialization, transport, and profiling shared by BOTH the
client (djinn.core.coordinator / djinn.frontend) and the server. These modules
carry no GPU or server-heavy dependency; hosting them here (rather than under
djinn.server) is what lets the client's wire path and the frontend import them
without crossing the ``frontend/core must not import server`` layering boundary
that the GPU-free-client property (Pillar 2) depends on.

Keep this package server-free: it may import djinn.core / djinn.config, never
djinn.server.
"""
