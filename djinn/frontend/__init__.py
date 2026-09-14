"""Djinn frontend (client) package.

This file exists so the package is a regular (non-namespace) package that
static import tools (grimp / import-linter) can collect, which is what makes
the ``frontend must not import server`` layering contract actually evaluate.

Keep this module import-light and CLIENT-SAFE: it must not import any
``djinn.server`` module (that would break both the GPU-free-client property
and the layering contract). Do not add eager imports here.
"""
