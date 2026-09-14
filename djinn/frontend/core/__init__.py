"""Djinn frontend core (client interception + SRG construction).

Present so grimp / import-linter can collect ``djinn.frontend.core`` and the
layering contract can evaluate. Must stay client-safe: no ``djinn.server``
imports at module top level. The audited in-function (lazy) server imports for
the optional local-executor path are enumerated in the import-linter contract's
``ignore_imports`` list in pyproject.toml.
"""
