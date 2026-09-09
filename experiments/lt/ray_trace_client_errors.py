"""Torch-free exceptions shared by the Ray baseline client and actor."""


class ConfigurationMismatch(RuntimeError):
    """An attach requested a configuration the live actor does not provide."""


class ServiceUnavailable(RuntimeError):
    """The separately provisioned named actor is absent."""
