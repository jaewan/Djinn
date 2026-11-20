"""Pure schema binding shared by admitted frontend and worker effect policies.

The binder validates syntax and fills native defaults. The supplied-value
iterator preserves the older effect-monitor contract. Neither admits operators
or relaxes any caller's effect certification.
"""

from typing import Any, Mapping


def bind_schema_call(schema: Any, args: Any, kwargs: Mapping[str, Any]):
    """Bind call syntax and defaults without executing an operator.

    Values deliberately remain opaque: dtype, shape and broadcasting validation
    belongs to the native operator on admitted metadata inputs.
    """
    if type(args) not in (tuple, list) or not isinstance(kwargs, Mapping):
        raise ValueError("invalid operator arguments")
    arguments = list(schema.arguments)
    positional = [argument for argument in arguments if not argument.kwarg_only]
    if len(args) > len(positional):
        raise ValueError("too many positional operator arguments")
    names = {argument.name for argument in arguments}
    if any(type(name) is not str or name not in names for name in kwargs):
        raise ValueError("unknown operator keyword argument")
    bound = dict(zip((argument.name for argument in positional), args))
    for name, value in kwargs.items():
        if name in bound:
            raise ValueError("duplicate operator argument")
        bound[name] = value
    result = {}
    for argument in arguments:
        if argument.name in bound:
            result[argument.name] = bound[argument.name]
        elif argument.has_default_value():
            result[argument.name] = argument.default_value
        else:
            raise ValueError("missing required operator argument: " + argument.name)
    return result


def schema_argument_values(schema: Any, args: Any, kwargs: Mapping[str, Any]):
    """Yield schema arguments paired with explicitly supplied values.

    Match existing effect-monitor behavior: named values take precedence;
    keyword-only arguments never consume a positional value; omitted arguments
    (including defaults) are absent. Invalid/duplicate calls remain the native
    invocation or caller validator's responsibility.
    """
    positional = iter(args)
    for argument in schema.arguments:
        if argument.name in kwargs:
            value = kwargs[argument.name]
        elif not argument.kwarg_only:
            try:
                value = next(positional)
            except StopIteration:
                continue
        else:
            continue
        yield argument, value
