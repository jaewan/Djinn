"""Closed R9 inference protocol, not arbitrary Python-frame serialization."""

SCHEMA = "recipient-continuation/1"
UPDATES = {"identity", "donor_all_channels", "donor_first_half_channels"}


class ContinuationError(ValueError):
    """Fail-closed request/adapter violation (also identifiable over the wire)."""

    def __init__(self, message):
        super().__init__("CONTINUATION_REFUSED: " + message)


def validate_request(value):
    if type(value) is not dict or value.get("schema") != SCHEMA:
        raise ContinuationError("unknown request schema")
    op = value.get("op")
    fields = {
        "forward": {"schema", "op"},
        "capture": {"schema", "op", "cut", "role", "output"},
        "resume": {"schema", "op", "handle", "update", "donor"},
        "capture_heads": {"schema", "op", "role", "layers", "score_ids"},
        "resume_heads": {"schema", "op", "handle", "donor", "patches", "score_ids", "schedule"},
    }
    if op not in fields or set(value) - fields[op]:
        raise ContinuationError("unknown operation or request fields")
    if op == "capture":
        if type(value.get("cut")) is not int or value.get("role") not in {"recipient", "donor"}:
            raise ContinuationError("capture needs integer cut and explicit role")
        if "output" in value and (value["output"] != "handle_only" or value["role"] != "donor"):
            raise ContinuationError("handle-only output requires an explicit donor capture")
    if op == "resume":
        if value.get("update") not in UPDATES:
            raise ContinuationError("unknown update")
        validate_handle(value.get("handle"))
        if value["update"] == "identity":
            if "donor" in value:
                raise ContinuationError("identity does not consume a donor")
        else:
            validate_handle(value.get("donor"))
    if op in {"capture_heads", "resume_heads"}:
        scores = value.get("score_ids")
        if scores is not None and (type(scores) is not list or not scores or len(scores) > 128
                or any(type(i) is not int or i < 0 for i in scores) or len(set(scores)) != len(scores)):
            raise ContinuationError("invalid score token ids")
        if op == "capture_heads":
            layers = value.get("layers")
            if (value.get("role") not in {"recipient", "donor"} or type(layers) is not list
                    or not layers or len(layers) > 128 or any(type(i) is not int or i < 0 for i in layers)
                    or layers != sorted(set(layers))):
                raise ContinuationError("explicit ordered unique head-capture layers required")
        else:
            schedule = value.get('schedule', 'fixed')
            if type(schedule) is not str or schedule not in ('fixed', 'growing'):
                raise ContinuationError('unknown head schedule')
            validate_handle(value.get("handle"))
            validate_handle(value.get("donor"))
            patches = value.get("patches")
            if type(patches) is not list or not 1 <= len(patches) <= 256:
                raise ContinuationError("one to 256 independent patch sets required")
            for sites in patches:
                if type(sites) is not list or len(sites) > 128:
                    raise ContinuationError("invalid head patch set")
                for site in sites:
                    if type(site) is not list or len(site) != 2 or any(type(i) is not int or i < 0 for i in site):
                        raise ContinuationError("head site must be [layer, head]")
                if len({tuple(site) for site in sites}) != len(sites):
                    raise ContinuationError("duplicate head site")
    return dict(value)


def validate_handle(value):
    if (type(value) is not dict or set(value) != {"schema", "id"}
            or value.get("schema") != SCHEMA or type(value.get("id")) is not str
            or not value["id"]):
        raise ContinuationError("malformed handle")
    return value["id"]
