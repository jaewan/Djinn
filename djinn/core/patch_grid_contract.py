"""Wire contract for an ordered set of independent residual-stream interventions."""

SCHEMA = "djinn.patch-grid/1"
MAX_BRANCHES = 512
MAX_RESPONSE_BYTES = 64 << 20


def validate_grid(spec):
    if not isinstance(spec, dict) or spec.get("schema") != SCHEMA:
        raise ValueError("unknown patch grid schema")
    if spec.get("op") == "capture":
        if set(spec) != {"schema", "op"}:
            raise ValueError("unexpected capture acknowledgement option")
        return
    required = {"schema", "op", "output", "branches"}
    if set(spec) - {"placement", "numerics"} != required or spec["op"] != "evaluate":
        raise ValueError("invalid patch grid operation")
    if "placement" in spec and not isinstance(spec["placement"], dict):
        raise ValueError("expected a model placement identity")
    if "numerics" in spec and not isinstance(spec["numerics"], dict):
        raise ValueError("expected numerical execution settings")
    if spec["output"] not in ("display", "rows", "full"):
        raise ValueError("unknown patch grid readout")
    branches = spec["branches"]
    if not isinstance(branches, list) or not 1 <= len(branches) <= MAX_BRANCHES:
        raise ValueError("patch grid branch count outside supported bounds")
    if spec["output"] == "full" and len(branches) != 1:
        raise ValueError("a full inspection selects one intervention")
    versions = {}
    for branch in branches:
        if not isinstance(branch, list) or len(branch) != 3:
            raise ValueError("a patch grid branch needs a donor ID, version and target layer")
        name, version, layer = branch
        if not isinstance(name, str) or not name or len(name.encode()) > 256:
            raise ValueError("invalid donor ID")
        if type(version) is not int or version < 0 or type(layer) is not int or layer < 0:
            raise ValueError("donor version and target layer must be nonnegative integers")
        if versions.setdefault(name, version) != version:
            raise ValueError("a grid cannot read two versions of the same stored donor")
