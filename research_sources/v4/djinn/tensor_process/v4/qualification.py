"""Immutable artifact-bound CUDA resource qualification records.

Qualification is an admission record, not a runtime allocation authority.
``DeviceResourceLedger`` remains the sole authority that grants runtime quota.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any, Callable, Mapping

from .certification import CertificationError, CertifiedTorchExecutable, observed_toolchain_identity
from .contract import _deep_freeze


class QualificationError(CertificationError):
    """A resource qualification is missing, forged, or inapplicable."""


def _canonical(value: Any) -> bytes:
    """Canonicalize frozen and JSON-reloaded identities identically.

    Qualification records contain recursively frozen plan/manifest facts.  A
    generic ``default=str`` encoder turns a nested ``MappingProxyType`` into a
    repr on write, while JSON reload naturally produces a dict; that would
    make an honestly persisted record look forged.  Normalize both forms
    explicitly and reject arbitrary runtime objects instead.
    """
    def normalize(item: Any) -> Any:
        if isinstance(item, Mapping):
            normalized = {}
            for key, member in item.items():
                if type(key) is not str:
                    raise QualificationError("qualification identity key is invalid")
                normalized[key] = normalize(member)
            return normalized
        if isinstance(item, (tuple, list)):
            return [normalize(member) for member in item]
        if item is None or type(item) in (str, int, float, bool):
            return item
        raise QualificationError("qualification identity is not canonical")

    return json.dumps(
        normalize(value), sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()


@dataclass(frozen=True)
class ArtifactResourceQualification:
    """Measured retained-output warm-path envelope for one sealed artifact."""

    manifest_digest: str
    plan_digest: str
    toolchain_identity: Mapping[str, Any]
    runner_count: int
    lane_count: int
    warm_samples: int
    allocated_growth_bytes: int
    reserved_growth_bytes: int
    output_bytes: int
    retained_output: bool
    no_new_data_backing_after_warmup: bool
    integrated_authority_path: bool
    provenance: Mapping[str, Any] = field(default_factory=dict)
    digest: str = ""

    def __post_init__(self) -> None:
        for name in ("manifest_digest", "plan_digest"):
            if type(getattr(self, name)) is not str or len(getattr(self, name)) != 64:
                raise QualificationError(f"qualification {name} is invalid")
        for name in ("runner_count", "lane_count", "warm_samples", "allocated_growth_bytes", "reserved_growth_bytes", "output_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise QualificationError(f"qualification {name} is invalid")
        if self.runner_count < 1 or self.lane_count < 1 or self.warm_samples < 2:
            raise QualificationError("qualification needs two warm retained samples")
        if (
            type(self.retained_output) is not bool
            or type(self.no_new_data_backing_after_warmup) is not bool
            or type(self.integrated_authority_path) is not bool
        ):
            raise QualificationError("qualification boolean fields are invalid")
        object.__setattr__(self, "toolchain_identity", _deep_freeze(self.toolchain_identity))
        object.__setattr__(self, "provenance", _deep_freeze(self.provenance))
        payload = {
            "schema": "djinn-v4-resource-qualification-v1",
            "manifest_digest": self.manifest_digest, "plan_digest": self.plan_digest,
            "toolchain_identity": self.toolchain_identity, "runner_count": self.runner_count,
            "lane_count": self.lane_count, "warm_samples": self.warm_samples,
            "allocated_growth_bytes": self.allocated_growth_bytes,
            "reserved_growth_bytes": self.reserved_growth_bytes,
            "output_bytes": self.output_bytes, "retained_output": self.retained_output,
            "no_new_data_backing_after_warmup": self.no_new_data_backing_after_warmup,
            "integrated_authority_path": self.integrated_authority_path,
            "provenance": self.provenance,
        }
        computed = hashlib.sha256(_canonical(payload)).hexdigest()
        if self.digest and self.digest != computed:
            raise QualificationError("forged artifact resource qualification")
        object.__setattr__(self, "digest", computed)

    def validate_for(self, executable: CertifiedTorchExecutable, *, lane_count: int) -> None:
        if self.manifest_digest != executable.manifest.digest:
            raise QualificationError("qualification belongs to another artifact")
        if self.plan_digest != executable.descriptor().plan_digest:
            raise QualificationError("qualification belongs to another plan")
        if self.runner_count != executable.runner_count or self.lane_count != lane_count:
            raise QualificationError("qualification runner/lane cardinality differs")
        if _canonical(observed_toolchain_identity(executable.execution_device)) != _canonical(dict(self.toolchain_identity)):
            raise QualificationError("qualification device or toolchain drift")
        bounds = executable.resource_bounds()
        envelope = bounds.scratch_bytes + bounds.output_bytes
        if self.output_bytes > bounds.output_bytes or self.allocated_growth_bytes > envelope or self.reserved_growth_bytes > envelope:
            raise QualificationError("qualification exceeds the sealed resource bounds")
        if not self.retained_output:
            raise QualificationError("qualification did not retain the output")
        if not self.no_new_data_backing_after_warmup:
            raise QualificationError("qualification observed post-warmup Data allocation")
        if not self.integrated_authority_path:
            raise QualificationError("qualification did not execute the full V4 authority path")

    def identity(self) -> dict[str, Any]:
        """Canonical, durable representation; the digest is self-verifying."""
        return {
            "schema": "djinn-v4-resource-qualification-v1",
            "manifest_digest": self.manifest_digest,
            "plan_digest": self.plan_digest,
            "toolchain_identity": dict(self.toolchain_identity),
            "runner_count": self.runner_count,
            "lane_count": self.lane_count,
            "warm_samples": self.warm_samples,
            "allocated_growth_bytes": self.allocated_growth_bytes,
            "reserved_growth_bytes": self.reserved_growth_bytes,
            "output_bytes": self.output_bytes,
            "retained_output": self.retained_output,
            "no_new_data_backing_after_warmup": self.no_new_data_backing_after_warmup,
            "integrated_authority_path": self.integrated_authority_path,
            "provenance": dict(self.provenance),
            "digest": self.digest,
        }

    def write_once(self, path: str | os.PathLike[str]) -> None:
        """Durably emit one report without allowing evidence replacement."""
        target = Path(path)
        if target.exists() or not target.parent.is_dir():
            raise QualificationError("qualification output must be a new path in an existing directory")
        encoded = _canonical(self.identity()) + b"\n"
        temporary = target.parent / f".{target.name}.{os.getpid()}.tmp"
        try:
            with temporary.open("xb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            # ``Path.replace`` would overwrite a record created between the
            # existence check above and publication.  A same-directory hard
            # link is exclusive at the final name: it either installs our
            # immutable inode or fails without changing the existing record.
            # The temporary name is deliberately in the target directory, so
            # this cannot cross a filesystem boundary.
            try:
                os.link(temporary, target)
            except FileExistsError as exc:
                raise QualificationError(
                    "qualification output already exists"
                ) from exc
            directory_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if temporary.exists():
                temporary.unlink()

    @classmethod
    def read(cls, path: str | os.PathLike[str]) -> "ArtifactResourceQualification":
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise QualificationError("qualification record cannot be read") from exc
        if not isinstance(payload, dict) or payload.pop("schema", None) != "djinn-v4-resource-qualification-v1":
            raise QualificationError("qualification record schema is invalid")
        try:
            return cls(**payload)
        except (TypeError, QualificationError) as exc:
            raise QualificationError("qualification record is invalid") from exc

    @classmethod
    def from_warm_observations(
        cls, *, executable: CertifiedTorchExecutable, lane_count: int,
        observations: tuple[Any, ...], output_bytes: int,
        retained_output: bool, no_new_data_backing_after_warmup: bool,
        integrated_authority_path: bool, provenance: Mapping[str, Any],
    ) -> "ArtifactResourceQualification":
        """Seal allocator observations collected by a fresh-worker harness.

        The harness owns synchronization and must pass only completed warm
        transactions.  Keeping telemetry collection outside the runtime avoids
        a device-wide allocator observer on the transition hot path.
        """
        if not isinstance(executable, CertifiedTorchExecutable):
            raise QualificationError("qualification requires a sealed executable")
        if len(observations) < 2:
            raise QualificationError("qualification needs two warm observations")
        allocated: list[int] = []
        reserved: list[int] = []
        for observation in observations:
            growth = getattr(observation, "allocated_growth_bytes", None)
            reserve = getattr(observation, "reserved_growth_bytes", None)
            if type(growth) is not int or type(reserve) is not int:
                raise QualificationError("qualification observation lacks CUDA allocator growth")
            allocated.append(growth)
            reserved.append(reserve)
        return cls(
            manifest_digest=executable.manifest.digest,
            plan_digest=executable.descriptor().plan_digest,
            toolchain_identity=executable.manifest.toolchain_identity,
            runner_count=executable.runner_count, lane_count=lane_count,
            warm_samples=len(observations),
            allocated_growth_bytes=max(allocated),
            reserved_growth_bytes=max(reserved), output_bytes=output_bytes,
            retained_output=retained_output,
            no_new_data_backing_after_warmup=no_new_data_backing_after_warmup,
            integrated_authority_path=integrated_authority_path,
            provenance=provenance,
        )


class FullPathQualificationCollector:
    """Collect only completed authority-path qualification intervals.

    This object is deliberately external to ``ExecutionLane``.  It may use
    allocator telemetry and event safety during a fresh-worker qualification
    run, neither of which belongs on the normal transition hot path.  Callers
    must begin immediately before authority submission and complete only after
    publication plus retained-output observation.
    """

    def __init__(self, *, executable: CertifiedTorchExecutable, lane_count: int,
                 physical_authority: Any,
                 data_allocation_counter: Callable[[], int]) -> None:
        if not isinstance(executable, CertifiedTorchExecutable):
            raise QualificationError("full-path collector requires a sealed executable")
        if type(lane_count) is not int or lane_count < 1:
            raise QualificationError("full-path collector lane count is invalid")
        if not callable(getattr(physical_authority, "begin", None)):
            raise QualificationError("full-path collector requires allocator telemetry")
        if not callable(data_allocation_counter):
            raise QualificationError("full-path collector requires Data allocation census")
        self.executable = executable
        self.lane_count = lane_count
        self._physical_authority = physical_authority
        self._data_allocation_counter = data_allocation_counter
        self._active: dict[int, tuple[Any, int]] = {}
        self._observations: list[Any] = []
        self._retained_output = True
        self._no_new_data_backing = True
        self._program_permit_issued = False

    def program_permit(self) -> "ArtifactQualificationPermit":
        """Issue this collector's one sealed qualification bootstrap."""
        if self._program_permit_issued or self._active or self._observations:
            raise QualificationError("qualification program permit is unavailable")
        self._program_permit_issued = True
        return ArtifactQualificationPermit(
            self.executable, self.lane_count, _authority=_PERMIT_AUTHORITY,
        )

    def begin(self) -> Any:
        """Start one interval after warmup and before receiver submission."""
        bound = self.executable.resource_bounds()
        ticket = self._physical_authority.begin(
            required_growth_bytes=bound.scratch_bytes + bound.output_bytes,
        )
        key = id(ticket)
        if key in self._active:
            raise QualificationError("qualification interval identity collision")
        self._active[key] = (ticket, int(self._data_allocation_counter()))
        return ticket

    def complete(self, ticket: Any, *, output_nbytes: int, output_retained: bool,
                 authority_published: bool, terminal_safe: bool) -> None:
        """Complete only after one successful authority transaction."""
        active = self._active.pop(id(ticket), None)
        if active is None or active[0] is not ticket:
            raise QualificationError("qualification interval is stale")
        if not authority_published or not terminal_safe:
            raise QualificationError("qualification interval did not complete authority publication")
        if type(output_nbytes) is not int or output_nbytes < 0:
            raise QualificationError("qualification output size is invalid")
        if output_nbytes > self.executable.resource_bounds().output_bytes:
            raise QualificationError("qualification output exceeds sealed bound")
        observation = ticket.finish()
        if int(self._data_allocation_counter()) != active[1]:
            self._no_new_data_backing = False
            raise QualificationError("qualification observed post-warmup Data allocation")
        self._retained_output = self._retained_output and output_retained
        self._observations.append(observation)

    def seal(self, *, provenance: Mapping[str, Any]) -> ArtifactResourceQualification:
        if self._active:
            raise QualificationError("qualification has an incomplete interval")
        if len(self._observations) < 2:
            raise QualificationError("qualification needs two completed full-path intervals")
        return ArtifactResourceQualification.from_warm_observations(
            executable=self.executable, lane_count=self.lane_count,
            observations=tuple(self._observations),
            output_bytes=self.executable.resource_bounds().output_bytes,
            retained_output=self._retained_output,
            no_new_data_backing_after_warmup=self._no_new_data_backing,
            integrated_authority_path=True, provenance=provenance,
        )


_PERMIT_AUTHORITY = object()


class ArtifactQualificationPermit:
    """One-use physical bootstrap; never authorizes test artifacts/publishers."""

    def __init__(
        self, executable: CertifiedTorchExecutable, lane_count: int, *,
        _authority: object,
    ) -> None:
        if _authority is not _PERMIT_AUTHORITY:
            raise QualificationError("qualification permit construction is private")
        self._executable = executable
        self._lane_count = lane_count
        self._claimed = False
        self._lock = threading.Lock()

    def claim_for(
        self, executable: CertifiedTorchExecutable, *, lane_count: int,
    ) -> None:
        with self._lock:
            if self._claimed:
                raise QualificationError("qualification permit was already consumed")
            if executable is not self._executable or lane_count != self._lane_count:
                raise QualificationError("qualification permit targets another arena")
            if executable.is_test_artifact or executable.execution_device.type != "cuda":
                raise QualificationError(
                    "qualification permit requires a sealed CUDA artifact"
                )
            self._claimed = True


__all__ = [
    "ArtifactQualificationPermit", "ArtifactResourceQualification",
    "FullPathQualificationCollector", "QualificationError",
]
