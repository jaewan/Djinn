"""Content-bound composition of admitted programs and one Text manifest."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
from typing import Any, Mapping

from djinn.tensor_process.artifact import ArtifactManifest
from djinn.tensor_process.artifact_executable import ArtifactTransactionExecutable
from djinn.tensor_process.transaction_contract import TransactionContract


class ProcessImageError(RuntimeError):
    pass


@dataclass(frozen=True)
class TensorProcessProgram:
    executable: ArtifactTransactionExecutable
    contract: TransactionContract

    def __post_init__(self) -> None:
        if not isinstance(self.executable, ArtifactTransactionExecutable):
            raise ProcessImageError("process program requires a whole transaction")
        if not isinstance(self.contract, TransactionContract):
            raise ProcessImageError("process program lacks its transaction contract")
        if self.contract.program_digest != self.executable.program_digest:
            raise ProcessImageError("program and transaction contract differ")
        if self.contract.manifest_digest != self.executable.manifest_digest:
            raise ProcessImageError("program and Text contract differ")

    @property
    def digest(self) -> str:
        return self.contract.digest


class ProcessImage:
    schema = "djinn.process-image/v1"

    def __init__(
        self, *, manifest: ArtifactManifest,
        programs: Mapping[str, TensorProcessProgram], digest: str,
    ) -> None:
        self.manifest = manifest
        self.programs = MappingProxyType(dict(programs))
        self.digest = digest
        self._by_contract = MappingProxyType({
            program.contract.digest: program for program in programs.values()
        })

    @classmethod
    def build(
        cls, *, manifest: ArtifactManifest,
        programs: Mapping[str, TensorProcessProgram],
    ) -> "ProcessImage":
        if not isinstance(manifest, ArtifactManifest):
            raise ProcessImageError("process image requires an ArtifactManifest")
        if not isinstance(programs, Mapping) or not programs:
            raise ProcessImageError("process image requires admitted programs")
        normalized: dict[str, TensorProcessProgram] = {}
        digests: set[str] = set()
        for name in sorted(programs):
            program = programs[name]
            if type(name) is not str or not name:
                raise ProcessImageError("process program name must be non-empty")
            if not isinstance(program, TensorProcessProgram):
                raise ProcessImageError("process image contains an invalid program")
            if program.executable.manifest_digest != manifest.digest:
                raise ProcessImageError("process program belongs to different Text")
            if program.digest in digests:
                raise ProcessImageError("process image repeats a contract digest")
            digests.add(program.digest)
            normalized[name] = program
        body: dict[str, Any] = {
            "schema": cls.schema,
            "manifest": manifest.digest,
            "programs": {
                name: {
                    "contract": program.contract.digest,
                    "program": program.executable.program_digest,
                }
                for name, program in normalized.items()
            },
        }
        digest = hashlib.sha256(json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        ).encode("utf-8")).hexdigest()
        return cls(manifest=manifest, programs=normalized, digest=digest)

    def resolve_contract(self, digest: str) -> TensorProcessProgram:
        try:
            return self._by_contract[digest]
        except KeyError as exc:
            raise ProcessImageError("transaction contract is not in this image") from exc

    def inventory(self) -> dict[str, Any]:
        return {
            "schema": self.schema, "digest": self.digest,
            "manifest_digest": self.manifest.digest,
            "programs": {
                name: program.contract.digest
                for name, program in self.programs.items()
            },
        }


__all__ = ["ProcessImage", "ProcessImageError", "TensorProcessProgram"]
