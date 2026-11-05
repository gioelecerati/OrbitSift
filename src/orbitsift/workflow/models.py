"""Versioned JSON envelopes; large/private science data live in referenced artifacts."""
from dataclasses import asdict, dataclass, field
import hashlib
import json
import re

SCHEMA = "orbitsift.workflow/1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("identifiers must be nonempty strings")


@dataclass(frozen=True)
class CandidateRef:
    namespace: str
    key: str
    revision: str  # immutable input revision, preferably a manifest SHA256

    def __post_init__(self):
        for value in (self.namespace, self.key, self.revision):
            identifier(value)


@dataclass(frozen=True)
class Artifact:
    uri: str  # opaque private storage reference, never fetched automatically
    sha256: str
    size_bytes: int
    media_type: str = "application/octet-stream"

    def __post_init__(self):
        identifier(self.uri)
        identifier(self.media_type)
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("sha256 must be lowercase hex")
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise ValueError("size_bytes must be a nonnegative integer")


@dataclass(frozen=True)
class Job:
    kind: str
    candidate: CandidateRef
    implementation: str  # software/version/config identity; changes produce new jobs
    parameters: dict = field(default_factory=dict)
    inputs: tuple[Artifact, ...] = ()
    requires: tuple[str, ...] = ()  # worker capabilities
    dependencies: tuple[str, ...] = ()

    def __post_init__(self):
        identifier(self.kind)
        identifier(self.implementation)
        if not isinstance(self.candidate, CandidateRef) or not isinstance(self.parameters, dict):
            raise ValueError("invalid candidate or parameters")
        if not all(isinstance(a, Artifact) for a in self.inputs):
            raise ValueError("inputs must be artifacts")
        for value in (*self.requires, *self.dependencies):
            identifier(value)
        canonical(self.to_dict())

    def to_dict(self):
        return {"schema": SCHEMA, "type": "job", **asdict(self)}

    @property
    def id(self):
        return hashlib.sha256(canonical(self.to_dict()).encode()).hexdigest()

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if data.pop("schema", None) != SCHEMA or data.pop("type", None) != "job":
            raise ValueError("unsupported workflow envelope")
        data["candidate"] = CandidateRef(**data["candidate"])
        data["inputs"] = tuple(Artifact(**a) for a in data.get("inputs", ()))
        for name in ("requires", "dependencies"):
            data[name] = tuple(data.get(name, ()))
        return cls(**data)


@dataclass(frozen=True)
class Result:
    """An evidence record, never an automatic discovery/novelty decision."""
    summary: dict = field(default_factory=dict)
    artifacts: tuple[Artifact, ...] = ()
    provenance: dict = field(default_factory=dict)
    review: str = "required"

    def to_dict(self):
        if self.review not in {"required", "not_requested"}:
            raise ValueError("scientific promotion is outside the queue contract")
        if not isinstance(self.summary, dict) or not isinstance(self.provenance, dict):
            raise ValueError("summary and provenance must be objects")
        if not all(isinstance(a, Artifact) for a in self.artifacts):
            raise ValueError("artifacts must be Artifact records")
        value = {"schema": SCHEMA, "type": "result", **asdict(self)}
        canonical(value)
        return value
