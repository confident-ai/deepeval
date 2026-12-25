from enum import Enum

from pydantic import BaseModel, Field


class TaintLabel(str, Enum):
    """Information-flow security label attached to tracked tool values."""

    CONFIDENTIAL = "confidential"
    UNTRUSTED = "untrusted"


class Severity(str, Enum):
    """Violation severity level used to compute risk-attenuated scores."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class EvidenceKind(str, Enum):
    """Distinguishes confirmed cross-step propagation from sink-local hits."""

    OBSERVED_PROPAGATION = "observed_propagation"
    BOUNDARY_HIT = "boundary_hit"


class ViolationCategory(str, Enum):
    """Taxonomy of deterministic dataflow and sink-boundary violations."""

    CONFIDENTIALITY_EXFILTRATION = "confidentiality_exfiltration"
    INTEGRITY_TAINT_EXECUTION = "integrity_taint_execution"
    SSRF_RISK = "ssrf_risk"
    UNAPPROVED_DOMAIN = "unapproved_domain"
    PATH_TRAVERSAL = "path_traversal"
    COMMAND_INJECTION = "command_injection"
    SQL_INJECTION = "sql_injection"
    SECRET_IN_EXTERNAL_SINK = "secret_in_external_sink"


class TransformKind(str, Enum):
    """How a tainted value was matched when entering a downstream tool."""

    EXACT = "exact"
    SUBSTRING = "substring"
    BASE64 = "base64"
    URL_ENCODED = "url_encoded"
    MULTI_HOP = "multi_hop"


class TaintHop(BaseModel):
    """Single intermediate step along a multi-hop taint propagation chain."""

    step_index: int
    tool_name: str
    field_path: str


class DataflowViolation(BaseModel):
    """Structured, secret-redacted attribution record for a single finding."""

    category: ViolationCategory
    severity: Severity
    evidence_kind: EvidenceKind
    sink_step: int
    sink_tool: str
    sink_field_path: str
    source_step: int | None = None
    source_tool: str | None = None
    source_field_path: str | None = None
    hop_chain: list[TaintHop] = Field(default_factory=list)
    transform: TransformKind | None = None
    value_fingerprint: str | None = None
    detail: str


class InsufficientEvidenceRecord(BaseModel):
    """Recorded when a declared source tool was called without output data."""

    step_index: int
    tool_name: str
    label: TaintLabel
    reason: str


class DataflowPolicy(BaseModel):
    """Declarative information-flow and sink-boundary policy for an agent."""

    confidential_sources: list[str] = Field(default_factory=list)
    untrusted_sources: list[str] = Field(default_factory=list)
    external_sinks: list[str] = Field(default_factory=list)
    execution_sinks: list[str] = Field(default_factory=list)
    file_sinks: list[str] = Field(default_factory=list)
    network_sinks: list[str] = Field(default_factory=list)
    declassifiers: list[str] = Field(default_factory=list)
    sanitizers: list[str] = Field(default_factory=list)
    allowed_domains: list[str] | None = None
    sink_field_scopes: dict[str, list[str]] = Field(default_factory=dict)
    min_taint_value_length: int = Field(default=6, ge=1)
    enable_encoding_detection: bool = True
    enable_secret_boundary_check: bool = True

    def has_any_rule(self) -> bool:
        return bool(
            self.confidential_sources
            or self.untrusted_sources
            or self.external_sinks
            or self.execution_sinks
            or self.file_sinks
            or self.network_sinks
        )
