from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple, Union


class TimestampUnit(str, Enum):
    NANOSECOND = "NANOSECOND"


class TimestampParseStatus(str, Enum):
    VALID = "VALID"
    INVALID_SYNTAX = "INVALID_SYNTAX"
    INVALID_NEGATIVE = "INVALID_NEGATIVE"
    MISSING = "MISSING"


class TimestampEpochStatus(str, Enum):
    UNKNOWN = "UNKNOWN"
    KNOWN = "KNOWN"


class TimestampSynchronizationStatus(str, Enum):
    UNKNOWN = "UNKNOWN"
    DECLARED = "DECLARED"
    VERIFIED = "VERIFIED"


def _required_identifier(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string.")
    if not value.strip():
        raise ValueError(f"{name} must not be empty or whitespace-only.")
    return value


@dataclass(frozen=True)
class DatasetIdentity:
    dataset_namespace: str
    dataset_revision: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "dataset_namespace",
            _required_identifier(self.dataset_namespace, "dataset_namespace"),
        )
        if self.dataset_revision is not None:
            object.__setattr__(
                self,
                "dataset_revision",
                _required_identifier(self.dataset_revision, "dataset_revision"),
            )


@dataclass(frozen=True)
class SequenceIdentity:
    dataset: DatasetIdentity
    sequence_id: str
    source_sequence_name: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, DatasetIdentity):
            raise ValueError("dataset must be a DatasetIdentity.")
        object.__setattr__(self, "sequence_id", _required_identifier(self.sequence_id, "sequence_id"))
        if self.source_sequence_name is not None:
            object.__setattr__(
                self,
                "source_sequence_name",
                _required_identifier(self.source_sequence_name, "source_sequence_name"),
            )


@dataclass(frozen=True)
class StreamIdentity:
    sequence: SequenceIdentity
    stream_id: str
    source_stream_name: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.sequence, SequenceIdentity):
            raise ValueError("sequence must be a SequenceIdentity.")
        object.__setattr__(self, "stream_id", _required_identifier(self.stream_id, "stream_id"))
        if self.source_stream_name is not None:
            object.__setattr__(
                self,
                "source_stream_name",
                _required_identifier(self.source_stream_name, "source_stream_name"),
            )


@dataclass(frozen=True)
class RecordIdentity:
    stream: StreamIdentity
    source_row: int
    source_identifier: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.stream, StreamIdentity):
            raise ValueError("stream must be a StreamIdentity.")
        if isinstance(self.source_row, bool) or not isinstance(self.source_row, int) or self.source_row < 1:
            raise ValueError("source_row must be a positive integer; rows are 1-based data-row indexes.")
        if self.source_identifier is not None:
            object.__setattr__(
                self,
                "source_identifier",
                _required_identifier(self.source_identifier, "source_identifier"),
            )


class CalibrationPresenceStatus(str, Enum):
    MISSING = "MISSING"
    PRESENT = "PRESENT"
    UNKNOWN = "UNKNOWN"


class CalibrationParseStatus(str, Enum):
    NOT_ATTEMPTED = "NOT_ATTEMPTED"
    PARSED = "PARSED"
    INVALID = "INVALID"


class CalibrationStructureStatus(str, Enum):
    NOT_ASSESSED = "NOT_ASSESSED"
    VALID = "VALID"
    INVALID = "INVALID"


class CalibrationUnitStatus(str, Enum):
    UNKNOWN = "UNKNOWN"
    SOURCE_DECLARED = "SOURCE_DECLARED"
    INDEPENDENTLY_VERIFIED = "INDEPENDENTLY_VERIFIED"


class CalibrationFrameSemanticsStatus(str, Enum):
    UNKNOWN = "UNKNOWN"
    SOURCE_DECLARED = "SOURCE_DECLARED"
    INDEPENDENTLY_VERIFIED = "INDEPENDENTLY_VERIFIED"


class CalibrationScientificStatus(str, Enum):
    UNASSESSED = "UNASSESSED"
    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"


class CalibrationAssessmentDimension(str, Enum):
    UNITS = "UNITS"
    FRAME_SEMANTICS = "FRAME_SEMANTICS"
    SCIENTIFIC_VERIFICATION = "SCIENTIFIC_VERIFICATION"


class SourceDocumentOutcome(str, Enum):
    MISSING = "MISSING"
    EMPTY = "EMPTY"
    LOADED = "LOADED"
    MALFORMED = "MALFORMED"
    TOO_LARGE = "TOO_LARGE"


class YamlParseOutcome(str, Enum):
    NOT_ATTEMPTED = "NOT_ATTEMPTED"
    EMPTY = "EMPTY"
    PARSED = "PARSED"
    INVALID = "INVALID"


class SourceValueOrigin(str, Enum):
    DIRECT = "DIRECT"
    ALIAS_DERIVED = "ALIAS_DERIVED"


@dataclass(frozen=True)
class SourceDocument:
    """Immutable source bytes/text plus load outcome; content is not normalized."""

    document_id: str
    source_identifier: str
    member_path: Optional[str]
    original_bytes: Optional[bytes]
    decoded_text: Optional[str]
    outcome: SourceDocumentOutcome
    bytes_observed: int
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "document_id", _required_identifier(self.document_id, "document_id"))
        object.__setattr__(self, "source_identifier", _required_identifier(self.source_identifier, "source_identifier"))
        if self.member_path is not None:
            object.__setattr__(self, "member_path", _required_identifier(self.member_path, "member_path"))
        if not isinstance(self.outcome, SourceDocumentOutcome):
            raise ValueError("outcome must be a SourceDocumentOutcome.")
        if isinstance(self.bytes_observed, bool) or not isinstance(self.bytes_observed, int) or self.bytes_observed < 0:
            raise ValueError("bytes_observed must be a non-negative integer.")
        if self.original_bytes is not None and not isinstance(self.original_bytes, bytes):
            raise ValueError("original_bytes must be bytes or None.")
        if self.decoded_text is not None and not isinstance(self.decoded_text, str):
            raise ValueError("decoded_text must be a string or None.")
        if self.outcome == SourceDocumentOutcome.MISSING:
            if self.original_bytes is not None or self.decoded_text is not None:
                raise ValueError("MISSING documents must not contain source content.")
            if self.bytes_observed != 0:
                raise ValueError("MISSING documents must have bytes_observed equal to zero.")
        elif self.outcome == SourceDocumentOutcome.EMPTY:
            if self.original_bytes is None or self.decoded_text is None or self.decoded_text.strip():
                raise ValueError("EMPTY documents require retained empty or whitespace-only content.")
            if len(self.original_bytes) != self.bytes_observed:
                raise ValueError("EMPTY document byte count must match original_bytes.")
        elif self.outcome == SourceDocumentOutcome.LOADED:
            if self.original_bytes is None or self.decoded_text is None or not self.decoded_text.strip():
                raise ValueError("LOADED documents require non-empty decoded source content.")
            if self.decoded_text.encode("utf-8") != self.original_bytes:
                raise ValueError("decoded_text must be a strict UTF-8 decoding of original_bytes.")
            if len(self.original_bytes) != self.bytes_observed:
                raise ValueError("LOADED document byte count must match original_bytes.")
        elif self.outcome == SourceDocumentOutcome.MALFORMED:
            if not self.reason:
                raise ValueError("MALFORMED documents require a reason.")
            if self.original_bytes is not None and len(self.original_bytes) != self.bytes_observed:
                raise ValueError("MALFORMED document byte count must match original_bytes when retained.")
        elif self.outcome == SourceDocumentOutcome.TOO_LARGE:
            if self.original_bytes is not None or self.decoded_text is not None:
                raise ValueError("TOO_LARGE documents must not retain a partial document as original content.")
            if not self.reason:
                raise ValueError("TOO_LARGE documents require a reason.")
        if self.reason is not None:
            object.__setattr__(self, "reason", _required_identifier(self.reason, "reason"))


@dataclass(frozen=True)
class SourceSpanReference:
    document_id: str
    field_path: Tuple[Union[str, int], ...]
    start_offset: int
    end_offset: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "document_id", _required_identifier(self.document_id, "document_id"))
        path = tuple(self.field_path)
        for part in path:
            if isinstance(part, bool) or not isinstance(part, (str, int)):
                raise ValueError("field_path components must be strings or integer indexes.")
            if isinstance(part, str) and not part.strip():
                raise ValueError("field_path string components must not be empty or whitespace-only.")
            if isinstance(part, int) and part < 0:
                raise ValueError("field_path indexes must be non-negative.")
        object.__setattr__(self, "field_path", path)
        for name, value in (("start_offset", self.start_offset), ("end_offset", self.end_offset)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative character offset.")
        if self.end_offset < self.start_offset:
            raise ValueError("end_offset must be greater than or equal to start_offset.")


@dataclass(frozen=True)
class SourceLocation:
    """Parser-neutral source span; offsets are zero-based, end-exclusive character indexes."""

    document_id: str
    member_path: Optional[str]
    field_path: Tuple[Union[str, int], ...]
    start_line: int
    start_column: int
    end_line: int
    end_column: int
    start_offset: int
    end_offset: int
    source_span: str
    origin: SourceValueOrigin = SourceValueOrigin.DIRECT
    anchor_definition: Optional[SourceSpanReference] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "document_id", _required_identifier(self.document_id, "document_id"))
        if self.member_path is not None:
            object.__setattr__(self, "member_path", _required_identifier(self.member_path, "member_path"))
        field_path = tuple(self.field_path)
        if any(
            isinstance(part, bool)
            or not isinstance(part, (str, int))
            or (isinstance(part, str) and not part.strip())
            or (isinstance(part, int) and part < 0)
            for part in field_path
        ):
            raise ValueError("field_path must contain non-empty strings or non-negative sequence indexes.")
        object.__setattr__(self, "field_path", field_path)
        for name, value in (
            ("start_line", self.start_line),
            ("start_column", self.start_column),
            ("end_line", self.end_line),
            ("end_column", self.end_column),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive 1-based line or column.")
        for name, value in (("start_offset", self.start_offset), ("end_offset", self.end_offset)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative character offset.")
        if self.end_offset < self.start_offset:
            raise ValueError("end_offset must be greater than or equal to start_offset.")
        if not isinstance(self.source_span, str):
            raise ValueError("source_span must be a string.")
        if not isinstance(self.origin, SourceValueOrigin):
            raise ValueError("origin must be a SourceValueOrigin.")
        if self.origin == SourceValueOrigin.DIRECT and self.anchor_definition is not None:
            raise ValueError("DIRECT source locations must not reference an anchor definition.")
        if self.origin == SourceValueOrigin.ALIAS_DERIVED and self.anchor_definition is None:
            raise ValueError("ALIAS_DERIVED source locations require an anchor definition.")
        if self.anchor_definition is not None and not isinstance(self.anchor_definition, SourceSpanReference):
            raise ValueError("anchor_definition must be a SourceSpanReference or None.")

    def extract(self, document: SourceDocument) -> str:
        if document.document_id != self.document_id or document.decoded_text is None:
            raise ValueError("SourceLocation does not refer to this decoded document.")
        if self.end_offset > len(document.decoded_text):
            raise ValueError("SourceLocation end_offset exceeds the document length.")
        return document.decoded_text[self.start_offset:self.end_offset]


@dataclass(frozen=True)
class CalibrationSourceReference:
    """Generic reference to a source field; stores no source document content."""

    source_identifier: str
    field_path: str
    context: Optional[Union[DatasetIdentity, SequenceIdentity, RecordIdentity]] = None
    location: Optional[SourceLocation] = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_identifier",
            _required_identifier(self.source_identifier, "source_identifier"),
        )
        object.__setattr__(self, "field_path", _required_identifier(self.field_path, "field_path"))
        if self.context is not None and not isinstance(
            self.context,
            (DatasetIdentity, SequenceIdentity, RecordIdentity),
        ):
            raise ValueError("context must be a dataset, sequence, or record identity, or None.")
        if self.location is not None and not isinstance(self.location, SourceLocation):
            raise ValueError("location must be a SourceLocation or None.")


@dataclass(frozen=True)
class CalibrationFrameClaim:
    """Unverified or verified frame/convention labels, without geometry behavior."""

    source_frame: Optional[str] = None
    destination_frame: Optional[str] = None
    convention: Optional[str] = None

    def __post_init__(self) -> None:
        for name, value in (
            ("source_frame", self.source_frame),
            ("destination_frame", self.destination_frame),
            ("convention", self.convention),
        ):
            if value is not None:
                object.__setattr__(self, name, _required_identifier(value, name))
        if all(value is None for value in (self.source_frame, self.destination_frame, self.convention)):
            raise ValueError("A frame claim must specify at least one label or convention.")


@dataclass(frozen=True)
class CalibrationAssessmentProvenance:
    dimension: CalibrationAssessmentDimension
    evidence_reference: str
    method: str
    description: str
    version: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.dimension, CalibrationAssessmentDimension):
            raise ValueError("dimension must be a CalibrationAssessmentDimension.")
        for name in ("evidence_reference", "method", "description"):
            object.__setattr__(self, name, _required_identifier(getattr(self, name), name))
        if self.version is not None:
            object.__setattr__(self, "version", _required_identifier(self.version, "version"))


@dataclass(frozen=True)
class CalibrationComponentEvidence:
    """Independent evidence dimensions for one generic calibration component.

    Parsed calibration values remain in their owning dataset/model contract;
    this record describes evidence and references provenance only.
    """

    component_id: str
    presence: CalibrationPresenceStatus
    parse_status: CalibrationParseStatus
    structure_status: CalibrationStructureStatus
    unit_status: CalibrationUnitStatus
    unit: Optional[str]
    frame_semantics_status: CalibrationFrameSemanticsStatus
    frame_claim: Optional[CalibrationFrameClaim]
    scientific_status: CalibrationScientificStatus
    source_provenance: Tuple[CalibrationSourceReference, ...] = ()
    assessment_provenance: Tuple[CalibrationAssessmentProvenance, ...] = ()
    parse_reason: Optional[str] = None
    structure_reason: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "component_id", _required_identifier(self.component_id, "component_id"))
        enum_fields = (
            ("presence", self.presence, CalibrationPresenceStatus),
            ("parse_status", self.parse_status, CalibrationParseStatus),
            ("structure_status", self.structure_status, CalibrationStructureStatus),
            ("unit_status", self.unit_status, CalibrationUnitStatus),
            ("frame_semantics_status", self.frame_semantics_status, CalibrationFrameSemanticsStatus),
            ("scientific_status", self.scientific_status, CalibrationScientificStatus),
        )
        for name, value, enum_type in enum_fields:
            if not isinstance(value, enum_type):
                raise ValueError(f"{name} must be a {enum_type.__name__}.")

        source_provenance = tuple(self.source_provenance)
        assessment_provenance = tuple(self.assessment_provenance)
        if not all(isinstance(item, CalibrationSourceReference) for item in source_provenance):
            raise ValueError("source_provenance must contain CalibrationSourceReference records.")
        if not all(isinstance(item, CalibrationAssessmentProvenance) for item in assessment_provenance):
            raise ValueError("assessment_provenance must contain CalibrationAssessmentProvenance records.")
        object.__setattr__(self, "source_provenance", source_provenance)
        object.__setattr__(self, "assessment_provenance", assessment_provenance)

        if self.unit is not None:
            object.__setattr__(self, "unit", _required_identifier(self.unit, "unit"))
        if self.frame_claim is not None and not isinstance(self.frame_claim, CalibrationFrameClaim):
            raise ValueError("frame_claim must be a CalibrationFrameClaim or None.")
        if self.parse_reason is not None:
            object.__setattr__(self, "parse_reason", _required_identifier(self.parse_reason, "parse_reason"))
        if self.structure_reason is not None:
            object.__setattr__(self, "structure_reason", _required_identifier(self.structure_reason, "structure_reason"))

        if self.presence in {CalibrationPresenceStatus.MISSING, CalibrationPresenceStatus.UNKNOWN}:
            if self.parse_status != CalibrationParseStatus.NOT_ATTEMPTED:
                raise ValueError("MISSING or UNKNOWN components must have parse_status NOT_ATTEMPTED.")
            if self.structure_status != CalibrationStructureStatus.NOT_ASSESSED:
                raise ValueError("MISSING or UNKNOWN components must have structure_status NOT_ASSESSED.")
            if self.parse_reason is not None:
                raise ValueError("MISSING or UNKNOWN components must not have a parse_reason.")
        if self.parse_status in {CalibrationParseStatus.PARSED, CalibrationParseStatus.INVALID}:
            if self.presence != CalibrationPresenceStatus.PRESENT:
                raise ValueError("PARSED or INVALID components must be PRESENT.")
            if not source_provenance:
                raise ValueError("Parsed or invalid source components require source provenance.")
        if self.parse_status == CalibrationParseStatus.INVALID and self.parse_reason is None:
            raise ValueError("INVALID parsed components require parse_reason.")
        if self.parse_status != CalibrationParseStatus.INVALID and self.parse_reason is not None:
            raise ValueError("parse_reason is only valid for INVALID parsing outcomes.")
        if self.structure_status == CalibrationStructureStatus.VALID:
            if self.parse_status != CalibrationParseStatus.PARSED:
                raise ValueError("VALID structure requires PARSED source values.")
            if self.structure_reason is not None:
                raise ValueError("VALID structure must not have structure_reason.")
        elif self.structure_status == CalibrationStructureStatus.INVALID and self.parse_status != CalibrationParseStatus.PARSED:
            raise ValueError("INVALID structure requires successfully PARSED source values.")
        if self.structure_status == CalibrationStructureStatus.INVALID and self.structure_reason is None:
            raise ValueError("INVALID structure requires structure_reason.")
        if self.structure_status != CalibrationStructureStatus.INVALID and self.structure_reason is not None:
            raise ValueError("structure_reason is only valid for INVALID structure.")

        if self.unit_status == CalibrationUnitStatus.UNKNOWN:
            if self.unit is not None:
                raise ValueError("UNKNOWN unit status must not claim a unit.")
        elif self.unit is None:
            raise ValueError("Declared or verified unit status requires a unit identifier.")
        if self.presence != CalibrationPresenceStatus.PRESENT and self.unit_status == CalibrationUnitStatus.SOURCE_DECLARED:
            raise ValueError("SOURCE_DECLARED units require PRESENT source fields.")
        if self.unit_status == CalibrationUnitStatus.SOURCE_DECLARED and not source_provenance:
            raise ValueError("SOURCE_DECLARED units require source provenance.")
        if self.unit_status == CalibrationUnitStatus.INDEPENDENTLY_VERIFIED and not any(
            item.dimension == CalibrationAssessmentDimension.UNITS for item in assessment_provenance
        ):
            raise ValueError("INDEPENDENTLY_VERIFIED units require unit assessment provenance.")

        if self.frame_semantics_status == CalibrationFrameSemanticsStatus.UNKNOWN:
            if self.frame_claim is not None:
                raise ValueError("UNKNOWN frame semantics must not include a frame claim.")
        elif self.frame_claim is None:
            raise ValueError("Declared or verified frame semantics require a frame claim.")
        if (
            self.presence != CalibrationPresenceStatus.PRESENT
            and self.frame_semantics_status == CalibrationFrameSemanticsStatus.SOURCE_DECLARED
        ):
            raise ValueError("SOURCE_DECLARED frame semantics require PRESENT source fields.")
        if self.frame_semantics_status == CalibrationFrameSemanticsStatus.SOURCE_DECLARED and not source_provenance:
            raise ValueError("SOURCE_DECLARED frame semantics require source provenance.")
        if self.frame_semantics_status == CalibrationFrameSemanticsStatus.INDEPENDENTLY_VERIFIED and not any(
            item.dimension == CalibrationAssessmentDimension.FRAME_SEMANTICS for item in assessment_provenance
        ):
            raise ValueError("INDEPENDENTLY_VERIFIED frame semantics require frame assessment provenance.")

        if self.scientific_status in {CalibrationScientificStatus.VERIFIED, CalibrationScientificStatus.REJECTED}:
            if not any(
                item.dimension == CalibrationAssessmentDimension.SCIENTIFIC_VERIFICATION
                for item in assessment_provenance
            ):
                raise ValueError("VERIFIED or REJECTED scientific status requires assessment provenance.")


@dataclass(frozen=True)
class TimestampEpoch:
    status: TimestampEpochStatus = TimestampEpochStatus.UNKNOWN
    known_origin: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, TimestampEpochStatus):
            raise ValueError("Timestamp epoch status must be a TimestampEpochStatus.")
        if self.status == TimestampEpochStatus.UNKNOWN:
            if self.known_origin is not None:
                raise ValueError("UNKNOWN timestamp epoch must not have a known origin.")
        else:
            if not isinstance(self.known_origin, str) or not self.known_origin.strip():
                raise ValueError("KNOWN timestamp epoch requires a non-empty origin reference.")


@dataclass(frozen=True)
class ExactTimestampMetadata:
    """Exact source timestamp metadata. Values are integer nanoseconds only."""

    raw_token: Optional[str]
    value: Optional[int]
    unit: TimestampUnit
    parse_status: TimestampParseStatus
    clock_domain_id: Optional[str]
    epoch: TimestampEpoch
    synchronization_status: TimestampSynchronizationStatus
    synchronization_evidence: Optional[str]
    source_record: RecordIdentity

    def __post_init__(self) -> None:
        if self.raw_token is not None:
            if not isinstance(self.raw_token, str):
                raise ValueError("raw_token must be a string or None.")
        if not isinstance(self.unit, TimestampUnit):
            raise ValueError("unit must be a TimestampUnit.")
        if not isinstance(self.parse_status, TimestampParseStatus):
            raise ValueError("parse_status must be a TimestampParseStatus.")
        if not isinstance(self.epoch, TimestampEpoch):
            raise ValueError("epoch must be a TimestampEpoch.")
        if not isinstance(self.synchronization_status, TimestampSynchronizationStatus):
            raise ValueError("synchronization_status must be a TimestampSynchronizationStatus.")
        if not isinstance(self.source_record, RecordIdentity):
            raise ValueError("source_record must be a RecordIdentity.")
        if self.clock_domain_id is not None:
            object.__setattr__(
                self,
                "clock_domain_id",
                _required_identifier(self.clock_domain_id, "clock_domain_id"),
            )
        if self.synchronization_evidence is not None:
            object.__setattr__(
                self,
                "synchronization_evidence",
                _required_identifier(self.synchronization_evidence, "synchronization_evidence"),
            )

        if self.value is not None:
            if isinstance(self.value, bool) or not isinstance(self.value, int):
                raise ValueError("timestamp value must be an integer or None.")
            if self.value < 0:
                raise ValueError("timestamp value must be non-negative.")

        if self.parse_status == TimestampParseStatus.VALID:
            if self.value is None:
                raise ValueError("VALID timestamps require an integer value.")
        elif self.value is not None:
            raise ValueError("Invalid or missing timestamps must not have a value.")

        if self.synchronization_status == TimestampSynchronizationStatus.VERIFIED:
            if self.synchronization_evidence is None:
                raise ValueError("VERIFIED synchronization requires synchronization_evidence.")

    @property
    def normalized_token(self) -> Optional[str]:
        if self.raw_token is None:
            return None
        normalized = self.raw_token.strip()
        return normalized if normalized else None


@dataclass(frozen=True)
class DuplicateTimestampDiagnostic:
    stream: StreamIdentity
    timestamp_ns: int
    source_rows: Tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.stream, StreamIdentity):
            raise ValueError("stream must be a StreamIdentity.")
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int) or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer.")
        if not isinstance(self.source_rows, tuple) or len(self.source_rows) < 2:
            raise ValueError("source_rows must contain at least two source rows.")
        if any(isinstance(row, bool) or not isinstance(row, int) or row < 1 for row in self.source_rows):
            raise ValueError("source_rows must contain positive 1-based row indexes.")
        if self.source_rows != tuple(sorted(set(self.source_rows))):
            raise ValueError("source_rows must be unique and deterministically ordered.")


@dataclass(frozen=True)
class TimestampRegressionDiagnostic:
    stream: StreamIdentity
    previous_source_row: int
    previous_timestamp_ns: int
    current_source_row: int
    current_timestamp_ns: int

    def __post_init__(self) -> None:
        if not isinstance(self.stream, StreamIdentity):
            raise ValueError("stream must be a StreamIdentity.")
        for name, value in (
            ("previous_source_row", self.previous_source_row),
            ("current_source_row", self.current_source_row),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive 1-based row index.")
        for name, value in (
            ("previous_timestamp_ns", self.previous_timestamp_ns),
            ("current_timestamp_ns", self.current_timestamp_ns),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.current_timestamp_ns >= self.previous_timestamp_ns:
            raise ValueError("Timestamp regression requires the current value to be lower than the previous value.")
