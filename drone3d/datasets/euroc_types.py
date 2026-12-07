from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping, Optional, Tuple

import numpy as np

from ..geometry.projection import validate_intrinsics
from ..geometry.transforms import SE3, validate_finite_array, validate_homogeneous_transform
from ..geometry.validation import normalize_quaternion, quaternion_to_rotation_matrix
from .contracts import (
    CalibrationComponentEvidence,
    CalibrationFrameClaim,
    CalibrationFrameSemanticsStatus,
    CalibrationParseStatus,
    CalibrationPresenceStatus,
    CalibrationScientificStatus,
    CalibrationSourceReference,
    CalibrationStructureStatus,
    CalibrationUnitStatus,
    DuplicateTimestampDiagnostic,
    ExactTimestampMetadata,
    RecordIdentity,
    DatasetIdentity,
    SequenceIdentity,
    SourceLocation,
    SourceSpanReference,
    SourceValueOrigin,
    TimestampRegressionDiagnostic,
    YamlParseOutcome,
)
from .yaml_source import YamlParserConfig, parse_yaml_document, source_document_from_bytes


def _readonly_copy(value: np.ndarray, *, shape: Tuple[int, ...], name: str) -> np.ndarray:
    array = validate_finite_array(value, name=name)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}.")
    copied = np.array(array, dtype=np.float64, copy=True)
    copied.setflags(write=False)
    return copied


def _readonly_optional_copy(value: Optional[np.ndarray], *, shape: Tuple[int, ...], name: str) -> Optional[np.ndarray]:
    if value is None:
        return None
    return _readonly_copy(value, shape=shape, name=name)


def asl_quaternion_to_saru_wxyz(source_quaternion_wxyz: np.ndarray) -> np.ndarray:
    """Convert an ASL EuRoC scalar-first quaternion to SARU's Hamilton convention.

    The returned quaternion produces the same rotation matrix under SARU's
    generic geometry conversion. The source array is not modified; this
    conversion does not assign a physical frame or resolve S versus B.
    """
    normalized = normalize_quaternion(source_quaternion_wxyz, ordering="wxyz")
    converted = np.array(normalized, dtype=np.float64, copy=True)
    converted[1:] *= -1.0
    converted.setflags(write=False)
    return converted


class EuRoCCalibrationParseOutcome(str, Enum):
    MISSING = "MISSING"
    NOT_ATTEMPTED = "NOT_ATTEMPTED"
    PARSED = "PARSED"
    INVALID = "INVALID"


class EuRoCCalibrationParseSource(str, Enum):
    LEGACY_RAW_TEXT = "LEGACY_RAW_TEXT"
    YAML_PARSER = "YAML_PARSER"
    NOT_ATTEMPTED = "NOT_ATTEMPTED"


class EuRoCCalibrationValueKind(str, Enum):
    STRING = "STRING"
    FLOAT = "FLOAT"
    INTEGER_ARRAY = "INTEGER_ARRAY"
    FLOAT_ARRAY = "FLOAT_ARRAY"
    TRANSFORM_4X4 = "TRANSFORM_4X4"


_SOURCE_VALUE_SERIALIZED_FIELDS = frozenset({
    "schema_version",
    "source_member",
    "source_key",
    "raw_text",
    "outcome",
    "value_kind",
    "parsed_value",
    "reason",
    "expected_length",
    "source_location",
    "presence",
    "parse_source",
})
_SOURCE_LOCATION_SERIALIZED_FIELDS = frozenset({
    "document_id",
    "member_path",
    "field_path",
    "start_line",
    "start_column",
    "end_line",
    "end_column",
    "start_offset",
    "end_offset",
    "source_span",
    "origin",
    "anchor_definition",
})
_SOURCE_SPAN_REFERENCE_SERIALIZED_FIELDS = frozenset({
    "document_id",
    "field_path",
    "start_offset",
    "end_offset",
})


SUPPORTED_CAMERA_DISTORTION_MODELS = frozenset({"radial-tangential"})


def _parse_calibration_source_text(
    raw_text: str,
    value_kind: EuRoCCalibrationValueKind,
    expected_length: Optional[int],
) -> object:
    text = raw_text.strip()
    if not text:
        raise ValueError("Source value is empty or whitespace-only.")

    if value_kind == EuRoCCalibrationValueKind.STRING:
        if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
            text = text[1:-1]
        if not text:
            raise ValueError("Source string is empty.")
        return text

    if value_kind == EuRoCCalibrationValueKind.FLOAT:
        value = float(text)
        if not np.isfinite(value):
            raise ValueError("Source number is not finite.")
        return value

    if value_kind == EuRoCCalibrationValueKind.TRANSFORM_4X4:
        columns = re.search(r"(?m)^\s*cols:\s*(\d+)\s*$", raw_text)
        rows = re.search(r"(?m)^\s*rows:\s*(\d+)\s*$", raw_text)
        data = re.search(r"(?m)^\s*data:\s*\[([^\]]*)\]", raw_text)
        if columns is None or rows is None or data is None:
            raise ValueError("T_BS must contain cols, rows, and data fields.")
        if int(columns.group(1)) != 4 or int(rows.group(1)) != 4:
            raise ValueError("T_BS must declare four columns and four rows.")
        try:
            components = [float(component.strip()) for component in data.group(1).split(",")]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("T_BS contains a non-numeric value.") from exc
    else:
        if not (text.startswith("[") and text.endswith("]")):
            raise ValueError("Array source value must use bracket notation.")
        content = text[1:-1].strip()
        raw_components = [] if not content else content.split(",")
        if value_kind == EuRoCCalibrationValueKind.INTEGER_ARRAY:
            components = [int(component.strip()) for component in raw_components]
        else:
            components = [float(component.strip()) for component in raw_components]

    if expected_length is not None and len(components) != expected_length:
        raise ValueError(f"Expected {expected_length} values, received {len(components)}.")
    if value_kind != EuRoCCalibrationValueKind.INTEGER_ARRAY:
        if not all(np.isfinite(component) for component in components):
            if value_kind == EuRoCCalibrationValueKind.TRANSFORM_4X4:
                raise ValueError("T_BS contains a non-finite value.")
            raise ValueError("Source array contains a non-finite value.")
    return tuple(components)


def _validate_parsed_calibration_value(
    parsed_value: object,
    value_kind: EuRoCCalibrationValueKind,
    expected_length: Optional[int],
) -> None:
    if value_kind == EuRoCCalibrationValueKind.STRING:
        if not isinstance(parsed_value, str) or not parsed_value.strip():
            raise ValueError("Parsed source value must be a non-empty string.")
        return
    if value_kind == EuRoCCalibrationValueKind.FLOAT:
        if isinstance(parsed_value, bool) or not isinstance(parsed_value, (int, float)):
            raise ValueError("Parsed source value must be numeric.")
        if not np.isfinite(parsed_value):
            raise ValueError("Parsed source number is not finite.")
        return
    if not isinstance(parsed_value, tuple):
        raise ValueError("Parsed source array value must be a tuple.")
    if expected_length is not None and len(parsed_value) != expected_length:
        raise ValueError(f"Expected {expected_length} values, received {len(parsed_value)}.")
    if value_kind == EuRoCCalibrationValueKind.INTEGER_ARRAY:
        if any(isinstance(item, bool) or not isinstance(item, int) for item in parsed_value):
            raise ValueError("Parsed integer array contains a non-integer value.")
        return
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in parsed_value):
        raise ValueError("Parsed source array contains a non-numeric value.")
    if not all(np.isfinite(item) for item in parsed_value):
        raise ValueError("Parsed source array contains a non-finite value.")


def _normalize_yaml_calibration_value(
    value: object,
    value_kind: EuRoCCalibrationValueKind,
    expected_length: Optional[int],
) -> object:
    if value_kind == EuRoCCalibrationValueKind.STRING:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Source value must be a non-empty YAML string.")
        return value

    if value_kind == EuRoCCalibrationValueKind.FLOAT:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Source value must be a YAML number.")
        number = float(value)
        if not np.isfinite(number):
            raise ValueError("Source number is not finite.")
        return number

    if value_kind == EuRoCCalibrationValueKind.TRANSFORM_4X4:
        if not isinstance(value, Mapping):
            raise ValueError("T_BS must contain cols, rows, and data fields.")
        columns, rows, data = value.get("cols"), value.get("rows"), value.get("data")
        if (
            isinstance(columns, bool)
            or not isinstance(columns, int)
            or isinstance(rows, bool)
            or not isinstance(rows, int)
            or columns != 4
            or rows != 4
        ):
            raise ValueError("T_BS must declare four columns and four rows.")
        components_value = data
    else:
        components_value = value

    if not isinstance(components_value, (tuple, list)):
        raise ValueError("Array source value must use YAML sequence notation.")
    components = tuple(components_value)
    if expected_length is not None and len(components) != expected_length:
        raise ValueError(f"Expected {expected_length} values, received {len(components)}.")
    if value_kind == EuRoCCalibrationValueKind.INTEGER_ARRAY:
        if any(isinstance(item, bool) or not isinstance(item, int) for item in components):
            raise ValueError("Integer array contains a non-integer value.")
        return components
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in components):
        raise ValueError("Source array contains a non-numeric value.")
    normalized = tuple(float(item) for item in components)
    if not all(np.isfinite(item) for item in normalized):
        if value_kind == EuRoCCalibrationValueKind.TRANSFORM_4X4:
            raise ValueError("T_BS contains a non-finite value.")
        raise ValueError("Source array contains a non-finite value.")
    return normalized


def _yaml_semantics_from_raw_text(
    raw_text: str,
    source_member: str,
    source_key: str,
    value_kind: EuRoCCalibrationValueKind,
    expected_length: Optional[int],
    source_location: Optional[SourceLocation] = None,
) -> object:
    if not raw_text.strip():
        raise ValueError("YAML_PARSER source values require non-empty raw_text.")
    config = YamlParserConfig(
        root_must_be_mapping=False,
    )
    if len(raw_text) > config.max_document_bytes:
        raise ValueError(
            f"YAML_PARSER raw_text exceeds the {config.max_document_bytes} byte limit."
        )

    def parse_fragment(fragment: str) -> object:
        raw_bytes = fragment.encode("utf-8")
        if len(raw_bytes) > config.max_document_bytes:
            raise ValueError(
                f"YAML_PARSER raw_text exceeds the {config.max_document_bytes} byte limit."
            )
        document = source_document_from_bytes(
            raw_bytes,
            source_identifier=f"{source_member}#{source_key}",
            member_path=source_member,
            config=config,
        )
        result = parse_yaml_document(document, config=config)
        if result.outcome != YamlParseOutcome.PARSED:
            raise ValueError("YAML_PARSER raw_text does not contain one valid YAML value.")
        return _normalize_yaml_calibration_value(result.value, value_kind, expected_length)

    try:
        return parse_fragment(raw_text)
    except (TypeError, ValueError, OverflowError) as original_error:
        if source_location is None or source_location.start_column <= 1:
            raise original_error
        indented_fragment = " " * (source_location.start_column - 1) + raw_text
        try:
            return parse_fragment(indented_fragment)
        except (TypeError, ValueError, OverflowError):
            raise original_error


def _same_yaml_semantics(expected: object, actual: object) -> bool:
    if type(expected) is not type(actual):
        return False
    if isinstance(expected, tuple):
        return len(expected) == len(actual) and all(
            _same_yaml_semantics(expected_item, actual_item)
            for expected_item, actual_item in zip(expected, actual)
        )
    return expected == actual


@dataclass(frozen=True)
class EuRoCCalibrationSourceValue:
    """One EuRoC YAML field with exact source text and parse-only evidence."""

    source_member: str
    source_key: str
    raw_text: Optional[str]
    outcome: EuRoCCalibrationParseOutcome
    value_kind: EuRoCCalibrationValueKind
    parsed_value: Optional[object] = None
    reason: Optional[str] = None
    expected_length: Optional[int] = None
    source_location: Optional[SourceLocation] = None
    presence: Optional[CalibrationPresenceStatus] = None
    parse_source: Optional[EuRoCCalibrationParseSource] = None

    @classmethod
    def from_raw_text(
        cls,
        source_member: str,
        source_key: str,
        raw_text: Optional[str],
        value_kind: EuRoCCalibrationValueKind,
        expected_length: Optional[int] = None,
        source_location: Optional[SourceLocation] = None,
    ) -> "EuRoCCalibrationSourceValue":
        if raw_text is None:
            return cls(
                source_member=source_member,
                source_key=source_key,
                raw_text=None,
                outcome=EuRoCCalibrationParseOutcome.MISSING,
                value_kind=value_kind,
                reason="Source key is missing.",
                expected_length=expected_length,
                source_location=source_location,
            )
        try:
            parsed = _parse_calibration_source_text(raw_text, value_kind, expected_length)
        except (TypeError, ValueError, OverflowError) as exc:
            return cls(
                source_member=source_member,
                source_key=source_key,
                raw_text=raw_text,
                outcome=EuRoCCalibrationParseOutcome.INVALID,
                value_kind=value_kind,
                reason=str(exc) or "Source value could not be parsed.",
                expected_length=expected_length,
                source_location=source_location,
            )
        return cls(
            source_member=source_member,
            source_key=source_key,
            raw_text=raw_text,
            outcome=EuRoCCalibrationParseOutcome.PARSED,
            value_kind=value_kind,
            parsed_value=parsed,
            expected_length=expected_length,
            source_location=source_location,
        )

    @classmethod
    def from_parsed_value(
        cls,
        source_member: str,
        source_key: str,
        raw_text: str,
        value_kind: EuRoCCalibrationValueKind,
        parsed_value: object,
        expected_length: Optional[int] = None,
        source_location: Optional[SourceLocation] = None,
    ) -> "EuRoCCalibrationSourceValue":
        """Retain a value already interpreted by the authoritative source parser."""
        return cls(
            source_member=source_member,
            source_key=source_key,
            raw_text=raw_text,
            outcome=EuRoCCalibrationParseOutcome.PARSED,
            value_kind=value_kind,
            parsed_value=parsed_value,
            expected_length=expected_length,
            source_location=source_location,
            parse_source=EuRoCCalibrationParseSource.YAML_PARSER,
        )

    def to_dict(self) -> dict[str, object]:
        """Return a versioned JSON-compatible representation of this source value."""
        location = self.source_location
        anchor = location.anchor_definition if location is not None else None
        serialized_location = None
        if location is not None:
            serialized_location = {
                "document_id": location.document_id,
                "member_path": location.member_path,
                "field_path": list(location.field_path),
                "start_line": location.start_line,
                "start_column": location.start_column,
                "end_line": location.end_line,
                "end_column": location.end_column,
                "start_offset": location.start_offset,
                "end_offset": location.end_offset,
                "source_span": location.source_span,
                "origin": location.origin.value,
                "anchor_definition": None if anchor is None else {
                    "document_id": anchor.document_id,
                    "field_path": list(anchor.field_path),
                    "start_offset": anchor.start_offset,
                    "end_offset": anchor.end_offset,
                },
            }
        parsed_value = self.parsed_value
        if isinstance(parsed_value, tuple):
            parsed_value = list(parsed_value)
        return {
            "schema_version": 1,
            "source_member": self.source_member,
            "source_key": self.source_key,
            "raw_text": self.raw_text,
            "outcome": self.outcome.value,
            "value_kind": self.value_kind.value,
            "parsed_value": parsed_value,
            "reason": self.reason,
            "expected_length": self.expected_length,
            "source_location": serialized_location,
            "presence": self.presence.value,
            "parse_source": self.parse_source.value,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "EuRoCCalibrationSourceValue":
        """Reconstruct a source value emitted by ``to_dict`` (schema version 1)."""
        if not isinstance(data, Mapping):
            raise ValueError("Serialized source value must be a mapping.")

        if any(type(key) is not str for key in data):
            raise ValueError("Serialized source-value keys must be strings.")
        keys = set(data)
        missing_fields = sorted(_SOURCE_VALUE_SERIALIZED_FIELDS - keys)
        unknown_fields = sorted(keys - _SOURCE_VALUE_SERIALIZED_FIELDS)
        if missing_fields or unknown_fields:
            details = []
            if missing_fields:
                details.append(f"missing required fields: {', '.join(missing_fields)}")
            if unknown_fields:
                details.append(f"unknown fields: {', '.join(unknown_fields)}")
            raise ValueError("Serialized source value has " + "; ".join(details) + ".")

        schema_version = data["schema_version"]
        if type(schema_version) is not int:
            raise ValueError("Serialized source-value schema_version must be an integer.")
        if schema_version != 1:
            raise ValueError(f"Unsupported serialized source-value schema version: {schema_version}.")

        def require_string(field_name: str, *, nullable: bool = False) -> Optional[str]:
            value = data[field_name]
            if nullable and value is None:
                return None
            if type(value) is not str:
                expected = "a string or None" if nullable else "a string"
                raise ValueError(f"Serialized {field_name} must be {expected}.")
            return value

        def require_enum(field_name: str, enum_type: type[Enum]) -> Enum:
            value = data[field_name]
            if type(value) is not str:
                raise ValueError(f"Serialized {field_name} must be a string enum value.")
            try:
                return enum_type(value)
            except ValueError as exc:
                raise ValueError(f"Serialized {field_name} has unsupported value {value!r}.") from exc

        source_member = require_string("source_member")
        source_key = require_string("source_key")
        raw_text = require_string("raw_text", nullable=True)
        reason = require_string("reason", nullable=True)
        outcome = require_enum("outcome", EuRoCCalibrationParseOutcome)
        value_kind = require_enum("value_kind", EuRoCCalibrationValueKind)
        presence = require_enum("presence", CalibrationPresenceStatus)
        parse_source = require_enum("parse_source", EuRoCCalibrationParseSource)

        expected_length = data["expected_length"]
        if expected_length is not None and (type(expected_length) is not int or expected_length < 1):
            raise ValueError("Serialized expected_length must be a positive integer or None.")

        parsed_value = data["parsed_value"]
        if parsed_value is not None:
            if type(parsed_value) not in {str, int, float, bool, list}:
                raise ValueError("Serialized parsed_value must be a scalar, list, or None.")
            if isinstance(parsed_value, list) and any(
                item is not None and type(item) not in {str, int, float, bool}
                for item in parsed_value
            ):
                raise ValueError("Serialized parsed_value lists must contain only scalar JSON values.")
            if isinstance(parsed_value, list):
                parsed_value = tuple(parsed_value)

        location_data = data.get("source_location")
        source_location = None
        if location_data is not None:
            if not isinstance(location_data, Mapping):
                raise ValueError("Serialized source_location must be a mapping or None.")
            if any(type(key) is not str for key in location_data):
                raise ValueError("Serialized source_location keys must be strings.")
            location_keys = set(location_data)
            missing_location_fields = sorted(_SOURCE_LOCATION_SERIALIZED_FIELDS - location_keys)
            unknown_location_fields = sorted(location_keys - _SOURCE_LOCATION_SERIALIZED_FIELDS)
            if missing_location_fields:
                raise ValueError(
                    "Serialized source_location is missing required fields: "
                    + ", ".join(missing_location_fields)
                    + "."
                )
            if unknown_location_fields:
                raise ValueError(
                    "Serialized source_location has unknown fields: "
                    + ", ".join(unknown_location_fields)
                    + "."
                )

            def require_location_string(field_name: str, *, nullable: bool = False) -> Optional[str]:
                value = location_data[field_name]
                if nullable and value is None:
                    return None
                if type(value) is not str:
                    expected = "a string or None" if nullable else "a string"
                    raise ValueError(f"Serialized source_location.{field_name} must be {expected}.")
                return value

            def require_location_integer(field_name: str) -> int:
                value = location_data[field_name]
                if type(value) is not int:
                    raise ValueError(f"Serialized source_location.{field_name} must be an integer.")
                return value

            field_path = location_data["field_path"]
            if type(field_path) is not list or any(type(part) not in {str, int} for part in field_path):
                raise ValueError("Serialized source_location.field_path must be a list of strings and integers.")
            origin = location_data["origin"]
            if type(origin) is not str:
                raise ValueError("Serialized source_location.origin must be a string enum value.")
            try:
                location_origin = SourceValueOrigin(origin)
            except ValueError as exc:
                raise ValueError(f"Serialized source_location.origin has unsupported value {origin!r}.") from exc
            anchor_data = location_data["anchor_definition"]
            anchor = None
            if anchor_data is not None:
                if not isinstance(anchor_data, Mapping):
                    raise ValueError("Serialized anchor_definition must be a mapping or None.")
                if any(type(key) is not str for key in anchor_data):
                    raise ValueError("Serialized anchor_definition keys must be strings.")
                anchor_keys = set(anchor_data)
                missing_anchor_fields = sorted(_SOURCE_SPAN_REFERENCE_SERIALIZED_FIELDS - anchor_keys)
                unknown_anchor_fields = sorted(anchor_keys - _SOURCE_SPAN_REFERENCE_SERIALIZED_FIELDS)
                if missing_anchor_fields:
                    raise ValueError(
                        "Serialized anchor_definition is missing required fields: "
                        + ", ".join(missing_anchor_fields)
                        + "."
                    )
                if unknown_anchor_fields:
                    raise ValueError(
                        "Serialized anchor_definition has unknown fields: "
                        + ", ".join(unknown_anchor_fields)
                        + "."
                    )
                anchor_path = anchor_data["field_path"]
                if type(anchor_path) is not list or any(type(part) not in {str, int} for part in anchor_path):
                    raise ValueError("Serialized anchor_definition.field_path must be a list of strings and integers.")
                for field_name in ("start_offset", "end_offset"):
                    if type(anchor_data[field_name]) is not int:
                        raise ValueError(f"Serialized anchor_definition.{field_name} must be an integer.")
                if type(anchor_data["document_id"]) is not str:
                    raise ValueError("Serialized anchor_definition.document_id must be a string.")
                anchor = SourceSpanReference(
                    document_id=anchor_data["document_id"],
                    field_path=tuple(anchor_path),
                    start_offset=anchor_data["start_offset"],
                    end_offset=anchor_data["end_offset"],
                )
            source_location = SourceLocation(
                document_id=require_location_string("document_id"),
                member_path=require_location_string("member_path", nullable=True),
                field_path=tuple(field_path),
                start_line=require_location_integer("start_line"),
                start_column=require_location_integer("start_column"),
                end_line=require_location_integer("end_line"),
                end_column=require_location_integer("end_column"),
                start_offset=require_location_integer("start_offset"),
                end_offset=require_location_integer("end_offset"),
                source_span=require_location_string("source_span"),
                origin=location_origin,
                anchor_definition=anchor,
            )
        return cls(
            source_member=source_member,
            source_key=source_key,
            raw_text=raw_text,
            outcome=outcome,
            value_kind=value_kind,
            parsed_value=parsed_value,
            reason=reason,
            expected_length=expected_length,
            source_location=source_location,
            presence=presence,
            parse_source=parse_source,
        )

    def __post_init__(self) -> None:
        for name, value in (("source_member", self.source_member), ("source_key", self.source_key)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must not be empty or whitespace-only.")
        if not isinstance(self.outcome, EuRoCCalibrationParseOutcome):
            raise ValueError("outcome must be an EuRoCCalibrationParseOutcome.")
        if not isinstance(self.value_kind, EuRoCCalibrationValueKind):
            raise ValueError("value_kind must be an EuRoCCalibrationValueKind.")
        if self.parse_source is None:
            inferred_source = (
                EuRoCCalibrationParseSource.NOT_ATTEMPTED
                if self.outcome in {
                    EuRoCCalibrationParseOutcome.MISSING,
                    EuRoCCalibrationParseOutcome.NOT_ATTEMPTED,
                }
                else EuRoCCalibrationParseSource.LEGACY_RAW_TEXT
            )
            object.__setattr__(self, "parse_source", inferred_source)
        elif not isinstance(self.parse_source, EuRoCCalibrationParseSource):
            raise ValueError("parse_source must be a EuRoCCalibrationParseSource or None.")
        if self.presence is None:
            inferred_presence = {
                EuRoCCalibrationParseOutcome.MISSING: CalibrationPresenceStatus.MISSING,
                EuRoCCalibrationParseOutcome.NOT_ATTEMPTED: CalibrationPresenceStatus.UNKNOWN,
                EuRoCCalibrationParseOutcome.PARSED: CalibrationPresenceStatus.PRESENT,
                EuRoCCalibrationParseOutcome.INVALID: CalibrationPresenceStatus.PRESENT,
            }[self.outcome]
            object.__setattr__(self, "presence", inferred_presence)
        elif not isinstance(self.presence, CalibrationPresenceStatus):
            raise ValueError("presence must be a CalibrationPresenceStatus or None.")
        expected_presence = {
            EuRoCCalibrationParseOutcome.MISSING: CalibrationPresenceStatus.MISSING,
            EuRoCCalibrationParseOutcome.NOT_ATTEMPTED: CalibrationPresenceStatus.UNKNOWN,
            EuRoCCalibrationParseOutcome.PARSED: CalibrationPresenceStatus.PRESENT,
            EuRoCCalibrationParseOutcome.INVALID: CalibrationPresenceStatus.PRESENT,
        }[self.outcome]
        if self.presence != expected_presence:
            raise ValueError(f"{self.outcome.value} source values require {expected_presence.value} presence.")
        if self.source_location is not None:
            if not isinstance(self.source_location, SourceLocation):
                raise ValueError("source_location must be a SourceLocation or None.")
            if self.source_location.member_path != self.source_member:
                raise ValueError("source_location.member_path must match source_member.")
            if not self.source_location.field_path or self.source_location.field_path[-1] != self.source_key:
                raise ValueError("source_location.field_path must end with source_key.")
        if self.expected_length is not None and (
            isinstance(self.expected_length, bool)
            or not isinstance(self.expected_length, int)
            or self.expected_length < 1
        ):
            raise ValueError("expected_length must be a positive integer or None.")

        if self.outcome == EuRoCCalibrationParseOutcome.MISSING:
            if self.parse_source != EuRoCCalibrationParseSource.NOT_ATTEMPTED:
                raise ValueError("MISSING source values must have parse_source NOT_ATTEMPTED.")
            if self.raw_text is not None or self.parsed_value is not None:
                raise ValueError("MISSING source values must not have raw_text or parsed_value.")
            if not self.reason:
                raise ValueError("MISSING source values require a reason.")
            return

        if self.outcome == EuRoCCalibrationParseOutcome.NOT_ATTEMPTED:
            if self.parse_source != EuRoCCalibrationParseSource.NOT_ATTEMPTED:
                raise ValueError("NOT_ATTEMPTED source values must have parse_source NOT_ATTEMPTED.")
            if self.raw_text is not None or self.parsed_value is not None:
                raise ValueError("NOT_ATTEMPTED source values must not have raw_text or parsed_value.")
            if not self.reason:
                raise ValueError("NOT_ATTEMPTED source values require a reason.")
            return

        if not isinstance(self.raw_text, str):
            raise ValueError("Present source values require raw_text.")
        if self.outcome == EuRoCCalibrationParseOutcome.INVALID:
            if self.parse_source == EuRoCCalibrationParseSource.NOT_ATTEMPTED:
                raise ValueError("INVALID source values must have an attempted parse source.")
            if self.parsed_value is not None:
                raise ValueError("INVALID source values must not have parsed_value.")
            if not self.reason:
                raise ValueError("INVALID source values require a reason.")
            if self.parse_source == EuRoCCalibrationParseSource.YAML_PARSER:
                try:
                    _yaml_semantics_from_raw_text(
                        self.raw_text,
                        self.source_member,
                        self.source_key,
                        self.value_kind,
                        self.expected_length,
                        self.source_location,
                    )
                except (TypeError, ValueError, OverflowError):
                    pass
                else:
                    raise ValueError("INVALID YAML_PARSER source values require invalid YAML field semantics.")
            else:
                try:
                    _parse_calibration_source_text(
                        self.raw_text,
                        self.value_kind,
                        self.expected_length,
                    )
                except (TypeError, ValueError, OverflowError):
                    pass
                else:
                    raise ValueError("INVALID LEGACY_RAW_TEXT source values require invalid raw text.")
            return

        if self.reason is not None:
            raise ValueError("PARSED source values must not have a failure reason.")
        if self.parse_source == EuRoCCalibrationParseSource.NOT_ATTEMPTED:
            raise ValueError("PARSED source values must have an attempted parse source.")
        if self.parse_source == EuRoCCalibrationParseSource.YAML_PARSER:
            _validate_parsed_calibration_value(
                self.parsed_value,
                self.value_kind,
                self.expected_length,
            )
            raw_semantics = _yaml_semantics_from_raw_text(
                self.raw_text,
                self.source_member,
                self.source_key,
                self.value_kind,
                self.expected_length,
                self.source_location,
            )
            if not _same_yaml_semantics(raw_semantics, self.parsed_value):
                raise ValueError("parsed_value is inconsistent with raw YAML text.")
            return
        try:
            parsed = _parse_calibration_source_text(
                self.raw_text,
                self.value_kind,
                self.expected_length,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("PARSED source value has invalid raw_text.") from exc
        if self.parsed_value != parsed:
            raise ValueError("parsed_value is inconsistent with raw_text.")
        object.__setattr__(self, "parsed_value", parsed)


def _immutable_calibration_source_values(
    values: Mapping[str, EuRoCCalibrationSourceValue],
    *,
    name: str,
) -> Mapping[str, EuRoCCalibrationSourceValue]:
    if not isinstance(values, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    copied: dict[str, EuRoCCalibrationSourceValue] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{name} keys must be non-empty strings.")
        if not isinstance(value, EuRoCCalibrationSourceValue):
            raise ValueError(f"{name} values must be EuRoCCalibrationSourceValue records.")
        if key != value.source_key:
            raise ValueError(f"{name} key must match each source value's source_key.")
        copied[key] = value
    return MappingProxyType(copied)


def _immutable_evidence_mapping(
    values: Mapping[str, CalibrationComponentEvidence],
    *,
    name: str,
) -> Mapping[str, CalibrationComponentEvidence]:
    if not isinstance(values, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    copied: dict[str, CalibrationComponentEvidence] = {}
    items = tuple(values.items())
    if any(not isinstance(key, str) or not key.strip() for key, _ in items):
        raise ValueError(f"{name} keys must be non-empty strings.")
    for key, value in sorted(items, key=lambda item: item[0]):
        if not isinstance(value, CalibrationComponentEvidence):
            raise ValueError(f"{name} values must be CalibrationComponentEvidence records.")
        if key != value.component_id:
            raise ValueError(f"{name} key must match each component_id.")
        copied[key] = value
    return MappingProxyType(copied)


def _source_value_component_evidence(
    component_id: str,
    source_value: EuRoCCalibrationSourceValue,
    *,
    structure_status: CalibrationStructureStatus = CalibrationStructureStatus.NOT_ASSESSED,
    structure_reason: Optional[str] = None,
    expected_value: Optional[object] = None,
    structural_check_performed: bool = False,
    unit_status: CalibrationUnitStatus = CalibrationUnitStatus.UNKNOWN,
    unit: Optional[str] = None,
    frame_claim: Optional[CalibrationFrameClaim] = None,
) -> CalibrationComponentEvidence:
    source = CalibrationSourceReference(
        source_identifier=source_value.source_member,
        field_path=source_value.source_key,
        location=source_value.source_location,
    )
    source_provenance = (source,)
    if source_value.outcome == EuRoCCalibrationParseOutcome.MISSING:
        presence = CalibrationPresenceStatus.MISSING
        parse_status = CalibrationParseStatus.NOT_ATTEMPTED
        parse_reason = None
        structure_status = CalibrationStructureStatus.NOT_ASSESSED
        structure_reason = None
    elif source_value.outcome == EuRoCCalibrationParseOutcome.NOT_ATTEMPTED:
        presence = CalibrationPresenceStatus.UNKNOWN
        parse_status = CalibrationParseStatus.NOT_ATTEMPTED
        parse_reason = None
        structure_status = CalibrationStructureStatus.NOT_ASSESSED
        structure_reason = None
    elif source_value.outcome == EuRoCCalibrationParseOutcome.INVALID:
        presence = CalibrationPresenceStatus.PRESENT
        parse_status = CalibrationParseStatus.INVALID
        parse_reason = source_value.reason or "Source value is invalid."
        structure_status = CalibrationStructureStatus.NOT_ASSESSED
        structure_reason = None
    else:
        presence = CalibrationPresenceStatus.PRESENT
        parse_status = CalibrationParseStatus.PARSED
        parse_reason = None
        if structural_check_performed:
            if source_value.parsed_value == expected_value:
                structure_status = CalibrationStructureStatus.VALID
                structure_reason = None
            else:
                structure_status = CalibrationStructureStatus.INVALID
                structure_reason = "Parsed source value does not match the validated calibration component."
    return CalibrationComponentEvidence(
        component_id=component_id,
        presence=presence,
        parse_status=parse_status,
        structure_status=structure_status,
        unit_status=unit_status,
        unit=unit,
        frame_semantics_status=(
            CalibrationFrameSemanticsStatus.SOURCE_DECLARED
            if frame_claim is not None
            else CalibrationFrameSemanticsStatus.UNKNOWN
        ),
        frame_claim=frame_claim,
        scientific_status=CalibrationScientificStatus.UNASSESSED,
        source_provenance=source_provenance,
        parse_reason=parse_reason,
        structure_reason=structure_reason,
    )


def _camera_component_evidence(
    source_values: Mapping[str, EuRoCCalibrationSourceValue],
    *,
    intrinsics: Optional[np.ndarray] = None,
    distortion_coefficients: Optional[np.ndarray] = None,
    original_dimensions: Optional[tuple[int, int]] = None,
    extrinsic: Optional[np.ndarray] = None,
    structural_failure: Optional[tuple[str, str]] = None,
) -> dict[str, CalibrationComponentEvidence]:
    result: dict[str, CalibrationComponentEvidence] = {}
    specifications = (
        ("intrinsics", "camera.intrinsics"),
        ("distortion_model", "camera.distortion_model"),
        ("distortion_coefficients", "camera.distortion_coefficients"),
        ("resolution", "camera.original_dimensions"),
        ("T_BS", "camera.extrinsic"),
    )
    for source_key, component_id in specifications:
        source_value = source_values.get(source_key)
        if source_value is None:
            continue
        expected_value: Optional[object] = None
        structural_check_performed = False
        if source_key == "intrinsics" and intrinsics is not None:
            expected_value = (
                float(intrinsics[0, 0]),
                float(intrinsics[1, 1]),
                float(intrinsics[0, 2]),
                float(intrinsics[1, 2]),
            )
            structural_check_performed = True
        elif source_key == "distortion_coefficients" and distortion_coefficients is not None:
            expected_value = tuple(float(value) for value in distortion_coefficients)
            structural_check_performed = True
        elif source_key == "resolution" and original_dimensions is not None:
            expected_value = original_dimensions
            structural_check_performed = True
        elif source_key == "T_BS" and extrinsic is not None:
            expected_value = tuple(float(value) for value in np.asarray(extrinsic).reshape(-1))
            structural_check_performed = True

        frame_claim = None
        if source_key == "T_BS" and source_value.presence == CalibrationPresenceStatus.PRESENT:
            frame_claim = CalibrationFrameClaim(convention="T_BS")
        failure_reason = (
            structural_failure[1]
            if structural_failure is not None and structural_failure[0] == component_id
            else None
        )
        result[component_id] = _source_value_component_evidence(
            component_id,
            source_value,
            structure_status=(
                CalibrationStructureStatus.INVALID
                if failure_reason is not None
                else CalibrationStructureStatus.NOT_ASSESSED
            ),
            structure_reason=failure_reason,
            expected_value=expected_value,
            structural_check_performed=structural_check_performed and failure_reason is None,
            frame_claim=frame_claim,
        )
    return result


def _imu_component_evidence(
    source_values: Mapping[str, EuRoCCalibrationSourceValue],
    *,
    extrinsic: Optional[EuRoCSensorExtrinsic] = None,
    nominal_frequency_hz: Optional[float] = None,
    gyroscope_noise_parameters: Optional[Mapping[str, float]] = None,
    accelerometer_noise_parameters: Optional[Mapping[str, float]] = None,
    structural_failure: Optional[tuple[str, str]] = None,
) -> dict[str, CalibrationComponentEvidence]:
    result: dict[str, CalibrationComponentEvidence] = {}
    source_to_component = (
        ("T_BS", "imu.extrinsic"),
        ("rate_hz", "imu.nominal_frequency"),
        ("gyroscope_noise_density", "imu.gyroscope_noise_density"),
        ("gyroscope_random_walk", "imu.gyroscope_random_walk"),
        ("accelerometer_noise_density", "imu.accelerometer_noise_density"),
        ("accelerometer_random_walk", "imu.accelerometer_random_walk"),
    )
    for source_key, component_id in source_to_component:
        source_value = source_values.get(source_key)
        if source_value is None:
            continue
        expected_value: Optional[object] = None
        structural_check_performed = False
        if source_key == "T_BS" and extrinsic is not None and extrinsic.transform_destination_from_source is not None:
            expected_value = tuple(
                float(value)
                for value in np.asarray(extrinsic.transform_destination_from_source).reshape(-1)
            )
            structural_check_performed = True
        elif source_key == "rate_hz" and nominal_frequency_hz is not None and source_value.outcome == EuRoCCalibrationParseOutcome.PARSED:
            expected_value = float(nominal_frequency_hz)
            structural_check_performed = True
        elif source_key in {"gyroscope_noise_density", "gyroscope_random_walk"}:
            if gyroscope_noise_parameters is not None and source_key in gyroscope_noise_parameters:
                expected_value = float(gyroscope_noise_parameters[source_key])
                structural_check_performed = True
        elif source_key in {"accelerometer_noise_density", "accelerometer_random_walk"}:
            if accelerometer_noise_parameters is not None and source_key in accelerometer_noise_parameters:
                expected_value = float(accelerometer_noise_parameters[source_key])
                structural_check_performed = True

        frame_claim = None
        if source_key == "T_BS" and source_value.presence == CalibrationPresenceStatus.PRESENT:
            frame_claim = CalibrationFrameClaim(convention="T_BS")
        unit_status = CalibrationUnitStatus.UNKNOWN
        unit = None
        if source_key == "rate_hz" and source_value.presence == CalibrationPresenceStatus.PRESENT:
            unit_status = CalibrationUnitStatus.SOURCE_DECLARED
            unit = "Hz"

        failure_reason = (
            structural_failure[1]
            if structural_failure is not None and structural_failure[0] == component_id
            else None
        )
        result[component_id] = _source_value_component_evidence(
            component_id,
            source_value,
            structure_status=(
                CalibrationStructureStatus.INVALID
                if failure_reason is not None
                else CalibrationStructureStatus.NOT_ASSESSED
            ),
            structure_reason=failure_reason,
            expected_value=expected_value,
            structural_check_performed=structural_check_performed and failure_reason is None,
            unit_status=unit_status,
            unit=unit,
            frame_claim=frame_claim,
        )
    return result


@dataclass(frozen=True)
class EuRoCTimestampMetadata:
    raw_token: str
    parsed_ns: Optional[int]
    source_row: int
    parse_status: str
    integrity_flags: tuple[str, ...] = ()
    reason: Optional[str] = None
    record_identity: Optional[RecordIdentity] = None
    exact_timestamp: Optional[ExactTimestampMetadata] = None

    def __post_init__(self) -> None:
        if not isinstance(self.raw_token, str):
            raise ValueError("raw_token must be a string.")
        if not isinstance(self.source_row, int) or isinstance(self.source_row, bool) or self.source_row < 0:
            raise ValueError("source_row must be a non-negative integer.")
        if self.parse_status not in {"VALID", "INVALID_SYNTAX", "INVALID_NEGATIVE", "MISSING"}:
            raise ValueError(f"Unsupported parse_status '{self.parse_status}'.")
        if self.parse_status == "VALID" and self.parsed_ns is None:
            raise ValueError("VALID timestamp metadata requires parsed_ns.")
        if self.parse_status != "VALID" and self.parsed_ns is not None:
            raise ValueError("Invalid or missing timestamps must not have parsed_ns.")
        if self.parsed_ns is not None:
            if isinstance(self.parsed_ns, bool) or not isinstance(self.parsed_ns, int):
                raise ValueError("parsed_ns must be an integer or None.")
            if self.parsed_ns < 0:
                raise ValueError("parsed_ns must be non-negative.")
        allowed_flags = {"DUPLICATE", "NON_MONOTONIC", "INVALID_INTERVAL"}
        flags = tuple(str(flag) for flag in self.integrity_flags)
        if any(flag not in allowed_flags for flag in flags):
            raise ValueError("Unexpected timestamp integrity flag.")
        if len(flags) != len(set(flags)):
            raise ValueError("Timestamp integrity flags must be unique.")
        if self.record_identity is not None:
            if not isinstance(self.record_identity, RecordIdentity):
                raise ValueError("record_identity must be a RecordIdentity or None.")
            if self.record_identity.source_row != self.source_row:
                raise ValueError("record_identity.source_row must match timestamp.source_row.")
        if self.exact_timestamp is not None:
            if not isinstance(self.exact_timestamp, ExactTimestampMetadata):
                raise ValueError("exact_timestamp must be ExactTimestampMetadata or None.")
            if self.exact_timestamp.source_record != self.record_identity:
                raise ValueError("exact_timestamp.source_record must match record_identity.")
            if self.exact_timestamp.raw_token != self.raw_token:
                if not (self.raw_token == "" and self.exact_timestamp.raw_token is None):
                    raise ValueError("exact_timestamp.raw_token must match raw_token.")
            if self.exact_timestamp.value != self.parsed_ns:
                raise ValueError("exact_timestamp.value must match parsed_ns.")
        object.__setattr__(self, "integrity_flags", flags)


@dataclass(frozen=True)
class EuRoCSourceRow:
    stream_name: str
    source_row: int

    def __post_init__(self) -> None:
        if not self.stream_name:
            raise ValueError("stream_name must not be empty.")
        if isinstance(self.source_row, bool) or not isinstance(self.source_row, int) or self.source_row < 0:
            raise ValueError("source_row must be a non-negative integer.")


@dataclass(frozen=True)
class EuRoCSequenceMetadata:
    name: str
    group: str
    archive_path: Path
    archive_format: str
    bag_path: Optional[Path] = None
    dataset_identity: Optional[DatasetIdentity] = None
    sequence_identity: Optional[SequenceIdentity] = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Sequence name must not be empty.")
        if not self.group:
            raise ValueError("Sequence group must not be empty.")
        if not isinstance(self.archive_path, Path):
            raise ValueError("archive_path must be a pathlib.Path.")
        if not isinstance(self.archive_format, str) or not self.archive_format:
            raise ValueError("archive_format must not be empty.")
        if self.bag_path is not None and not isinstance(self.bag_path, Path):
            raise ValueError("bag_path must be a pathlib.Path or None.")
        if self.dataset_identity is not None and not isinstance(self.dataset_identity, DatasetIdentity):
            raise ValueError("dataset_identity must be a DatasetIdentity or None.")
        if self.sequence_identity is not None:
            if not isinstance(self.sequence_identity, SequenceIdentity):
                raise ValueError("sequence_identity must be a SequenceIdentity or None.")
            if self.dataset_identity is not None and self.sequence_identity.dataset != self.dataset_identity:
                raise ValueError("sequence_identity.dataset must match dataset_identity.")


@dataclass(frozen=True)
class EuRoCCameraCalibration:
    camera_name: str
    original_intrinsics: np.ndarray
    effective_intrinsics: Optional[np.ndarray]
    distortion_coefficients: np.ndarray
    distortion_model: str
    original_width: int
    original_height: int
    effective_width: Optional[int]
    effective_height: Optional[int]
    extrinsic_body_from_camera: Optional[np.ndarray]
    source: str
    status: str
    reason: Optional[str] = None
    source_values: Mapping[str, EuRoCCalibrationSourceValue] = field(default_factory=dict)
    component_evidence: Optional[Mapping[str, CalibrationComponentEvidence]] = None
    distortion_model_defaulted: bool = False

    def __post_init__(self) -> None:
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        original = np.array(validate_intrinsics(np.asarray(self.original_intrinsics)), dtype=np.float64, copy=True)
        original.setflags(write=False)
        object.__setattr__(self, "original_intrinsics", original)

        effective = None if self.effective_intrinsics is None else np.asarray(self.effective_intrinsics)
        if effective is not None:
            effective = np.array(validate_intrinsics(effective), dtype=np.float64, copy=True)
            effective.setflags(write=False)
        object.__setattr__(self, "effective_intrinsics", effective)

        distortion = _readonly_copy(self.distortion_coefficients, shape=(4,), name="distortion_coefficients")
        object.__setattr__(self, "distortion_coefficients", distortion)
        if self.distortion_model not in SUPPORTED_CAMERA_DISTORTION_MODELS:
            raise ValueError(f"Unsupported distortion_model {self.distortion_model!r}.")
        if not isinstance(self.distortion_model_defaulted, bool):
            raise ValueError("distortion_model_defaulted must be a boolean.")
        for name, value in (("original_width", self.original_width), ("original_height", self.original_height)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if original[0, 2] < 0 or original[0, 2] >= self.original_width:
            raise ValueError("original intrinsic principal point cx is outside original image dimensions.")
        if original[1, 2] < 0 or original[1, 2] >= self.original_height:
            raise ValueError("original intrinsic principal point cy is outside original image dimensions.")
        for name, value in (("effective_width", self.effective_width), ("effective_height", self.effective_height)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None.")
        if effective is not None:
            if self.effective_width is None or self.effective_height is None:
                raise ValueError("effective_intrinsics require effective_width and effective_height.")
            if effective[0, 2] < 0 or effective[0, 2] >= self.effective_width:
                raise ValueError("effective intrinsic principal point cx is outside effective image dimensions.")
            if effective[1, 2] < 0 or effective[1, 2] >= self.effective_height:
                raise ValueError("effective intrinsic principal point cy is outside effective image dimensions.")
        if (self.effective_width is None) != (self.effective_height is None):
            raise ValueError("effective_width and effective_height must be provided together or both be None.")
        if self.effective_intrinsics is not None:
            if self.effective_width is None or self.effective_height is None:
                raise ValueError("effective_intrinsics require effective_width and effective_height.")
        if self.effective_intrinsics is None:
            if self.effective_width is not None or self.effective_height is not None:
                raise ValueError("effective dimensions require effective_intrinsics.")
        extrinsic = None if self.extrinsic_body_from_camera is None else validate_homogeneous_transform(self.extrinsic_body_from_camera, name="extrinsic_body_from_camera")
        if extrinsic is not None:
            extrinsic = np.array(extrinsic, dtype=np.float64, copy=True)
            extrinsic.setflags(write=False)
        object.__setattr__(self, "extrinsic_body_from_camera", extrinsic)
        if self.status not in {"AVAILABLE", "INVALID", "UNAVAILABLE", "INCOMPATIBLE"}:
            raise ValueError(f"Unsupported calibration status '{self.status}'.")
        source_values = _immutable_calibration_source_values(self.source_values, name="source_values")
        object.__setattr__(self, "source_values", source_values)
        if self.distortion_model_defaulted and (
            source_values.get("distortion_model") is None
            or source_values["distortion_model"].outcome != EuRoCCalibrationParseOutcome.MISSING
        ):
            raise ValueError("Defaulted distortion models require a missing source declaration.")
        component_evidence = self.component_evidence
        if component_evidence is None:
            component_evidence = (
                _camera_component_evidence(
                    source_values,
                    intrinsics=original,
                    distortion_coefficients=distortion,
                    original_dimensions=(self.original_width, self.original_height),
                    extrinsic=extrinsic,
                )
                if source_values
                else {}
            )
        object.__setattr__(
            self,
            "component_evidence",
            _immutable_evidence_mapping(component_evidence, name="component_evidence"),
        )


@dataclass(frozen=True)
class EuRoCSensorExtrinsic:
    source_frame: str
    destination_frame: str
    transform_destination_from_source: Optional[np.ndarray]
    source: str
    status: str
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.source_frame or not self.destination_frame:
            raise ValueError("source_frame and destination_frame must not be empty.")
        if self.status == "AVAILABLE":
            if self.transform_destination_from_source is None:
                raise ValueError("Available sensor extrinsics require transform_destination_from_source.")
            matrix = validate_homogeneous_transform(self.transform_destination_from_source, name="transform_destination_from_source")
            matrix = np.array(matrix, dtype=np.float64, copy=True)
            matrix.setflags(write=False)
        else:
            matrix = None
        object.__setattr__(self, "transform_destination_from_source", matrix)
        if self.status not in {"AVAILABLE", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported sensor extrinsic status '{self.status}'.")


@dataclass(frozen=True)
class EuRoCIMUSample:
    timestamp: EuRoCTimestampMetadata
    source_index: int
    angular_velocity_rad_s: Optional[np.ndarray]
    acceleration_m_s2: Optional[np.ndarray]
    status: str
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.source_index, bool) or not isinstance(self.source_index, int) or self.source_index < 0:
            raise ValueError("source_index must be a non-negative integer.")
        angular = _readonly_optional_copy(self.angular_velocity_rad_s, shape=(3,), name="angular_velocity_rad_s")
        acceleration = _readonly_optional_copy(self.acceleration_m_s2, shape=(3,), name="acceleration_m_s2")
        object.__setattr__(self, "angular_velocity_rad_s", angular)
        object.__setattr__(self, "acceleration_m_s2", acceleration)
        if self.status not in {"VALID", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported IMU sample status '{self.status}'.")

    @property
    def record_identity(self) -> Optional[RecordIdentity]:
        return self.timestamp.record_identity


@dataclass(frozen=True)
class EuRoCIMUCalibration:
    """Legacy IMU calibration values plus source parse evidence.

    ``source_values`` records source parsing only. In particular, legacy
    ``nominal_frequency_hz`` may retain the reader's 200 Hz fallback when the
    source ``rate_hz`` value is MISSING or INVALID; that fallback is not source
    metadata and is not scientific verification.
    """

    extrinsic_body_from_imu: EuRoCSensorExtrinsic
    nominal_frequency_hz: float
    gyroscope_noise_parameters: Optional[Mapping[str, float]]
    accelerometer_noise_parameters: Optional[Mapping[str, float]]
    source: str
    status: str
    source_values: Mapping[str, EuRoCCalibrationSourceValue] = field(default_factory=dict)
    component_evidence: Optional[Mapping[str, CalibrationComponentEvidence]] = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.nominal_frequency_hz) or self.nominal_frequency_hz <= 0:
            raise ValueError("nominal_frequency_hz must be finite and positive.")

        allowed_gyro = {"gyroscope_noise_density", "gyroscope_random_walk"}
        allowed_accel = {"accelerometer_noise_density", "accelerometer_random_walk"}

        def immutable_parameters(parameters: Optional[Mapping[str, float]], allowed: set[str], name: str) -> Optional[Mapping[str, float]]:
            if parameters is None:
                return None
            if not isinstance(parameters, Mapping):
                raise ValueError(f"{name} must be a mapping or None.")
            validated: dict[str, float] = {}
            for parameter_name, value in parameters.items():
                if parameter_name not in allowed:
                    raise ValueError(f"Unsupported {name} parameter '{parameter_name}'.")
                if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                    raise ValueError(f"{name} values must be finite numbers.")
                numeric = float(value)
                if not np.isfinite(numeric) or numeric < 0:
                    raise ValueError(f"{name} values must be finite and non-negative.")
                validated[str(parameter_name)] = numeric
            return MappingProxyType(validated)

        gyro = immutable_parameters(self.gyroscope_noise_parameters, allowed_gyro, "gyroscope_noise_parameters")
        accel = immutable_parameters(self.accelerometer_noise_parameters, allowed_accel, "accelerometer_noise_parameters")
        object.__setattr__(self, "gyroscope_noise_parameters", gyro)
        object.__setattr__(self, "accelerometer_noise_parameters", accel)

        if self.status not in {"AVAILABLE", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported IMU calibration status '{self.status}'.")
        source_values = _immutable_calibration_source_values(self.source_values, name="source_values")
        object.__setattr__(self, "source_values", source_values)
        component_evidence = self.component_evidence
        if component_evidence is None:
            component_evidence = (
                _imu_component_evidence(
                    source_values,
                    extrinsic=self.extrinsic_body_from_imu,
                    nominal_frequency_hz=self.nominal_frequency_hz,
                    gyroscope_noise_parameters=gyro,
                    accelerometer_noise_parameters=accel,
                )
                if source_values
                else {}
            )
        object.__setattr__(
            self,
            "component_evidence",
            _immutable_evidence_mapping(component_evidence, name="component_evidence"),
        )


@dataclass(frozen=True)
class EuRoCSourcePose:
    """Ground-truth pose preserved in source frame S, without a body mapping.

    Array inputs are defensively copied and marked read-only, preventing
    accidental writes and isolating caller-owned buffers. NumPy owners can
    explicitly re-enable write access with ``setflags(write=True)``; this is
    not an absolute immutability guarantee.
    """

    timestamp: EuRoCTimestampMetadata
    source_index: int
    source_stream: str
    reference_frame: str
    source_frame: str
    position_source_in_reference_m: Optional[np.ndarray]
    raw_quaternion_source_to_reference_asl_wxyz: Optional[np.ndarray]
    quaternion_source_to_reference_saru_wxyz: Optional[np.ndarray]
    status: str
    reason: Optional[str] = None
    physical_source_frame_identity: Literal["UNRESOLVED"] = "UNRESOLVED"
    body_frame_relationship: Literal["UNRESOLVED"] = "UNRESOLVED"

    def __post_init__(self) -> None:
        if isinstance(self.source_index, bool) or not isinstance(self.source_index, int) or self.source_index < 0:
            raise ValueError("source_index must be a non-negative integer.")
        if self.source_index != self.timestamp.source_row:
            raise ValueError("source_index must match timestamp.source_row for the same CSV record.")
        if not self.source_stream:
            raise ValueError("source_stream must not be empty.")
        if self.reference_frame != "R" or self.source_frame != "S":
            raise ValueError("EuRoC source poses must preserve the symbolic R and S frames.")
        if self.physical_source_frame_identity != "UNRESOLVED":
            raise ValueError("EuRoC source frame physical identity must remain UNRESOLVED.")
        if self.body_frame_relationship != "UNRESOLVED":
            raise ValueError("EuRoC source-to-body relationship must remain UNRESOLVED.")
        if self.status not in {"VALID", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported source pose status '{self.status}'.")

        position = _readonly_optional_copy(
            self.position_source_in_reference_m,
            shape=(3,),
            name="position_source_in_reference_m",
        )
        raw_quaternion = _readonly_optional_copy(
            self.raw_quaternion_source_to_reference_asl_wxyz,
            shape=(4,),
            name="raw_quaternion_source_to_reference_asl_wxyz",
        )
        converted_quaternion = _readonly_optional_copy(
            self.quaternion_source_to_reference_saru_wxyz,
            shape=(4,),
            name="quaternion_source_to_reference_saru_wxyz",
        )

        if converted_quaternion is not None:
            if raw_quaternion is None:
                raise ValueError("Converted source quaternion requires the raw ASL quaternion.")
            normalized_raw = normalize_quaternion(raw_quaternion, ordering="wxyz")
            expected = np.array(normalized_raw, dtype=np.float64, copy=True)
            expected[1:] *= -1.0
            if not np.allclose(converted_quaternion, expected, atol=1e-12, rtol=0.0):
                raise ValueError("Converted source quaternion is inconsistent with the raw ASL quaternion.")
        if self.status == "VALID":
            if self.timestamp.parse_status != "VALID" or self.timestamp.parsed_ns is None:
                raise ValueError("VALID source poses require a valid timestamp.")
            if position is None or raw_quaternion is None or converted_quaternion is None:
                raise ValueError("VALID source poses require position and both quaternion representations.")
            if float(np.linalg.norm(raw_quaternion)) <= 1e-12:
                raise ValueError("VALID source poses require a non-zero raw quaternion.")

        object.__setattr__(self, "position_source_in_reference_m", position)
        object.__setattr__(self, "raw_quaternion_source_to_reference_asl_wxyz", raw_quaternion)
        object.__setattr__(self, "quaternion_source_to_reference_saru_wxyz", converted_quaternion)

    @property
    def record_identity(self) -> Optional[RecordIdentity]:
        return self.timestamp.record_identity


@dataclass(frozen=True)
class EuRoCGroundTruthPose:
    """Validated body-frame ground truth; raw EuRoC source poses are not this type.

    Construct only after a source-to-body transform has been scientifically
    established. EuRoC ``p_RS_R`` and ``q_RS`` rows must remain EuRoCSourcePose
    records until their S-to-B relationship is verified.
    """

    timestamp: EuRoCTimestampMetadata
    source_index: int
    position_R_in_B_m: Optional[np.ndarray]
    quaternion_RB_wxyz: Optional[np.ndarray]
    source: str
    status: str
    reason: Optional[str] = None
    pose_RB: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if isinstance(self.source_index, bool) or not isinstance(self.source_index, int) or self.source_index < 0:
            raise ValueError("source_index must be a non-negative integer.")
        if self.status == "VALID":
            if self.position_R_in_B_m is None or self.quaternion_RB_wxyz is None:
                raise ValueError("VALID ground-truth poses require position and quaternion arrays.")
            position = _readonly_copy(self.position_R_in_B_m, shape=(3,), name="position_R_in_B_m")
            quaternion = normalize_quaternion(self.quaternion_RB_wxyz, ordering="wxyz")
            quaternion = np.array(quaternion, dtype=np.float64, copy=True)
            quaternion.setflags(write=False)
            pose = SE3.from_rotation_translation(quaternion_to_rotation_matrix(quaternion, ordering="wxyz"), position)
            pose_matrix = np.array(validate_homogeneous_transform(pose.matrix, name="pose_RB"), dtype=np.float64, copy=True)
            if self.pose_RB is not None:
                supplied_pose = validate_homogeneous_transform(self.pose_RB, name="pose_RB")
                if not np.allclose(supplied_pose, pose_matrix, atol=1e-7, rtol=0.0):
                    raise ValueError("pose_RB is inconsistent with position_R_in_B_m and quaternion_RB_wxyz.")
            pose_matrix.setflags(write=False)
        else:
            position = None
            quaternion = None
            pose_matrix = None
        object.__setattr__(self, "position_R_in_B_m", position)
        object.__setattr__(self, "quaternion_RB_wxyz", quaternion)
        object.__setattr__(self, "pose_RB", pose_matrix)
        if self.status not in {"VALID", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported ground-truth status '{self.status}'.")


@dataclass(frozen=True)
class EuRoCDerivedCameraPose:
    timestamp_ns: int
    camera_name: str
    pose_RC: Optional[np.ndarray]
    raw_body_pose: EuRoCGroundTruthPose
    extrinsic: EuRoCSensorExtrinsic
    derivation: str
    status: str

    def __post_init__(self) -> None:
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int) or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer.")
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        if self.status == "VALID":
            if self.raw_body_pose.status != "VALID":
                raise ValueError("VALID derived camera poses require a VALID raw_body_pose.")
            if self.raw_body_pose.pose_RB is None:
                raise ValueError("VALID derived camera poses require raw_body_pose.pose_RB.")
            if self.extrinsic.status != "AVAILABLE" or self.extrinsic.transform_destination_from_source is None:
                raise ValueError("VALID derived camera poses require an AVAILABLE sensor extrinsic.")
            body_pose = SE3(self.raw_body_pose.pose_RB)
            extrinsic_pose = SE3(self.extrinsic.transform_destination_from_source)
            derived_pose = body_pose.compose(extrinsic_pose)
            derived_matrix = np.array(validate_homogeneous_transform(derived_pose.matrix, name="pose_RC"), dtype=np.float64, copy=True)
            if self.pose_RC is not None:
                supplied_pose = validate_homogeneous_transform(self.pose_RC, name="pose_RC")
                if not np.allclose(supplied_pose, derived_matrix, atol=1e-7, rtol=0.0):
                    raise ValueError("pose_RC is inconsistent with pose_RB and the sensor extrinsic.")
            pose = derived_matrix
            pose.setflags(write=False)
        else:
            pose = None
        object.__setattr__(self, "pose_RC", pose)
        if self.status not in {"VALID", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported derived pose status '{self.status}'.")


@dataclass(frozen=True)
class EuRoCTUMPose:
    timestamp: EuRoCTimestampMetadata
    source_index: int
    position: Optional[np.ndarray]
    quaternion_xyzw: Optional[np.ndarray]
    pose_RC0: Optional[np.ndarray]
    provenance_status: str
    status: str = "UNAVAILABLE"
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.source_index, bool) or not isinstance(self.source_index, int) or self.source_index < 0:
            raise ValueError("source_index must be a non-negative integer.")
        if (self.position is None) != (self.quaternion_xyzw is None):
            raise ValueError("TUM position and quaternion must either both be available or both be unavailable.")
        if self.position is None:
            position = None
            quaternion = None
        else:
            position = _readonly_copy(self.position, shape=(3,), name="position")
            quaternion = normalize_quaternion(self.quaternion_xyzw, ordering="xyzw")
            quaternion = np.array(quaternion, dtype=np.float64, copy=True)
            quaternion.setflags(write=False)
        pose = None if self.pose_RC0 is None else validate_homogeneous_transform(self.pose_RC0, name="pose_RC0")
        if pose is not None:
            if position is None or quaternion is None:
                raise ValueError("pose_RC0 requires both TUM position and quaternion.")
            derived = SE3.from_rotation_translation(
                quaternion_to_rotation_matrix(quaternion, ordering="xyzw"),
                position,
            )
            if not np.allclose(pose, derived.matrix, atol=1e-7, rtol=0.0):
                raise ValueError("pose_RC0 is inconsistent with TUM position and quaternion_xyzw.")
            pose = np.array(pose, dtype=np.float64, copy=True)
            pose.setflags(write=False)
        if self.status not in {"VALID", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported TUM pose status '{self.status}'.")
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "quaternion_xyzw", quaternion)
        object.__setattr__(self, "pose_RC0", pose)


@dataclass(frozen=True)
class EuRoCCameraFrame:
    camera_name: str
    source_index: int
    timestamp: EuRoCTimestampMetadata
    archive_path: Path
    archive_member: str
    image_path: Optional[Path]
    original_width: int
    original_height: int
    calibration: EuRoCCameraCalibration

    def __post_init__(self) -> None:
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        if isinstance(self.source_index, bool) or not isinstance(self.source_index, int) or self.source_index < 0:
            raise ValueError("source_index must be a non-negative integer.")
        if not isinstance(self.archive_path, Path):
            raise ValueError("archive_path must be a pathlib.Path.")
        if not self.archive_member:
            raise ValueError("archive_member must not be empty.")
        if self.image_path is not None and not isinstance(self.image_path, Path):
            raise ValueError("image_path must be a pathlib.Path or None.")
        if isinstance(self.original_width, bool) or not isinstance(self.original_width, int) or self.original_width <= 0:
            raise ValueError("original_width must be a positive integer.")
        if isinstance(self.original_height, bool) or not isinstance(self.original_height, int) or self.original_height <= 0:
            raise ValueError("original_height must be a positive integer.")

    @property
    def record_identity(self) -> Optional[RecordIdentity]:
        return self.timestamp.record_identity


@dataclass(frozen=True)
class EuRoCImageRecord:
    camera_name: str
    source_row: int
    raw_timestamp: str
    parsed_timestamp_ns: Optional[int]
    expected_archive_member: str
    record_identity: Optional[RecordIdentity] = None

    def __post_init__(self) -> None:
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        if isinstance(self.source_row, bool) or not isinstance(self.source_row, int) or self.source_row < 0:
            raise ValueError("source_row must be a non-negative integer.")
        if not isinstance(self.raw_timestamp, str):
            raise ValueError("raw_timestamp must be a string.")
        if self.parsed_timestamp_ns is not None and (
            isinstance(self.parsed_timestamp_ns, bool)
            or not isinstance(self.parsed_timestamp_ns, int)
            or self.parsed_timestamp_ns < 0
        ):
            raise ValueError("parsed_timestamp_ns must be a non-negative integer or None.")
        if not self.expected_archive_member:
            raise ValueError("expected_archive_member must not be empty.")
        if self.record_identity is not None:
            if not isinstance(self.record_identity, RecordIdentity):
                raise ValueError("record_identity must be a RecordIdentity or None.")
            if self.record_identity.source_row != self.source_row:
                raise ValueError("record_identity.source_row must match source_row.")


@dataclass(frozen=True)
class EuRoCDuplicateImageRecord:
    camera_name: str
    archive_member: str
    records: tuple[EuRoCImageRecord, ...]

    def __post_init__(self) -> None:
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        if not self.archive_member:
            raise ValueError("archive_member must not be empty.")
        if not isinstance(self.records, tuple) or len(self.records) < 2:
            raise ValueError("Duplicate image records require at least two records.")
        if any(
            record.camera_name != self.camera_name
            or record.expected_archive_member != self.archive_member
            for record in self.records
        ):
            raise ValueError("Duplicate image records must match their camera and archive member.")
        source_rows = tuple(record.source_row for record in self.records)
        if source_rows != tuple(sorted(set(source_rows))):
            raise ValueError("Duplicate image records must have unique, ordered source rows.")


@dataclass(frozen=True)
class EuRoCOrphanImageRecord:
    camera_name: str
    archive_member: str

    def __post_init__(self) -> None:
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        if not self.archive_member:
            raise ValueError("archive_member must not be empty.")


@dataclass(frozen=True)
class EuRoCMissingCameraCSV:
    camera_name: str
    expected_archive_member: str

    def __post_init__(self) -> None:
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        if not self.expected_archive_member:
            raise ValueError("expected_archive_member must not be empty.")


@dataclass(frozen=True)
class EuRoCStereoSync:
    """One exact timestamp pair; optional frame references preserve identity."""

    cam0_source_index: int
    cam1_source_index: Optional[int]
    cam0_timestamp_ns: int
    cam1_timestamp_ns: Optional[int]
    residual_ns: Optional[int]
    status: str
    cam0_frame: Optional[EuRoCCameraFrame] = None
    cam1_frame: Optional[EuRoCCameraFrame] = None

    def __post_init__(self) -> None:
        for name, value in (("cam0_source_index", self.cam0_source_index), ("cam0_timestamp_ns", self.cam0_timestamp_ns)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.cam1_source_index is not None:
            if isinstance(self.cam1_source_index, bool) or not isinstance(self.cam1_source_index, int) or self.cam1_source_index < 0:
                raise ValueError("cam1_source_index must be a non-negative integer or None.")
        if self.cam1_timestamp_ns is not None:
            if isinstance(self.cam1_timestamp_ns, bool) or not isinstance(self.cam1_timestamp_ns, int) or self.cam1_timestamp_ns < 0:
                raise ValueError("cam1_timestamp_ns must be a non-negative integer or None.")
        if self.cam1_timestamp_ns is not None:
            if self.status == "EXACT_MATCH" and self.cam0_timestamp_ns != self.cam1_timestamp_ns:
                raise ValueError("EXACT_MATCH requires equal cam0 and cam1 timestamps.")
            if self.status == "EXACT_MATCH" and self.residual_ns != 0:
                raise ValueError("EXACT_MATCH requires residual_ns equal to zero.")
        if self.status == "EXACT_MATCH":
            if self.cam1_source_index is None or self.cam1_timestamp_ns is None:
                raise ValueError("EXACT_MATCH requires cam1_source_index and cam1_timestamp_ns.")
            if self.residual_ns is None:
                raise ValueError("EXACT_MATCH requires residual_ns equal to zero.")
            if self.cam0_timestamp_ns != self.cam1_timestamp_ns or self.residual_ns != 0:
                raise ValueError("EXACT_MATCH requires equal timestamps and zero residual.")
            if self.cam0_frame is not None and (
                self.cam0_frame.camera_name != "cam0"
                or self.cam0_frame.source_index != self.cam0_source_index
                or self.cam0_frame.timestamp.parsed_ns != self.cam0_timestamp_ns
                or self.cam0_frame.timestamp.parse_status != "VALID"
            ):
                raise ValueError("cam0_frame does not match the synchronization identity.")
            if self.cam1_frame is not None and (
                self.cam1_frame.camera_name != "cam1"
                or self.cam1_frame.source_index != self.cam1_source_index
                or self.cam1_frame.timestamp.parsed_ns != self.cam1_timestamp_ns
                or self.cam1_frame.timestamp.parse_status != "VALID"
            ):
                raise ValueError("cam1_frame does not match the synchronization identity.")
        elif self.cam0_frame is not None or self.cam1_frame is not None:
            raise ValueError("Camera frame references are only valid for EXACT_MATCH records.")
        if self.status in {"UNMATCHED_CAM0", "UNMATCHED_CAM1", "INVALID_TIMESTAMP", "DUPLICATE_TIMESTAMP"}:
            if self.residual_ns is not None:
                raise ValueError("Unmatched or invalid stereo records must not have a residual_ns.")
        if self.status not in {"EXACT_MATCH", "UNMATCHED_CAM0", "UNMATCHED_CAM1", "INVALID_TIMESTAMP", "DUPLICATE_TIMESTAMP"}:
            raise ValueError(f"Unsupported stereo sync status '{self.status}'.")


@dataclass(frozen=True)
class EuRoCStereoFrameIssue:
    frame: EuRoCCameraFrame
    reason: str

    def __post_init__(self) -> None:
        if self.reason not in {
            "NO_EXACT_TIMESTAMP_MATCH",
            "INVALID_TIMESTAMP",
            "AMBIGUOUS_DUPLICATE_TIMESTAMP",
        }:
            raise ValueError(f"Unsupported stereo frame issue '{self.reason}'.")


@dataclass(frozen=True)
class EuRoCAmbiguousStereoGroup:
    timestamp_ns: int
    cam0_frames: tuple[EuRoCCameraFrame, ...]
    cam1_frames: tuple[EuRoCCameraFrame, ...]

    def __post_init__(self) -> None:
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int) or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer.")
        if len(self.cam0_frames) < 2 and len(self.cam1_frames) < 2:
            raise ValueError("Ambiguous stereo groups require duplicate records in at least one camera.")
        for camera_name, frames in (("cam0", self.cam0_frames), ("cam1", self.cam1_frames)):
            if not isinstance(frames, tuple):
                raise ValueError(f"{camera_name}_frames must be a tuple.")
            if tuple(frame.source_index for frame in frames) != tuple(sorted(frame.source_index for frame in frames)):
                raise ValueError(f"{camera_name}_frames must preserve source-row ordering.")
            if len({frame.source_index for frame in frames}) != len(frames):
                raise ValueError(f"{camera_name}_frames must have unique source rows.")
            if any(
                frame.camera_name != camera_name
                or frame.timestamp.parse_status != "VALID"
                or frame.timestamp.parsed_ns != self.timestamp_ns
                for frame in frames
            ):
                raise ValueError(f"{camera_name}_frames must have the group's valid timestamp.")


@dataclass(frozen=True)
class EuRoCStereoSyncResult:
    """Deterministic partition of camera frames by exact-sync outcome.

    Duplicate timestamp groups are withheld from matching. Invalid timestamps
    and valid unmatched frames remain separately identifiable.
    """

    matched_pairs: tuple[EuRoCStereoSync, ...] = ()
    unmatched_cam0: tuple[EuRoCStereoFrameIssue, ...] = ()
    unmatched_cam1: tuple[EuRoCStereoFrameIssue, ...] = ()
    ambiguous_timestamp_groups: tuple[EuRoCAmbiguousStereoGroup, ...] = ()
    invalid_timestamp_cam0: tuple[EuRoCStereoFrameIssue, ...] = ()
    invalid_timestamp_cam1: tuple[EuRoCStereoFrameIssue, ...] = ()

    def __post_init__(self) -> None:
        tuple_fields = (
            ("matched_pairs", self.matched_pairs, EuRoCStereoSync),
            ("unmatched_cam0", self.unmatched_cam0, EuRoCStereoFrameIssue),
            ("unmatched_cam1", self.unmatched_cam1, EuRoCStereoFrameIssue),
            ("ambiguous_timestamp_groups", self.ambiguous_timestamp_groups, EuRoCAmbiguousStereoGroup),
            ("invalid_timestamp_cam0", self.invalid_timestamp_cam0, EuRoCStereoFrameIssue),
            ("invalid_timestamp_cam1", self.invalid_timestamp_cam1, EuRoCStereoFrameIssue),
        )
        for name, records, record_type in tuple_fields:
            if not isinstance(records, tuple) or not all(isinstance(record, record_type) for record in records):
                raise ValueError(f"{name} must be a tuple of {record_type.__name__} records.")
        if any(pair.status != "EXACT_MATCH" or pair.cam0_frame is None or pair.cam1_frame is None for pair in self.matched_pairs):
            raise ValueError("matched_pairs must contain exact matches with both camera frame references.")
        if any(issue.frame.camera_name != "cam0" or issue.reason != "NO_EXACT_TIMESTAMP_MATCH" for issue in self.unmatched_cam0):
            raise ValueError("unmatched_cam0 must contain cam0 records without an exact timestamp match.")
        if any(issue.frame.camera_name != "cam1" or issue.reason != "NO_EXACT_TIMESTAMP_MATCH" for issue in self.unmatched_cam1):
            raise ValueError("unmatched_cam1 must contain cam1 records without an exact timestamp match.")
        if any(issue.frame.timestamp.parse_status != "VALID" or issue.frame.timestamp.parsed_ns is None for issue in (*self.unmatched_cam0, *self.unmatched_cam1)):
            raise ValueError("Unmatched frames must have valid timestamps.")
        if any(issue.frame.camera_name != "cam0" or issue.reason != "INVALID_TIMESTAMP" for issue in self.invalid_timestamp_cam0):
            raise ValueError("invalid_timestamp_cam0 must contain invalid cam0 timestamp records.")
        if any(issue.frame.camera_name != "cam1" or issue.reason != "INVALID_TIMESTAMP" for issue in self.invalid_timestamp_cam1):
            raise ValueError("invalid_timestamp_cam1 must contain invalid cam1 timestamp records.")
        if any(issue.frame.timestamp.parse_status == "VALID" and issue.frame.timestamp.parsed_ns is not None for issue in (*self.invalid_timestamp_cam0, *self.invalid_timestamp_cam1)):
            raise ValueError("Invalid timestamp records must have invalid or missing timestamps.")

        frame_references = [
            frame
            for pair in self.matched_pairs
            for frame in (pair.cam0_frame, pair.cam1_frame)
        ]
        frame_references.extend(issue.frame for issue in (*self.unmatched_cam0, *self.unmatched_cam1, *self.invalid_timestamp_cam0, *self.invalid_timestamp_cam1))
        for group in self.ambiguous_timestamp_groups:
            frame_references.extend((*group.cam0_frames, *group.cam1_frames))
        identities = [
            (frame.archive_path, frame.camera_name, frame.source_index)
            for frame in frame_references
        ]
        if len(identities) != len(set(identities)):
            raise ValueError("A camera frame may appear in only one synchronization outcome.")

    @property
    def unmatched_records(self) -> tuple[EuRoCStereoFrameIssue, ...]:
        issues = [*self.unmatched_cam0, *self.unmatched_cam1, *self.invalid_timestamp_cam0, *self.invalid_timestamp_cam1]
        for group in self.ambiguous_timestamp_groups:
            issues.extend(
                EuRoCStereoFrameIssue(frame, "AMBIGUOUS_DUPLICATE_TIMESTAMP")
                for frame in (*group.cam0_frames, *group.cam1_frames)
            )
        return tuple(sorted(issues, key=lambda issue: (issue.frame.camera_name, issue.frame.source_index)))


@dataclass(frozen=True)
class EuRoCIntegrityDiagnostics:
    """Aggregate source-qualified issues, with missing images kept separate.

    Structured duplicate and regression records are canonical. The legacy
    ``duplicate_timestamps`` and ``non_monotonic_rows`` fields are lossy
    sequence-level projections that discard stream attribution. Reader-produced
    values are derived from the structured records; constructor-supplied values
    remain untouched for compatibility. External consumer compatibility has not
    been established, and legacy fields must not drive scientific reporting or
    authoritative evaluation.

    ``duplicate_timestamps`` and ``non_monotonic_rows`` are legacy value-only
    projections that may merge equal values or row numbers across streams.
    The structured timestamp diagnostic records are authoritative.

    ``invalid_rows`` contains one reference per affected stream row and is the
    union of ``invalid_timestamp_rows`` and ``malformed_values``. Missing image
    references are not invalid rows; their tuple preserves each camera CSV row.
    ``unmatched_stereo`` contains every frame not in a unique exact pair,
    including valid unmatched, invalid-timestamp, and ambiguous duplicate frames.
    """

    duplicate_timestamps: tuple[int, ...]
    non_monotonic_rows: tuple[int, ...]
    invalid_rows: tuple[EuRoCSourceRow, ...]
    missing_images: tuple[EuRoCImageRecord, ...]
    unmatched_stereo: tuple[EuRoCStereoFrameIssue, ...]
    malformed_values: tuple[EuRoCSourceRow, ...]
    invalid_timestamp_rows: tuple[EuRoCSourceRow, ...] = ()
    missing_camera_csvs: tuple[EuRoCMissingCameraCSV, ...] = ()
    duplicate_image_records: tuple[EuRoCDuplicateImageRecord, ...] = ()
    orphan_image_records: tuple[EuRoCOrphanImageRecord, ...] = ()
    duplicate_timestamp_records: tuple[DuplicateTimestampDiagnostic, ...] = ()
    timestamp_regression_records: tuple[TimestampRegressionDiagnostic, ...] = ()

    def __post_init__(self) -> None:
        integer_fields = (
            ("duplicate_timestamps", self.duplicate_timestamps),
            ("non_monotonic_rows", self.non_monotonic_rows),
        )
        for name, value in integer_fields:
            if not isinstance(value, tuple):
                raise ValueError(f"{name} must be a tuple.")
            if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in value):
                raise ValueError(f"{name} must contain non-negative integers.")

        record_fields = (
            ("invalid_rows", self.invalid_rows, EuRoCSourceRow),
            ("missing_images", self.missing_images, EuRoCImageRecord),
            ("malformed_values", self.malformed_values, EuRoCSourceRow),
            ("invalid_timestamp_rows", self.invalid_timestamp_rows, EuRoCSourceRow),
            ("missing_camera_csvs", self.missing_camera_csvs, EuRoCMissingCameraCSV),
            ("duplicate_image_records", self.duplicate_image_records, EuRoCDuplicateImageRecord),
            ("orphan_image_records", self.orphan_image_records, EuRoCOrphanImageRecord),
            ("unmatched_stereo", self.unmatched_stereo, EuRoCStereoFrameIssue),
            ("duplicate_timestamp_records", self.duplicate_timestamp_records, DuplicateTimestampDiagnostic),
            ("timestamp_regression_records", self.timestamp_regression_records, TimestampRegressionDiagnostic),
        )
        for name, value, record_type in record_fields:
            if not isinstance(value, tuple):
                raise ValueError(f"{name} must be a tuple.")
            if not all(isinstance(item, record_type) for item in value):
                raise ValueError(f"{name} must contain {record_type.__name__} records.")
