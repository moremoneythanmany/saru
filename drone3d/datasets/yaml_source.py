from __future__ import annotations

import zlib
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, BinaryIO, Optional, Tuple, Union
from zipfile import BadZipFile, ZipFile, ZipInfo

import yaml
from yaml.events import (
    AliasEvent,
    DocumentStartEvent,
    MappingEndEvent,
    MappingStartEvent,
    ScalarEvent,
    SequenceEndEvent,
    SequenceStartEvent,
)
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

from .contracts import (
    SourceDocument,
    SourceDocumentOutcome,
    SourceLocation,
    SourceValueOrigin,
    YamlParseOutcome,
)


TAG_PREFIX = "tag:yaml.org,2002:"
TAG_STR = TAG_PREFIX + "str"
TAG_INT = TAG_PREFIX + "int"
TAG_FLOAT = TAG_PREFIX + "float"
TAG_BOOL = TAG_PREFIX + "bool"
TAG_NULL = TAG_PREFIX + "null"
TAG_SEQ = TAG_PREFIX + "seq"
TAG_MAP = TAG_PREFIX + "map"
TAG_MERGE = TAG_PREFIX + "merge"
DEFAULT_ALLOWED_TAGS = (TAG_STR, TAG_INT, TAG_FLOAT, TAG_BOOL, TAG_NULL, TAG_SEQ, TAG_MAP)
FieldPath = Tuple[Union[str, int], ...]


@dataclass(frozen=True)
class YamlParserConfig:
    max_document_bytes: int = 64 * 1024
    max_node_count: int = 4096
    max_nesting_depth: int = 32
    root_must_be_mapping: bool = True
    allowed_tags: Tuple[str, ...] = DEFAULT_ALLOWED_TAGS

    def __post_init__(self) -> None:
        for name, value in (
            ("max_document_bytes", self.max_document_bytes),
            ("max_node_count", self.max_node_count),
            ("max_nesting_depth", self.max_nesting_depth),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        tags = tuple(self.allowed_tags)
        if not tags or any(not isinstance(tag, str) or not tag.startswith(TAG_PREFIX) for tag in tags):
            raise ValueError("allowed_tags must contain canonical YAML tag identifiers.")
        object.__setattr__(self, "allowed_tags", tags)


@dataclass(frozen=True)
class YamlParseResult:
    document: SourceDocument
    outcome: YamlParseOutcome
    value: Any = None
    locations: Tuple[SourceLocation, ...] = ()
    reason: Optional[str] = None
    error_location: Optional[SourceLocation] = None
    key_locations: Tuple[SourceLocation, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.document, SourceDocument):
            raise ValueError("document must be a SourceDocument.")
        if not isinstance(self.outcome, YamlParseOutcome):
            raise ValueError("outcome must be a YamlParseOutcome.")
        locations = tuple(self.locations)
        if not all(isinstance(location, SourceLocation) for location in locations):
            raise ValueError("locations must contain SourceLocation records.")
        object.__setattr__(self, "locations", locations)
        key_locations = tuple(self.key_locations)
        if not all(isinstance(location, SourceLocation) for location in key_locations):
            raise ValueError("key_locations must contain SourceLocation records.")
        object.__setattr__(self, "key_locations", key_locations)
        if self.reason is not None and not self.reason.strip():
            raise ValueError("reason must be non-empty when supplied.")
        if self.error_location is not None and not isinstance(self.error_location, SourceLocation):
            raise ValueError("error_location must be a SourceLocation or None.")
        if self.outcome == YamlParseOutcome.PARSED and self.reason is not None:
            raise ValueError("PARSED results must not have a reason.")
        if self.outcome == YamlParseOutcome.INVALID and self.reason is None:
            raise ValueError("INVALID results require a reason.")
        if self.outcome == YamlParseOutcome.NOT_ATTEMPTED and self.value is not None:
            raise ValueError("NOT_ATTEMPTED results must not expose a parsed value.")

    def location_for(self, field_path: FieldPath) -> Optional[SourceLocation]:
        return next((location for location in self.locations if location.field_path == tuple(field_path)), None)

    def key_location_for(self, field_path: FieldPath) -> Optional[SourceLocation]:
        return next((location for location in self.key_locations if location.field_path == tuple(field_path)), None)


class _YamlPolicyError(ValueError):
    def __init__(self, message: str, mark: Any = None, field_path: FieldPath = ()) -> None:
        super().__init__(message)
        self.mark = mark
        self.field_path = field_path


def _document(
    *,
    document_id: str,
    source_identifier: str,
    member_path: Optional[str],
    raw_bytes: Optional[bytes],
    decoded_text: Optional[str],
    outcome: SourceDocumentOutcome,
    bytes_observed: int,
    reason: Optional[str] = None,
) -> SourceDocument:
    return SourceDocument(
        document_id=document_id,
        source_identifier=source_identifier,
        member_path=member_path,
        original_bytes=raw_bytes,
        decoded_text=decoded_text,
        outcome=outcome,
        bytes_observed=bytes_observed,
        reason=reason,
    )


def source_document_from_bytes(
    raw_bytes: bytes,
    *,
    source_identifier: str,
    member_path: Optional[str] = None,
    config: YamlParserConfig = YamlParserConfig(),
) -> SourceDocument:
    """Retain an input byte string and decode it strictly without normalization."""
    if not isinstance(raw_bytes, bytes):
        raise ValueError("raw_bytes must be bytes.")
    document_id = source_identifier
    if len(raw_bytes) > config.max_document_bytes:
        return _document(
            document_id=document_id,
            source_identifier=source_identifier,
            member_path=member_path,
            raw_bytes=None,
            decoded_text=None,
            outcome=SourceDocumentOutcome.TOO_LARGE,
            bytes_observed=len(raw_bytes),
            reason=f"Source document exceeds {config.max_document_bytes} bytes.",
        )
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        return _document(
            document_id=document_id,
            source_identifier=source_identifier,
            member_path=member_path,
            raw_bytes=raw_bytes,
            decoded_text=None,
            outcome=SourceDocumentOutcome.MALFORMED,
            bytes_observed=len(raw_bytes),
            reason=f"Invalid UTF-8 at byte offset {exc.start}.",
        )
    outcome = SourceDocumentOutcome.EMPTY if not text.strip() else SourceDocumentOutcome.LOADED
    return _document(
        document_id=document_id,
        source_identifier=source_identifier,
        member_path=member_path,
        raw_bytes=raw_bytes,
        decoded_text=text,
        outcome=outcome,
        bytes_observed=len(raw_bytes),
    )


def read_zip_member_document(
    archive: ZipFile,
    member_path: str,
    *,
    config: YamlParserConfig = YamlParserConfig(),
) -> SourceDocument:
    """Read at most the configured decompressed size plus one sentinel byte."""
    source_identifier = member_path
    try:
        info: ZipInfo = archive.getinfo(member_path)
    except KeyError:
        return _document(
            document_id=source_identifier,
            source_identifier=source_identifier,
            member_path=member_path,
            raw_bytes=None,
            decoded_text=None,
            outcome=SourceDocumentOutcome.MISSING,
            bytes_observed=0,
        )
    if info.file_size > config.max_document_bytes:
        return _document(
            document_id=source_identifier,
            source_identifier=source_identifier,
            member_path=member_path,
            raw_bytes=None,
            decoded_text=None,
            outcome=SourceDocumentOutcome.TOO_LARGE,
            bytes_observed=info.file_size,
            reason=f"ZIP member declares {info.file_size} bytes; limit is {config.max_document_bytes}.",
        )
    try:
        with archive.open(info, "r") as stream:
            raw_bytes = stream.read(config.max_document_bytes + 1)
    except (OSError, EOFError, BadZipFile, RuntimeError, zlib.error) as exc:
        return _document(
            document_id=source_identifier,
            source_identifier=source_identifier,
            member_path=member_path,
            raw_bytes=None,
            decoded_text=None,
            outcome=SourceDocumentOutcome.MALFORMED,
            bytes_observed=0,
            reason=f"Could not read ZIP member: {exc}",
        )
    return source_document_from_bytes(
        raw_bytes,
        source_identifier=source_identifier,
        member_path=member_path,
        config=config,
    )


def _location(
    document: SourceDocument,
    start: int,
    end: int,
    line: int,
    column: int,
    end_line: int,
    end_column: int,
    field_path: FieldPath,
) -> SourceLocation:
    assert document.decoded_text is not None
    return SourceLocation(
        document_id=document.document_id,
        member_path=document.member_path,
        field_path=field_path,
        start_line=line + 1,
        start_column=column + 1,
        end_line=end_line + 1,
        end_column=end_column + 1,
        start_offset=start,
        end_offset=end,
        source_span=document.decoded_text[start:end],
        origin=SourceValueOrigin.DIRECT,
    )


def _node_location(document: SourceDocument, node: Node, field_path: FieldPath) -> SourceLocation:
    return _location(
        document,
        node.start_mark.index,
        node.end_mark.index,
        node.start_mark.line,
        node.start_mark.column,
        node.end_mark.line,
        node.end_mark.column,
        field_path,
    )


def _mark_location(document: SourceDocument, mark: Any, field_path: FieldPath = ()) -> SourceLocation:
    offset = min(max(mark.index, 0), len(document.decoded_text or ""))
    return _location(document, offset, offset, mark.line, mark.column, mark.line, mark.column, field_path)


def _preflight_events(document: SourceDocument, config: YamlParserConfig) -> tuple[int, bool]:
    assert document.decoded_text is not None
    document_count = 0
    node_count = 0
    depth = 0
    saw_content = False
    for event in yaml.parse(document.decoded_text, Loader=yaml.SafeLoader):
        if isinstance(event, DocumentStartEvent):
            document_count += 1
            if document_count > 1:
                raise _YamlPolicyError("Multiple YAML documents are not allowed.", event.start_mark)
        if isinstance(event, AliasEvent):
            raise _YamlPolicyError("YAML aliases are not allowed.", event.start_mark)
        anchor = getattr(event, "anchor", None)
        if anchor is not None:
            raise _YamlPolicyError("YAML anchors are not allowed.", event.start_mark)
        tag = getattr(event, "tag", None)
        if tag is not None and tag not in config.allowed_tags:
            raise _YamlPolicyError(f"Unsupported YAML tag {tag!r}.", event.start_mark)
        if isinstance(event, (ScalarEvent, MappingStartEvent, SequenceStartEvent)):
            saw_content = True
            node_count += 1
            if node_count > config.max_node_count:
                raise _YamlPolicyError(f"YAML node limit {config.max_node_count} exceeded.", event.start_mark)
        if isinstance(event, (MappingStartEvent, SequenceStartEvent)):
            depth += 1
            if depth > config.max_nesting_depth:
                raise _YamlPolicyError(f"YAML nesting depth limit {config.max_nesting_depth} exceeded.", event.start_mark)
        elif isinstance(event, (MappingEndEvent, SequenceEndEvent)):
            depth -= 1
    return document_count, saw_content


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _validate_node_tree(
    document: SourceDocument,
    node: Node,
    config: YamlParserConfig,
    locations: list[SourceLocation],
    path: FieldPath = (),
    depth: int = 0,
    counter: Optional[list[int]] = None,
    key_locations: Optional[list[SourceLocation]] = None,
) -> None:
    if counter is None:
        counter = [0]
    if key_locations is None:
        key_locations = []
    counter[0] += 1
    if counter[0] > config.max_node_count:
        raise _YamlPolicyError(f"YAML node limit {config.max_node_count} exceeded.", node.start_mark, path)
    if depth > config.max_nesting_depth:
        raise _YamlPolicyError(f"YAML nesting depth limit {config.max_nesting_depth} exceeded.", node.start_mark, path)
    if node.tag not in config.allowed_tags:
        raise _YamlPolicyError(f"Unsupported YAML tag {node.tag!r}.", node.start_mark, path)
    locations.append(_node_location(document, node, path))

    if isinstance(node, MappingNode):
        seen: dict[str, ScalarNode] = {}
        for key_node, value_node in node.value:
            if key_node.tag == TAG_MERGE or (isinstance(key_node, ScalarNode) and key_node.value == "<<" and key_node.tag != TAG_STR):
                raise _YamlPolicyError("YAML merge keys are not allowed.", key_node.start_mark, path)
            if not isinstance(key_node, ScalarNode) or key_node.tag != TAG_STR:
                raise _YamlPolicyError("Mapping keys must be scalar strings.", key_node.start_mark, path)
            key = key_node.value
            value_path = path + (key,)
            if key in seen:
                raise _YamlPolicyError(f"Duplicate mapping key {key!r}.", key_node.start_mark, value_path)
            seen[key] = key_node
            key_locations.append(_node_location(document, key_node, value_path))
            _validate_node_tree(
                document,
                value_node,
                config,
                locations,
                value_path,
                depth + 1,
                counter,
                key_locations,
            )
    elif isinstance(node, SequenceNode):
        for index, child in enumerate(node.value):
            _validate_node_tree(
                document,
                child,
                config,
                locations,
                path + (index,),
                depth + 1,
                counter,
                key_locations,
            )


def _policy_error_result(document: SourceDocument, error: _YamlPolicyError) -> YamlParseResult:
    location = None
    if error.mark is not None and document.decoded_text is not None:
        location = _mark_location(document, error.mark, error.field_path)
    return YamlParseResult(
        document=document,
        outcome=YamlParseOutcome.INVALID,
        reason=str(error),
        error_location=location,
    )


def parse_yaml_document(
    document: SourceDocument,
    *,
    config: YamlParserConfig = YamlParserConfig(),
) -> YamlParseResult:
    if not isinstance(document, SourceDocument):
        raise ValueError("document must be a SourceDocument.")
    if document.outcome in {
        SourceDocumentOutcome.MISSING,
        SourceDocumentOutcome.MALFORMED,
        SourceDocumentOutcome.TOO_LARGE,
    }:
        return YamlParseResult(
            document=document,
            outcome=YamlParseOutcome.NOT_ATTEMPTED,
            reason=document.reason or f"Source document outcome is {document.outcome.value}.",
        )
    if document.outcome == SourceDocumentOutcome.EMPTY:
        return YamlParseResult(document=document, outcome=YamlParseOutcome.EMPTY, value=None)

    assert document.decoded_text is not None
    try:
        document_count, saw_content = _preflight_events(document, config)
        if document_count == 0 or not saw_content:
            return YamlParseResult(document=document, outcome=YamlParseOutcome.EMPTY, value=None)
        root = yaml.compose(document.decoded_text, Loader=yaml.SafeLoader)
        if root is None:
            return YamlParseResult(document=document, outcome=YamlParseOutcome.EMPTY, value=None)
        locations: list[SourceLocation] = []
        key_locations: list[SourceLocation] = []
        if config.root_must_be_mapping and not isinstance(root, MappingNode):
            raise _YamlPolicyError("YAML document root must be a mapping.", root.start_mark)
        _validate_node_tree(document, root, config, locations, key_locations=key_locations)
        # Construct only after preflight and node-level duplicate/schema checks.
        value = yaml.safe_load(document.decoded_text)
        return YamlParseResult(
            document=document,
            outcome=YamlParseOutcome.PARSED,
            value=_freeze(value),
            locations=tuple(locations),
            key_locations=tuple(key_locations),
        )
    except _YamlPolicyError as exc:
        return _policy_error_result(document, exc)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None) or getattr(exc, "context_mark", None)
        location = _mark_location(document, mark) if mark is not None else None
        return YamlParseResult(
            document=document,
            outcome=YamlParseOutcome.INVALID,
            reason=str(exc),
            error_location=location,
        )
    except (ValueError, TypeError, RecursionError) as exc:
        return YamlParseResult(
            document=document,
            outcome=YamlParseOutcome.INVALID,
            reason=str(exc),
        )