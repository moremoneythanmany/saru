from io import BytesIO
import zlib
from zipfile import ZipFile

import pytest
import yaml

from drone3d.datasets import (
    SourceDocumentOutcome,
    YamlParseOutcome,
    YamlParserConfig,
    parse_yaml_document,
    read_zip_member_document,
    source_document_from_bytes,
)


def parse_bytes(raw: bytes, *, config: YamlParserConfig = YamlParserConfig()):
    document = source_document_from_bytes(
        raw,
        source_identifier="synthetic:camera-calibration",
        member_path="mav0/cam0/sensor.yaml",
        config=config,
    )
    return parse_yaml_document(document, config=config)


def zip_with_member(member: str, raw: bytes) -> ZipFile:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(member, raw)
    buffer.seek(0)
    return ZipFile(buffer)


def test_source_document_retains_exact_bytes_and_utf8_text():
    raw = "# calibration\nvalue: \"μ\"  # note\n".encode("utf-8")
    result = parse_bytes(raw)

    assert result.outcome == YamlParseOutcome.PARSED
    assert result.document.outcome == SourceDocumentOutcome.LOADED
    assert result.document.original_bytes == raw
    assert result.document.decoded_text.encode("utf-8") == raw
    assert result.value["value"] == "μ"
    location = result.location_for(("value",))
    assert location.source_span == '"μ"'
    assert location.start_offset == result.document.decoded_text.index('"μ"')
    assert location.extract(result.document) == '"μ"'


def test_missing_zip_member_is_distinct_from_empty_member():
    with zip_with_member("present.yaml", b"") as archive:
        missing = read_zip_member_document(archive, "missing.yaml")
        empty = read_zip_member_document(archive, "present.yaml")

    assert missing.outcome == SourceDocumentOutcome.MISSING
    assert missing.original_bytes is None
    assert empty.outcome == SourceDocumentOutcome.EMPTY
    assert empty.original_bytes == b""
    assert parse_yaml_document(empty).outcome == YamlParseOutcome.EMPTY


def test_whitespace_and_comment_only_documents_are_empty_yaml_documents():
    whitespace = parse_bytes(b" \n\t\n")
    comment = parse_bytes(b"# only comment\n")

    assert whitespace.document.outcome == SourceDocumentOutcome.EMPTY
    assert whitespace.outcome == YamlParseOutcome.EMPTY
    assert comment.document.outcome == SourceDocumentOutcome.LOADED
    assert comment.outcome == YamlParseOutcome.EMPTY


def test_invalid_utf8_is_malformed_and_retains_bytes():
    raw = b"value: \xff"
    document = source_document_from_bytes(raw, source_identifier="synthetic:invalid-utf8")
    result = parse_yaml_document(document)

    assert document.outcome == SourceDocumentOutcome.MALFORMED
    assert document.original_bytes == raw
    assert document.decoded_text is None
    assert "UTF-8" in document.reason
    assert result.outcome == YamlParseOutcome.NOT_ATTEMPTED


def test_malformed_yaml_has_marked_syntax_error():
    result = parse_bytes(b"root:\n   child: 1\n  sibling: 2\n")

    assert result.outcome == YamlParseOutcome.INVALID
    assert result.error_location is not None
    assert result.error_location.start_line >= 1
    assert result.error_location.start_column >= 1
    assert result.reason


def test_multiple_documents_are_rejected():
    result = parse_bytes(b"first: 1\n---\nsecond: 2\n")

    assert result.outcome == YamlParseOutcome.INVALID
    assert "Multiple YAML documents" in result.reason
    assert result.error_location is not None


def test_nested_mapping_sequence_and_scalar_values_are_safe_parsed():
    raw = (
        b"integer: 17\n"
        b"floating: 1.25\n"
        b"scientific: 2.5e-3\n"
        b"quoted: \"A value\"\n"
        b"inline: [1, 2.0, text]\n"
        b"block:\n  - 3\n  - 4\n"
        b"nested:\n  child: value\n"
    )
    result = parse_bytes(raw)

    assert result.outcome == YamlParseOutcome.PARSED
    assert result.value["integer"] == 17
    assert result.value["floating"] == 1.25
    assert result.value["scientific"] == pytest.approx(0.0025)
    assert result.value["quoted"] == "A value"
    assert result.value["inline"] == (1, 2.0, "text")
    assert result.value["block"] == (3, 4)
    assert result.value["nested"]["child"] == "value"


def test_explicit_and_implicit_string_key_spellings_are_equal_for_duplicates():
    duplicate_inputs = (
        b"value: 1\n\"value\": 2\n",
        b"value: 1\n!!str value: 2\n",
        b"outer:\n  key: 1\n  \"key\": 2\n",
    )
    for raw in duplicate_inputs:
        result = parse_bytes(raw)
        assert result.outcome == YamlParseOutcome.INVALID
        assert "Duplicate mapping key" in result.reason
        assert result.error_location is not None


def test_duplicate_keys_are_rejected_inside_mappings_nested_in_sequences():
    result = parse_bytes(b"items:\n  - child: 1\n    child: 2\n")

    assert result.outcome == YamlParseOutcome.INVALID
    assert "Duplicate mapping key 'child'" in result.reason
    assert result.error_location.field_path == ("items", 0, "child")


def test_non_string_and_complex_mapping_keys_are_rejected():
    for raw in (
        b"1: numeric-key\n",
        b"true: boolean-key\n",
        b"[a, b]: sequence-key\n",
        b"{a: b}: mapping-key\n",
    ):
        result = parse_bytes(raw)
        assert result.outcome == YamlParseOutcome.INVALID
        assert "Mapping keys must be scalar strings" in result.reason


def test_merge_keys_are_rejected_recursively():
    for raw in (
        b"base: &base {a: 1}\nchild:\n  <<: *base\n",
        b"child:\n  <<: {a: 1}\n",
    ):
        result = parse_bytes(raw)
        assert result.outcome == YamlParseOutcome.INVALID
        assert "anchors are not allowed" in result.reason or "aliases are not allowed" in result.reason or "merge keys are not allowed" in result.reason


def test_anchors_and_aliases_are_rejected():
    for raw in (
        b"value: &anchor [1, 2]\n",
        b"base: &base {value: 1}\ncopy: *base\n",
        b"value: *undefined\n",
        b"value: &loop [*loop]\n",
    ):
        result = parse_bytes(raw)
        assert result.outcome == YamlParseOutcome.INVALID
        assert "anchor" in result.reason.lower() or "alias" in result.reason.lower()
        assert result.error_location is not None


def test_unsupported_and_python_specific_tags_are_rejected():
    for raw in (
        b"value: !custom 1\n",
        b"value: !!python/object/apply:os.system ['echo unsafe']\n",
        b"value: !!timestamp 2020-01-01\n",
    ):
        result = parse_bytes(raw)
        assert result.outcome == YamlParseOutcome.INVALID
        assert "Unsupported YAML tag" in result.reason


def test_explicit_null_differs_from_missing_key():
    result = parse_bytes(b"present_null: null\nempty_value:\n")

    assert result.outcome == YamlParseOutcome.PARSED
    assert "absent" not in result.value
    assert "present_null" in result.value and result.value["present_null"] is None
    assert "empty_value" in result.value and result.value["empty_value"] is None
    assert result.location_for(("present_null",)) is not None
    assert result.location_for(("empty_value",)) is not None


def test_field_locations_have_one_based_lines_and_half_open_character_offsets():
    raw = b"# before\nvalue: \"text\" # after\n"
    result = parse_bytes(raw)
    location = result.location_for(("value",))

    assert location is not None
    assert location.document_id == "synthetic:camera-calibration"
    assert location.member_path == "mav0/cam0/sensor.yaml"
    assert location.field_path == ("value",)
    assert location.start_line == 2
    assert location.start_column == 8
    assert location.source_span == '"text"'
    assert location.end_offset - location.start_offset == len(location.source_span)
    assert location.extract(result.document) == '"text"'
    assert "# after" not in location.source_span


def test_collection_and_nested_field_spans_are_exact_slices():
    raw = b"items: [1, 2]\nblock:\n  - a\n  - b\nnested:\n  value: 9\n"
    result = parse_bytes(raw)

    assert result.location_for(("items",)).source_span == "[1, 2]"
    assert result.location_for(("block",)).source_span == "- a\n  - b\n"
    assert result.location_for(("nested", "value")).source_span == "9"
    for location in result.locations:
        assert location.extract(result.document) == location.source_span


def test_zip_member_size_is_bounded_before_full_decompression():
    payload = b"a: " + b"x" * 200
    config = YamlParserConfig(max_document_bytes=32)
    with zip_with_member("large.yaml", payload) as archive:
        document = read_zip_member_document(archive, "large.yaml", config=config)

    assert document.outcome == SourceDocumentOutcome.TOO_LARGE
    assert document.original_bytes is None
    assert document.bytes_observed > config.max_document_bytes


def test_zip_member_read_uses_only_limit_plus_one_when_header_understates_size():
    config = YamlParserConfig(max_document_bytes=32)

    class MemberInfo:
        file_size = 1

    class CountingStream:
        requested = None

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, size):
            self.requested = size
            return b"x" * size

    class Archive:
        def __init__(self):
            self.stream = CountingStream()

        def getinfo(self, _member):
            return MemberInfo()

        def open(self, _info, _mode):
            return self.stream

    archive = Archive()
    document = read_zip_member_document(archive, "understated.yaml", config=config)

    assert archive.stream.requested == config.max_document_bytes + 1
    assert document.outcome == SourceDocumentOutcome.TOO_LARGE
    assert document.bytes_observed == config.max_document_bytes + 1


def test_zip_decompression_error_is_reported_as_malformed_document():
    class MemberInfo:
        file_size = 8

    class BrokenStream:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, _size):
            raise zlib.error("corrupt deflate stream")

    class Archive:
        def getinfo(self, _member):
            return MemberInfo()

        def open(self, _info, _mode):
            return BrokenStream()

    document = read_zip_member_document(Archive(), "corrupt.yaml")

    assert document.outcome == SourceDocumentOutcome.MALFORMED
    assert "Could not read ZIP member" in document.reason
    assert "corrupt deflate stream" in document.reason


def test_source_document_size_limit_applies_to_in_memory_bytes():
    config = YamlParserConfig(max_document_bytes=8)
    document = source_document_from_bytes(
        b"value: 12345",
        source_identifier="synthetic:too-large",
        config=config,
    )

    assert document.outcome == SourceDocumentOutcome.TOO_LARGE
    assert document.original_bytes is None
    assert document.bytes_observed > config.max_document_bytes


def test_nesting_depth_and_node_count_limits_preflight_before_construction():
    deep_config = YamlParserConfig(max_nesting_depth=2)
    deep = parse_bytes(b"a:\n  b:\n    c: 1\n", config=deep_config)
    assert deep.outcome == YamlParseOutcome.INVALID
    assert "nesting depth" in deep.reason

    node_config = YamlParserConfig(max_node_count=3)
    many_nodes = parse_bytes(b"a: 1\nb: 2\n", config=node_config)
    assert many_nodes.outcome == YamlParseOutcome.INVALID
    assert "node limit" in many_nodes.reason


def test_root_mapping_policy_and_parser_config_validation():
    root_scalar = parse_bytes(b"scalar\n")
    assert root_scalar.outcome == YamlParseOutcome.INVALID
    assert "root must be a mapping" in root_scalar.reason

    with pytest.raises(ValueError):
        YamlParserConfig(max_document_bytes=0)
    with pytest.raises(ValueError):
        YamlParserConfig(max_node_count=-1)
    with pytest.raises(ValueError):
        YamlParserConfig(max_nesting_depth=True)
