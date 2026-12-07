import pytest

from drone3d.datasets import (
    CalibrationAssessmentDimension,
    CalibrationAssessmentProvenance,
    CalibrationComponentEvidence,
    CalibrationFrameClaim,
    CalibrationFrameSemanticsStatus,
    CalibrationParseStatus,
    CalibrationPresenceStatus,
    CalibrationScientificStatus,
    CalibrationSourceReference,
    CalibrationStructureStatus,
    CalibrationUnitStatus,
    DatasetIdentity,
)


def source_ref(field_path="calibration.component"):
    return CalibrationSourceReference(
        source_identifier="dataset-release:calibration-document",
        field_path=field_path,
        context=DatasetIdentity("sample-dataset", "revision-1"),
    )


def assessment(dimension, evidence_reference="verification-report:section-1"):
    return CalibrationAssessmentProvenance(
        dimension=dimension,
        evidence_reference=evidence_reference,
        method="independent-review",
        description="Assessment recorded for contract validation.",
        version="1",
    )


def component(**overrides):
    values = {
        "component_id": "camera.intrinsics",
        "presence": CalibrationPresenceStatus.PRESENT,
        "parse_status": CalibrationParseStatus.PARSED,
        "structure_status": CalibrationStructureStatus.NOT_ASSESSED,
        "unit_status": CalibrationUnitStatus.UNKNOWN,
        "unit": None,
        "frame_semantics_status": CalibrationFrameSemanticsStatus.UNKNOWN,
        "frame_claim": None,
        "scientific_status": CalibrationScientificStatus.UNASSESSED,
        "source_provenance": (source_ref(),),
    }
    values.update(overrides)
    return CalibrationComponentEvidence(**values)


def test_evidence_enums_expose_required_states():
    assert {state.value for state in CalibrationPresenceStatus} == {"MISSING", "PRESENT", "UNKNOWN"}
    assert {state.value for state in CalibrationParseStatus} == {"NOT_ATTEMPTED", "PARSED", "INVALID"}
    assert {state.value for state in CalibrationStructureStatus} == {"NOT_ASSESSED", "VALID", "INVALID"}
    assert {state.value for state in CalibrationUnitStatus} == {
        "UNKNOWN", "SOURCE_DECLARED", "INDEPENDENTLY_VERIFIED",
    }
    assert {state.value for state in CalibrationFrameSemanticsStatus} == {
        "UNKNOWN", "SOURCE_DECLARED", "INDEPENDENTLY_VERIFIED",
    }
    assert {state.value for state in CalibrationScientificStatus} == {"UNASSESSED", "VERIFIED", "REJECTED"}
    assert {dimension.value for dimension in CalibrationAssessmentDimension} == {
        "UNITS", "FRAME_SEMANTICS", "SCIENTIFIC_VERIFICATION",
    }


def test_parse_and_structure_are_independent_dimensions():
    parsed_unassessed = component()
    parsed_invalid_structure = component(
        structure_status=CalibrationStructureStatus.INVALID,
        structure_reason="Matrix is not a rigid transform.",
    )
    parsed_valid_structure = component(structure_status=CalibrationStructureStatus.VALID)

    assert parsed_unassessed.parse_status == CalibrationParseStatus.PARSED
    assert parsed_unassessed.structure_status == CalibrationStructureStatus.NOT_ASSESSED
    assert parsed_invalid_structure.parse_status == CalibrationParseStatus.PARSED
    assert parsed_invalid_structure.structure_status == CalibrationStructureStatus.INVALID
    assert parsed_invalid_structure.scientific_status == CalibrationScientificStatus.UNASSESSED
    assert parsed_valid_structure.structure_status == CalibrationStructureStatus.VALID
    assert parsed_valid_structure.scientific_status == CalibrationScientificStatus.UNASSESSED


def test_missing_invalid_and_parsed_source_states_are_distinct():
    missing = component(
        presence=CalibrationPresenceStatus.MISSING,
        parse_status=CalibrationParseStatus.NOT_ATTEMPTED,
        source_provenance=(),
    )
    invalid = component(
        parse_status=CalibrationParseStatus.INVALID,
        parse_reason="Source token is malformed.",
    )
    parsed = component(parse_status=CalibrationParseStatus.PARSED)

    assert missing.presence == CalibrationPresenceStatus.MISSING
    assert invalid.presence == CalibrationPresenceStatus.PRESENT
    assert invalid.source_provenance and invalid.parse_reason
    assert parsed.parse_status == CalibrationParseStatus.PARSED


def test_unknown_presence_requires_unattempted_parse_and_unassessed_structure():
    unknown = component(
        presence=CalibrationPresenceStatus.UNKNOWN,
        parse_status=CalibrationParseStatus.NOT_ATTEMPTED,
        source_provenance=(source_ref(),),
    )

    assert unknown.presence == CalibrationPresenceStatus.UNKNOWN
    assert unknown.parse_status == CalibrationParseStatus.NOT_ATTEMPTED
    assert unknown.structure_status == CalibrationStructureStatus.NOT_ASSESSED
    assert unknown.scientific_status == CalibrationScientificStatus.UNASSESSED

    with pytest.raises(ValueError, match="NOT_ATTEMPTED"):
        component(
            presence=CalibrationPresenceStatus.UNKNOWN,
            parse_status=CalibrationParseStatus.INVALID,
        )


def test_unknown_units_frames_and_science_remain_explicit():
    evidence = component()

    assert evidence.unit_status == CalibrationUnitStatus.UNKNOWN
    assert evidence.unit is None
    assert evidence.frame_semantics_status == CalibrationFrameSemanticsStatus.UNKNOWN
    assert evidence.frame_claim is None
    assert evidence.scientific_status == CalibrationScientificStatus.UNASSESSED


def test_source_declared_and_independently_verified_claims_are_distinct():
    declared = component(
        unit_status=CalibrationUnitStatus.SOURCE_DECLARED,
        unit="pixel",
        frame_semantics_status=CalibrationFrameSemanticsStatus.SOURCE_DECLARED,
        frame_claim=CalibrationFrameClaim(source_frame="source-label", convention="declared convention"),
    )
    verified = component(
        unit_status=CalibrationUnitStatus.INDEPENDENTLY_VERIFIED,
        unit="pixel",
        frame_semantics_status=CalibrationFrameSemanticsStatus.INDEPENDENTLY_VERIFIED,
        frame_claim=CalibrationFrameClaim(source_frame="frame-a", destination_frame="frame-b"),
        assessment_provenance=(
            assessment(CalibrationAssessmentDimension.UNITS),
            assessment(CalibrationAssessmentDimension.FRAME_SEMANTICS, "frame-study:table-2"),
        ),
    )

    assert declared.unit_status == CalibrationUnitStatus.SOURCE_DECLARED
    assert declared.frame_semantics_status == CalibrationFrameSemanticsStatus.SOURCE_DECLARED
    assert verified.unit_status == CalibrationUnitStatus.INDEPENDENTLY_VERIFIED
    assert verified.frame_semantics_status == CalibrationFrameSemanticsStatus.INDEPENDENTLY_VERIFIED


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"unit_status": CalibrationUnitStatus.INDEPENDENTLY_VERIFIED, "unit": "m"}, "unit assessment provenance"),
        (
            {
                "frame_semantics_status": CalibrationFrameSemanticsStatus.INDEPENDENTLY_VERIFIED,
                "frame_claim": CalibrationFrameClaim(source_frame="A", destination_frame="B"),
            },
            "frame assessment provenance",
        ),
        ({"scientific_status": CalibrationScientificStatus.VERIFIED}, "assessment provenance"),
        ({"scientific_status": CalibrationScientificStatus.REJECTED}, "assessment provenance"),
    ],
)
def test_independent_assessments_require_dimension_specific_provenance(kwargs, message):
    with pytest.raises(ValueError, match=message):
        component(**kwargs)


def test_component_and_provenance_collections_are_immutable_and_copied():
    source_values = [source_ref("matrix")]
    assessments = [assessment(CalibrationAssessmentDimension.SCIENTIFIC_VERIFICATION)]
    evidence = component(
        scientific_status=CalibrationScientificStatus.VERIFIED,
        source_provenance=source_values,
        assessment_provenance=assessments,
    )

    source_values.clear()
    assessments.clear()
    assert len(evidence.source_provenance) == 1
    assert len(evidence.assessment_provenance) == 1
    with pytest.raises(AttributeError):
        evidence.component_id = "other"
    with pytest.raises(TypeError):
        evidence.source_provenance[0] = source_ref()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"component_id": "   "},
        {"source_provenance": (object(),)},
        {"assessment_provenance": (object(),)},
        {"unit_status": CalibrationUnitStatus.UNKNOWN, "unit": "metre"},
        {"frame_semantics_status": CalibrationFrameSemanticsStatus.UNKNOWN,
         "frame_claim": CalibrationFrameClaim(convention="claimed")},
        {"presence": CalibrationPresenceStatus.MISSING,
         "parse_status": CalibrationParseStatus.PARSED},
        {"presence": CalibrationPresenceStatus.MISSING,
         "parse_status": CalibrationParseStatus.NOT_ATTEMPTED,
         "structure_status": CalibrationStructureStatus.VALID},
        {"presence": CalibrationPresenceStatus.UNKNOWN,
         "parse_status": CalibrationParseStatus.NOT_ATTEMPTED,
         "unit_status": CalibrationUnitStatus.SOURCE_DECLARED,
         "unit": "Hz"},
        {"presence": CalibrationPresenceStatus.UNKNOWN,
         "parse_status": CalibrationParseStatus.NOT_ATTEMPTED,
         "frame_semantics_status": CalibrationFrameSemanticsStatus.SOURCE_DECLARED,
         "frame_claim": CalibrationFrameClaim(convention="source-label")},
        {"parse_status": CalibrationParseStatus.INVALID},
        {"structure_status": CalibrationStructureStatus.INVALID},
    ],
)
def test_component_contract_rejects_malformed_identifiers_and_inconsistent_states(kwargs):
    with pytest.raises(ValueError):
        component(**kwargs)


def test_source_and_assessment_references_validate_required_fields():
    with pytest.raises(ValueError):
        CalibrationSourceReference("  ", "field")
    with pytest.raises(ValueError):
        CalibrationSourceReference("source", " ")
    with pytest.raises(ValueError):
        CalibrationAssessmentProvenance(
            CalibrationAssessmentDimension.UNITS,
            "evidence",
            "method",
            " ",
        )
    with pytest.raises(ValueError):
        CalibrationAssessmentProvenance(
            CalibrationAssessmentDimension.UNITS,
            "evidence",
            "method",
            "description",
            version=" ",
        )