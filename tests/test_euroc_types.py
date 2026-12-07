import json
import copy
import json
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import pytest

from drone3d.geometry import quaternion_to_rotation_matrix
from drone3d.datasets import (
    DatasetIdentity,
    CalibrationPresenceStatus,
    DuplicateTimestampDiagnostic,
    ExactTimestampMetadata,
    RecordIdentity,
    SequenceIdentity,
    StreamIdentity,
    TimestampEpoch,
    TimestampEpochStatus,
    TimestampParseStatus,
    TimestampRegressionDiagnostic,
    TimestampSynchronizationStatus,
    TimestampUnit,
    asl_quaternion_to_saru_wxyz,
    EuRoCAmbiguousStereoGroup,
    EuRoCCameraCalibration,
    EuRoCCameraFrame,
    EuRoCCalibrationParseOutcome,
    EuRoCCalibrationParseSource,
    EuRoCCalibrationSourceValue,
    EuRoCCalibrationValueKind,
    EuRoCDuplicateImageRecord,
    EuRoCDerivedCameraPose,
    EuRoCGroundTruthPose,
    EuRoCImageRecord,
    EuRoCIMUCalibration,
    EuRoCIMUSample,
    EuRoCIntegrityDiagnostics,
    EuRoCMissingCameraCSV,
    EuRoCOrphanImageRecord,
    EuRoCSequenceMetadata,
    EuRoCSensorExtrinsic,
    EuRoCSourcePose,
    EuRoCSourceRow,
    EuRoCStreamDiagnostics,
    EuRoCStereoFrameIssue,
    EuRoCStereoSync,
    EuRoCStereoSyncResult,
    EuRoCTimestampMetadata,
    EuRoCTUMPose,
    parse_yaml_document,
    source_document_from_bytes,
    YamlParserConfig,
)
from scripts.dataset_loader import FrameSample


def _skew(vector):
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _asl_rotation_matrix(quaternion_wxyz):
    normalized = quaternion_wxyz / np.linalg.norm(quaternion_wxyz)
    w = normalized[0]
    vector = normalized[1:]
    return (2.0 * w * w - 1.0) * np.eye(3) - 2.0 * w * _skew(vector) + 2.0 * np.outer(vector, vector)


def _axis_quaternion(axis, angle_radians):
    quaternion = np.zeros(4)
    quaternion[0] = np.cos(angle_radians / 2.0)
    quaternion[axis + 1] = np.sin(angle_radians / 2.0)
    return quaternion


def _hamilton_product(left, right):
    left_w, left_x, left_y, left_z = left
    right_w, right_x, right_y, right_z = right
    return np.array([
        left_w * right_w - left_x * right_x - left_y * right_y - left_z * right_z,
        left_w * right_x + left_x * right_w + left_y * right_z - left_z * right_y,
        left_w * right_y - left_x * right_z + left_y * right_w + left_z * right_x,
        left_w * right_z + left_x * right_y - left_y * right_x + left_z * right_w,
    ])


def _axis_rotation_matrix(axis, angle_radians):
    cosine = np.cos(angle_radians)
    sine = np.sin(angle_radians)
    if axis == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
    if axis == 1:
        return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _asl_rotation_cases():
    half_pi = np.pi / 4.0
    compound_q = _hamilton_product(
        _hamilton_product(_axis_quaternion(2, np.deg2rad(60.0)), _axis_quaternion(1, np.deg2rad(45.0))),
        _axis_quaternion(0, np.deg2rad(30.0)),
    )
    compound_rotation = (
        _axis_rotation_matrix(2, np.deg2rad(60.0))
        @ _axis_rotation_matrix(1, np.deg2rad(45.0))
        @ _axis_rotation_matrix(0, np.deg2rad(30.0))
    )
    return (
        ("identity", np.array([1.0, 0.0, 0.0, 0.0]), np.eye(3)),
        ("+90 X", np.array([np.cos(half_pi), -np.sin(half_pi), 0.0, 0.0]), _axis_rotation_matrix(0, np.pi / 2.0)),
        ("+90 Y", np.array([np.cos(half_pi), 0.0, -np.sin(half_pi), 0.0]), _axis_rotation_matrix(1, np.pi / 2.0)),
        ("+90 Z", np.array([np.cos(half_pi), 0.0, 0.0, -np.sin(half_pi)]), _axis_rotation_matrix(2, np.pi / 2.0)),
        ("Rz60 @ Ry45 @ Rx30", compound_q * np.array([1.0, -1.0, -1.0, -1.0]), compound_rotation),
    )


def valid_timestamp():
    return EuRoCTimestampMetadata(
        raw_token="1403636579763555584",
        parsed_ns=1403636579763555584,
        source_row=1,
        parse_status="VALID",
    )


def valid_calibration(camera_name="cam0"):
    return EuRoCCameraCalibration(
        camera_name=camera_name,
        original_intrinsics=np.array([[458.654, 0.0, 367.215], [0.0, 457.296, 248.375], [0.0, 0.0, 1.0]], dtype=np.float64),
        effective_intrinsics=None,
        distortion_coefficients=np.array([-0.28340811, 0.07395907, 0.00019359, 0.0000176187114], dtype=np.float64),
        distortion_model="radial-tangential",
        original_width=752,
        original_height=480,
        effective_width=None,
        effective_height=None,
        extrinsic_body_from_camera=np.eye(4),
        source="sensor.yaml",
        status="AVAILABLE",
    )


def valid_extrinsic(source="C0", destination="B"):
    return EuRoCSensorExtrinsic(
        source_frame=source,
        destination_frame=destination,
        transform_destination_from_source=np.eye(4),
        source="sensor.yaml",
        status="AVAILABLE",
    )


def test_positive_and_negative_infinity_rejection():
    intrinsics = np.array([[458.0, 0.0, 367.0], [0.0, 457.0, 248.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    for invalid_value in (np.inf, -np.inf):
        intrinsics[0, 0] = invalid_value
        with pytest.raises(ValueError, match="NaN|Inf"):
            EuRoCCameraCalibration("cam0", intrinsics, None, np.zeros(4), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")


def test_timestamp_metadata_preserves_raw_invalid_and_integrity_states():
    valid = valid_timestamp()
    assert valid.parsed_ns == 1403636579763555584
    assert valid.raw_token == "1403636579763555584"

    duplicate = EuRoCTimestampMetadata("100", 100, 3, "VALID", ("DUPLICATE",))
    assert duplicate.parse_status == "VALID"
    assert duplicate.integrity_flags == ("DUPLICATE",)

    invalid = EuRoCTimestampMetadata("bad", None, 4, "INVALID_SYNTAX", reason="not an integer")
    assert invalid.parsed_ns is None
    assert invalid.reason == "not an integer"

    missing = EuRoCTimestampMetadata("", None, 5, "MISSING", reason="missing field")
    assert missing.parsed_ns is None


def test_sequence_and_camera_frame_construction_is_lazy():
    sequence = EuRoCSequenceMetadata("MH_01_easy", "machine_hall", Path("data/euroc/mh01.zip"), "zip")
    assert sequence.name == "MH_01_easy"

    calibration = valid_calibration()
    frame = EuRoCCameraFrame(
        camera_name="cam0",
        source_index=0,
        timestamp=valid_timestamp(),
        archive_path=sequence.archive_path,
        archive_member="mav0/cam0/data/1403636579763555584.png",
        image_path=None,
        original_width=752,
        original_height=480,
        calibration=calibration,
    )
    assert frame.image_path is None
    assert frame.archive_member.endswith(".png")


def test_calibration_defensive_copy_and_read_only():
    intrinsics = np.eye(3)
    distortion = np.zeros(4)
    calibration = valid_calibration()

    intrinsics[0, 0] = 999.0
    distortion[:] = 99.0
    np.testing.assert_array_equal(calibration.original_intrinsics, np.array([[458.654, 0.0, 367.215], [0.0, 457.296, 248.375], [0.0, 0.0, 1.0]]))
    np.testing.assert_array_equal(calibration.distortion_coefficients, np.array([-0.28340811, 0.07395907, 0.00019359, 0.0000176187114]))
    assert not calibration.original_intrinsics.flags.writeable
    assert not calibration.distortion_coefficients.flags.writeable


def test_invalid_calibration_shapes_and_values():
    with pytest.raises(ValueError, match="shape"):
        EuRoCCameraCalibration("cam0", np.eye(2), None, np.zeros(4), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")
    with pytest.raises(ValueError, match="NaN|Inf"):
        EuRoCCameraCalibration("cam0", np.array([[np.nan, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]), None, np.zeros(4), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")


def test_sensor_extrinsic_invalid_shape_and_read_only():
    extrinsic = valid_extrinsic()
    assert not extrinsic.transform_destination_from_source.flags.writeable

    with pytest.raises(ValueError, match="shape"):
        EuRoCSensorExtrinsic("C0", "B", np.eye(3), "sensor.yaml", "AVAILABLE")
    with pytest.raises(ValueError, match="bottom row"):
        EuRoCSensorExtrinsic("C0", "B", np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]], dtype=float), "sensor.yaml", "AVAILABLE")

    unavailable = EuRoCSensorExtrinsic("C0", "B", None, "sensor.yaml", "UNAVAILABLE", "Extrinsic missing")
    assert unavailable.transform_destination_from_source is None
    assert unavailable.reason == "Extrinsic missing"


def test_imu_sample_vectors_and_imu_calibration():
    omega = np.array([0.1, -0.2, 0.3])
    accel = np.array([9.8, 0.1, -0.2])
    sample = EuRoCIMUSample(valid_timestamp(), 7, omega, accel, "VALID")
    omega[:] = 100.0
    accel[:] = 100.0
    np.testing.assert_array_equal(sample.angular_velocity_rad_s, [0.1, -0.2, 0.3])
    np.testing.assert_array_equal(sample.acceleration_m_s2, [9.8, 0.1, -0.2])

    imu_calibration = EuRoCIMUCalibration(valid_extrinsic("I", "B"), 200.0, {"gyroscope_noise_density": 1.0}, {"accelerometer_noise_density": 2.0}, "sensor.yaml", "AVAILABLE")
    assert imu_calibration.nominal_frequency_hz == 200.0

    caller_gyro = {"gyroscope_noise_density": 1.0}
    caller_accel = {"accelerometer_noise_density": 2.0}
    immutable = EuRoCIMUCalibration(valid_extrinsic("I", "B"), 200.0, caller_gyro, caller_accel, "sensor.yaml", "AVAILABLE")
    caller_gyro["gyroscope_noise_density"] = 99.0
    caller_accel["accelerometer_noise_density"] = 99.0
    assert immutable.gyroscope_noise_parameters["gyroscope_noise_density"] == 1.0
    assert immutable.accelerometer_noise_parameters["accelerometer_noise_density"] == 2.0
    with pytest.raises(TypeError):
        immutable.gyroscope_noise_parameters["gyroscope_noise_density"] = 100.0
    with pytest.raises(ValueError, match="Unsupported gyroscope_noise_parameters"):
        EuRoCIMUCalibration(valid_extrinsic("I", "B"), 200.0, {"unknown": 1.0}, None, "sensor.yaml", "AVAILABLE")


def test_ground_truth_pose_defensive_copy_quaternion_and_unavailable_values():
    position = np.array([1.0, 2.0, 3.0])
    quaternion = np.array([1.0, 0.0, 0.0, 0.0])
    pose = EuRoCGroundTruthPose(valid_timestamp(), 12, position, quaternion, "state_groundtruth_estimate0", "VALID")
    position[:] = 99.0
    quaternion[:] = 99.0
    np.testing.assert_array_equal(pose.position_R_in_B_m, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(pose.quaternion_RB_wxyz, [1.0, 0.0, 0.0, 0.0])
    assert not pose.pose_RB.flags.writeable

    unavailable = EuRoCGroundTruthPose(valid_timestamp(), 13, None, None, "state_groundtruth_estimate0", "UNAVAILABLE", "GT missing")
    assert unavailable.status == "UNAVAILABLE"


def test_gt_supplied_pose_must_match_position_and_quaternion():
    timestamp = valid_timestamp()
    position = np.array([1.0, 0.0, 0.0])
    quaternion = np.array([1.0, 0.0, 0.0, 0.0])
    derived = EuRoCGroundTruthPose(timestamp, 0, position, quaternion, "state_groundtruth_estimate0", "VALID")

    inconsistent = np.eye(4)
    inconsistent[0, 3] = 99.0
    with pytest.raises(ValueError, match="inconsistent"):
        EuRoCGroundTruthPose(timestamp, 0, position, quaternion, "state_groundtruth_estimate0", "VALID", pose_RB=inconsistent)


def test_invalid_quaternion_and_pose_arrays():
    with pytest.raises(ValueError, match="shape"):
        EuRoCGroundTruthPose(valid_timestamp(), 0, np.zeros(3), np.zeros(3), "state_groundtruth_estimate0", "VALID")
    with pytest.raises(ValueError, match="norm"):
        EuRoCGroundTruthPose(valid_timestamp(), 0, np.zeros(3), np.zeros(4), "state_groundtruth_estimate0", "VALID")


def test_supplied_derived_camera_pose_must_match_composition():
    timestamp = valid_timestamp()
    gt = EuRoCGroundTruthPose(timestamp, 0, np.array([1.0, 2.0, 3.0]), np.array([1.0, 0.0, 0.0, 0.0]), "state_groundtruth_estimate0", "VALID")
    extrinsic = EuRoCSensorExtrinsic("C0", "B", np.array([[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, 0.2], [0.0, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 1.0]]), "sensor.yaml", "AVAILABLE")

    derived = EuRoCDerivedCameraPose(timestamp.parsed_ns, "cam0", None, gt, extrinsic, "T_RC0 = T_RB @ T_BC0", "VALID")
    assert derived.pose_RC is not None

    inconsistent = np.eye(4)
    inconsistent[0, 3] = 99.0
    with pytest.raises(ValueError, match="inconsistent"):
        EuRoCDerivedCameraPose(timestamp.parsed_ns, "cam0", inconsistent, gt, extrinsic, "T_RC0 = T_RB @ T_BC0", "VALID")


def test_derived_camera_pose_tum_and_stereo_types():
    extrinsic = valid_extrinsic()
    gt = EuRoCGroundTruthPose(valid_timestamp(), 0, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), "state_groundtruth_estimate0", "VALID")
    derived = EuRoCDerivedCameraPose(1403636579763555584, "cam0", np.eye(4), gt, extrinsic, "T_RC0 = T_RB @ T_BC0", "VALID")
    assert not derived.pose_RC.flags.writeable

    tum = EuRoCTUMPose(valid_timestamp(), 0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), None, "NUMERICALLY_MATCHED_CAM0_NOT_INDEPENDENTLY_DOCUMENTED")
    assert tum.pose_RC0 is None

    with pytest.raises(ValueError, match="both be available"):
        EuRoCTUMPose(valid_timestamp(), 1, np.zeros(3), None, None, "UNVERIFIED")

    stereo = EuRoCStereoSync(10, None, 1403636579763555584, None, None, "UNMATCHED_CAM1")
    assert stereo.cam1_source_index is None


def test_exact_stereo_match_requires_zero_residual():
    with pytest.raises(ValueError, match="residual_ns equal to zero"):
        EuRoCStereoSync(10, 12, 100, 100, None, "EXACT_MATCH")


def test_effective_calibration_dimension_and_distortion_validation():
    intrinsics = np.array([[458.654, 0.0, 367.215], [0.0, 457.296, 248.375], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="effective_intrinsics require"):
        EuRoCCameraCalibration("cam0", intrinsics, intrinsics, np.zeros(4), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")
    with pytest.raises(ValueError, match="distortion_coefficients must have shape"):
        EuRoCCameraCalibration("cam0", intrinsics, None, np.zeros(5), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")
    with pytest.raises(ValueError, match="NaN|Inf"):
        EuRoCCameraCalibration("cam0", intrinsics, None, np.array([0.1, np.inf, 0.0, 0.0]), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")
    out_of_bounds = intrinsics.copy()
    out_of_bounds[0, 2] = 800.0
    with pytest.raises(ValueError, match="outside original"):
        EuRoCCameraCalibration("cam0", out_of_bounds, None, np.zeros(4), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")


def test_calibration_source_value_preserves_raw_text_and_parsed_value():
    parsed = EuRoCCalibrationSourceValue.from_raw_text(
        "mav0/cam0/sensor.yaml",
        "intrinsics",
        " [458.0, 457.0, 367.0, 248.0]",
        EuRoCCalibrationValueKind.FLOAT_ARRAY,
        expected_length=4,
    )
    missing = EuRoCCalibrationSourceValue.from_raw_text(
        "mav0/cam0/sensor.yaml",
        "distortion_model",
        None,
        EuRoCCalibrationValueKind.STRING,
    )
    empty = EuRoCCalibrationSourceValue.from_raw_text(
        "mav0/imu0/sensor.yaml",
        "rate_hz",
        "",
        EuRoCCalibrationValueKind.FLOAT,
    )
    whitespace = EuRoCCalibrationSourceValue.from_raw_text(
        "mav0/imu0/sensor.yaml",
        "rate_hz",
        "   ",
        EuRoCCalibrationValueKind.FLOAT,
    )

    assert parsed.outcome == EuRoCCalibrationParseOutcome.PARSED
    assert parsed.presence == CalibrationPresenceStatus.PRESENT
    assert parsed.parse_source == EuRoCCalibrationParseSource.LEGACY_RAW_TEXT
    assert parsed.raw_text == " [458.0, 457.0, 367.0, 248.0]"
    assert parsed.parsed_value == (458.0, 457.0, 367.0, 248.0)
    assert missing.outcome == EuRoCCalibrationParseOutcome.MISSING
    assert missing.presence == CalibrationPresenceStatus.MISSING
    assert missing.raw_text is None and missing.parsed_value is None
    assert empty.outcome == EuRoCCalibrationParseOutcome.INVALID
    assert empty.presence == CalibrationPresenceStatus.PRESENT
    assert empty.raw_text == "" and empty.parsed_value is None
    assert whitespace.outcome == EuRoCCalibrationParseOutcome.INVALID
    assert whitespace.presence == CalibrationPresenceStatus.PRESENT
    assert whitespace.raw_text == "   " and whitespace.parsed_value is None


def test_parser_authoritative_source_value_accepts_yaml_numeric_semantics_without_reparsing():
    value = EuRoCCalibrationSourceValue.from_parsed_value(
        "mav0/cam0/sensor.yaml",
        "intrinsics",
        " [0x1, 2, 3, 4]",
        EuRoCCalibrationValueKind.FLOAT_ARRAY,
        (1.0, 2.0, 3.0, 4.0),
        expected_length=4,
    )

    assert value.outcome == EuRoCCalibrationParseOutcome.PARSED
    assert value.parse_source == EuRoCCalibrationParseSource.YAML_PARSER
    assert value.raw_text == " [0x1, 2, 3, 4]"
    assert value.parsed_value == (1.0, 2.0, 3.0, 4.0)
    assert value.parse_source == EuRoCCalibrationParseSource.YAML_PARSER
    assert replace(value) == value
    serialized = asdict(value)
    assert serialized["parse_source"] == EuRoCCalibrationParseSource.YAML_PARSER
    assert "_parsed_value_is_authoritative" not in serialized


@pytest.mark.parametrize(
    ("raw_text", "parsed_value", "expected_length"),
    [
        (" [0x1, 2, 3, 4]", (99.0, 2.0, 3.0, 4.0), 4),
        (" [1, 2, 3, 4]", (1, 2.0, 3.0, 4.0), 4),
        (" [1, 2, 3, 4]", (1.0, 2.0, 3.0), 4),
        (" [1, 2, 3, 4]", (1.0, "2", 3.0, 4.0), 4),
    ],
)
def test_yaml_authority_rejects_raw_parsed_semantic_mismatches(raw_text, parsed_value, expected_length):
    with pytest.raises(ValueError):
        EuRoCCalibrationSourceValue.from_parsed_value(
            "mav0/cam0/sensor.yaml",
            "intrinsics",
            raw_text,
            EuRoCCalibrationValueKind.FLOAT_ARRAY,
            parsed_value,
            expected_length=expected_length,
        )


def test_from_dict_rejects_a_yaml_authoritative_raw_parsed_mismatch():
    payload = _serialized_source_value_payload()
    payload["raw_text"] = " [0x1, 2, 3, 4]"
    payload["parsed_value"] = [99.0, 2.0, 3.0, 4.0]
    encoded = json.dumps(payload)

    with pytest.raises(ValueError, match="inconsistent with raw YAML text"):
        EuRoCCalibrationSourceValue.from_dict(json.loads(encoded))


@pytest.mark.parametrize("parse_source", [
    EuRoCCalibrationParseSource.YAML_PARSER,
    EuRoCCalibrationParseSource.LEGACY_RAW_TEXT,
])
def test_from_dict_rejects_invalid_outcome_when_declared_parser_accepts_raw_value(parse_source):
    payload = _serialized_source_value_payload()
    payload.update({
        "outcome": EuRoCCalibrationParseOutcome.INVALID.value,
        "parsed_value": None,
        "reason": "Claimed invalid despite valid raw input.",
        "parse_source": parse_source.value,
    })

    with pytest.raises(ValueError, match="require invalid"):
        EuRoCCalibrationSourceValue.from_dict(json.loads(json.dumps(payload)))


def test_yaml_authority_consistency_byte_limit_boundaries_and_repeat_reconstruction():
    byte_limit = YamlParserConfig().max_document_bytes
    for size in (byte_limit - 1, byte_limit):
        raw_text = "x" * size
        source_value = EuRoCCalibrationSourceValue.from_parsed_value(
            "mav0/cam0/sensor.yaml",
            "distortion_model",
            raw_text,
            EuRoCCalibrationValueKind.STRING,
            raw_text,
        )
        payload = source_value.to_dict()
        for _ in range(2):
            source_value = EuRoCCalibrationSourceValue.from_dict(payload)
        assert source_value.parsed_value == raw_text

    oversized = "x" * (byte_limit + 1)
    with pytest.raises(ValueError, match="exceeds the 65536 byte limit"):
        EuRoCCalibrationSourceValue.from_parsed_value(
            "mav0/cam0/sensor.yaml",
            "distortion_model",
            oversized,
            EuRoCCalibrationValueKind.STRING,
            oversized,
        )

    multibyte_oversized = "μ" * (byte_limit // 2 + 1)
    assert len(multibyte_oversized) < byte_limit
    assert len(multibyte_oversized.encode("utf-8")) > byte_limit
    with pytest.raises(ValueError, match="exceeds the 65536 byte limit"):
        EuRoCCalibrationSourceValue.from_parsed_value(
            "mav0/cam0/sensor.yaml",
            "distortion_model",
            multibyte_oversized,
            EuRoCCalibrationValueKind.STRING,
            multibyte_oversized,
        )

    payload = _serialized_source_value_payload()
    payload.update({
        "source_key": "distortion_model",
        "raw_text": oversized,
        "value_kind": EuRoCCalibrationValueKind.STRING.value,
        "parsed_value": oversized,
        "expected_length": None,
    })
    for _ in range(2):
        with pytest.raises(ValueError, match="exceeds the 65536 byte limit"):
            EuRoCCalibrationSourceValue.from_dict(payload)


def test_source_value_json_round_trip_preserves_authority_and_source_location():
    raw = b"intrinsics: [0x1, 2, 3, 4]\n"
    document = source_document_from_bytes(
        raw,
        source_identifier="mav0/cam0/sensor.yaml",
        member_path="mav0/cam0/sensor.yaml",
    )
    parsed_document = parse_yaml_document(document)
    value = EuRoCCalibrationSourceValue.from_parsed_value(
        "mav0/cam0/sensor.yaml",
        "intrinsics",
        " [0x1, 2, 3, 4]",
        EuRoCCalibrationValueKind.FLOAT_ARRAY,
        (1.0, 2.0, 3.0, 4.0),
        expected_length=4,
        source_location=parsed_document.location_for(("intrinsics",)),
    )

    encoded = json.dumps(value.to_dict())
    restored = EuRoCCalibrationSourceValue.from_dict(json.loads(encoded))

    assert restored == value
    assert restored.presence == CalibrationPresenceStatus.PRESENT
    assert restored.parse_source == EuRoCCalibrationParseSource.YAML_PARSER
    assert restored.parsed_value == (1.0, 2.0, 3.0, 4.0)
    assert restored.raw_text == " [0x1, 2, 3, 4]"
    assert restored.source_location == value.source_location


@pytest.mark.parametrize(
    ("raw_text", "parsed_value"),
    [
        (" [1.0, 2.0, 3.0, 4.0]", (1.0, 2.0, 3.0, 4.0)),
        (" [1.0e+2, 2.5e+2, 3, 4]", (100.0, 250.0, 3.0, 4.0)),
        (" [0x1, 2, 3, 4]", (1.0, 2.0, 3.0, 4.0)),
    ],
)
def test_authoritative_decimal_scientific_and_hex_values_survive_copy_and_json(raw_text, parsed_value):
    source_value = EuRoCCalibrationSourceValue.from_parsed_value(
        "mav0/cam0/sensor.yaml",
        "intrinsics",
        raw_text,
        EuRoCCalibrationValueKind.FLOAT_ARRAY,
        parsed_value,
        expected_length=4,
    )

    restored = EuRoCCalibrationSourceValue.from_dict(
        json.loads(json.dumps(source_value.to_dict()))
    )
    assert restored == source_value
    assert restored.parse_source == EuRoCCalibrationParseSource.YAML_PARSER
    assert replace(source_value) == source_value
    assert copy.copy(source_value) == source_value
    assert copy.deepcopy(source_value) == source_value


def _serialized_source_value_payload():
    return EuRoCCalibrationSourceValue.from_parsed_value(
        "mav0/cam0/sensor.yaml",
        "intrinsics",
        " [1.0, 2.0, 3.0, 4.0]",
        EuRoCCalibrationValueKind.FLOAT_ARRAY,
        (1.0, 2.0, 3.0, 4.0),
        expected_length=4,
    ).to_dict()


@pytest.mark.parametrize(
    "required_field",
    [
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
    ],
)
def test_from_dict_rejects_every_missing_version_one_field(required_field):
    payload = _serialized_source_value_payload()
    payload.pop(required_field)

    with pytest.raises(ValueError, match="missing required fields"):
        EuRoCCalibrationSourceValue.from_dict(payload)


@pytest.mark.parametrize(
    ("version", "message"),
    [
        (True, "must be an integer"),
        (1.0, "must be an integer"),
        ("1", "must be an integer"),
        (None, "must be an integer"),
        (2, "Unsupported serialized source-value schema version: 2"),
    ],
)
def test_from_dict_validates_exact_schema_version_type_and_value(version, message):
    payload = _serialized_source_value_payload()
    payload["schema_version"] = version

    with pytest.raises(ValueError, match=message):
        EuRoCCalibrationSourceValue.from_dict(payload)


@pytest.mark.parametrize(
    ("field_name", "invalid_value", "message"),
    [
        ("source_member", 1, "source_member must be a string"),
        ("source_key", None, "source_key must be a string"),
        ("raw_text", 1, "raw_text must be a string or None"),
        ("outcome", 1, "outcome must be a string enum value"),
        ("value_kind", "OTHER", "value_kind has unsupported value"),
        ("parsed_value", {"value": 1}, "parsed_value must be a scalar"),
        ("reason", 1, "reason must be a string or None"),
        ("expected_length", True, "expected_length must be a positive integer"),
        ("source_location", 1, "source_location must be a mapping or None"),
        ("presence", "PRESENT?", "presence has unsupported value"),
        ("parse_source", "YAML", "parse_source has unsupported value"),
    ],
)
def test_from_dict_rejects_incorrect_version_one_field_types(field_name, invalid_value, message):
    payload = _serialized_source_value_payload()
    payload[field_name] = invalid_value

    with pytest.raises(ValueError, match=message):
        EuRoCCalibrationSourceValue.from_dict(payload)


def test_from_dict_rejects_unknown_and_misspelled_fields():
    payload = _serialized_source_value_payload()
    payload["parse_soruce"] = payload.pop("parse_source")

    with pytest.raises(ValueError, match="unknown fields: parse_soruce"):
        EuRoCCalibrationSourceValue.from_dict(payload)


def test_from_dict_rejects_non_string_outer_keys():
    payload = _serialized_source_value_payload()
    payload[1] = "unexpected"

    with pytest.raises(ValueError, match="keys must be strings"):
        EuRoCCalibrationSourceValue.from_dict(payload)


def test_from_dict_validates_nested_source_location_and_anchor_fields():
    payload = _serialized_source_value_payload()
    payload["source_location"] = {
        "document_id": "mav0/cam0/sensor.yaml",
        "member_path": "mav0/cam0/sensor.yaml",
        "field_path": ["intrinsics"],
        "start_line": 1,
        "start_column": 13,
        "end_line": 1,
        "end_column": 31,
        "start_offset": 12,
        "end_offset": 30,
        "source_span": "[1.0, 2.0, 3.0, 4.0]",
        "origin": "DIRECT",
        "anchor_definition": None,
    }
    for field_name, invalid_value in (
        ("start_line", True),
        ("field_path", ("intrinsics",)),
        ("origin", "UNKNOWN_ORIGIN"),
    ):
        malformed = json.loads(json.dumps(payload))
        malformed["source_location"][field_name] = invalid_value
        with pytest.raises(ValueError):
            EuRoCCalibrationSourceValue.from_dict(malformed)

    del payload["source_location"]["source_span"]
    with pytest.raises(ValueError, match="source_location is missing required fields: source_span"):
        EuRoCCalibrationSourceValue.from_dict(payload)

    payload["source_location"]["source_span"] = "[1.0, 2.0, 3.0, 4.0]"
    payload["source_location"]["anchor_definition"] = {
        "document_id": "mav0/cam0/sensor.yaml",
        "field_path": ["shared"],
        "start_offset": 0,
    }
    with pytest.raises(ValueError, match="anchor_definition is missing required fields: end_offset"):
        EuRoCCalibrationSourceValue.from_dict(payload)


def test_source_value_serialization_preserves_legacy_and_not_attempted_states():
    legacy = EuRoCCalibrationSourceValue.from_raw_text(
        "mav0/cam0/sensor.yaml",
        "intrinsics",
        " [1.0, 2.0, 3.0, 4.0]",
        EuRoCCalibrationValueKind.FLOAT_ARRAY,
        expected_length=4,
    )
    missing = EuRoCCalibrationSourceValue.from_raw_text(
        "mav0/cam0/sensor.yaml",
        "distortion_model",
        None,
        EuRoCCalibrationValueKind.STRING,
    )
    unknown = EuRoCCalibrationSourceValue(
        source_member="mav0/cam0/sensor.yaml",
        source_key="intrinsics",
        raw_text=None,
        outcome=EuRoCCalibrationParseOutcome.NOT_ATTEMPTED,
        value_kind=EuRoCCalibrationValueKind.FLOAT_ARRAY,
        reason="Document parsing failed.",
        expected_length=4,
        presence=CalibrationPresenceStatus.UNKNOWN,
        parse_source=EuRoCCalibrationParseSource.NOT_ATTEMPTED,
    )
    invalid = EuRoCCalibrationSourceValue(
        source_member="mav0/cam0/sensor.yaml",
        source_key="intrinsics",
        raw_text=' ["1", 2, 3, 4]',
        outcome=EuRoCCalibrationParseOutcome.INVALID,
        value_kind=EuRoCCalibrationValueKind.FLOAT_ARRAY,
        reason="Numeric-looking strings are unsupported.",
        expected_length=4,
        parse_source=EuRoCCalibrationParseSource.YAML_PARSER,
    )

    for source_value in (legacy, missing, unknown, invalid):
        restored = EuRoCCalibrationSourceValue.from_dict(
            json.loads(json.dumps(source_value.to_dict()))
        )
        assert restored == source_value
        assert replace(source_value) == source_value
    assert legacy.parse_source == EuRoCCalibrationParseSource.LEGACY_RAW_TEXT
    assert missing.presence == CalibrationPresenceStatus.MISSING
    assert unknown.presence == CalibrationPresenceStatus.UNKNOWN
    assert invalid.parse_source == EuRoCCalibrationParseSource.YAML_PARSER


def test_camera_defaulted_distortion_metadata_survives_replace():
    missing_model = EuRoCCalibrationSourceValue.from_raw_text(
        "mav0/cam0/sensor.yaml",
        "distortion_model",
        None,
        EuRoCCalibrationValueKind.STRING,
    )
    defaulted = replace(
        valid_calibration(),
        source_values={"distortion_model": missing_model},
        component_evidence=None,
        distortion_model_defaulted=True,
    )

    assert replace(defaulted).distortion_model_defaulted is True
    assert defaulted.source_values["distortion_model"].presence == CalibrationPresenceStatus.MISSING
    assert "distortion_model_defaulted" in {item.name for item in fields(defaulted)}


@pytest.mark.parametrize(
    ("raw_text", "value_kind", "expected_length"),
    [
        ("[1, 2, 3]", EuRoCCalibrationValueKind.FLOAT_ARRAY, 4),
        ("[1, 2, nan, 4]", EuRoCCalibrationValueKind.FLOAT_ARRAY, 4),
        (
            "cols: 4\nrows: 3\ndata: [1, 0, 0, 0]",
            EuRoCCalibrationValueKind.TRANSFORM_4X4,
            16,
        ),
    ],
)
def test_calibration_source_value_marks_malformed_arrays_invalid(raw_text, value_kind, expected_length):
    value = EuRoCCalibrationSourceValue.from_raw_text(
        "mav0/cam0/sensor.yaml",
        "intrinsics" if value_kind == EuRoCCalibrationValueKind.FLOAT_ARRAY else "T_BS",
        raw_text,
        value_kind,
        expected_length=expected_length,
    )

    assert value.outcome == EuRoCCalibrationParseOutcome.INVALID
    assert value.raw_text == raw_text
    assert value.parsed_value is None
    assert value.reason


def test_calibration_source_value_rejects_inconsistent_parsed_representation():
    with pytest.raises(ValueError, match="inconsistent"):
        EuRoCCalibrationSourceValue(
            source_member="mav0/cam0/sensor.yaml",
            source_key="intrinsics",
            raw_text="[1, 2, 3, 4]",
            outcome=EuRoCCalibrationParseOutcome.PARSED,
            value_kind=EuRoCCalibrationValueKind.FLOAT_ARRAY,
            parsed_value=(1.0, 2.0, 3.0, 5.0),
            expected_length=4,
        )


def test_calibration_source_values_mapping_is_immutable():
    value = EuRoCCalibrationSourceValue.from_raw_text(
        "mav0/cam0/sensor.yaml",
        "intrinsics",
        "[458.0, 457.0, 367.0, 248.0]",
        EuRoCCalibrationValueKind.FLOAT_ARRAY,
        expected_length=4,
    )
    source_values = {"intrinsics": value}
    calibration = EuRoCCameraCalibration(
        "cam0",
        np.array([[458.0, 0.0, 367.0], [0.0, 457.0, 248.0], [0.0, 0.0, 1.0]]),
        None,
        np.zeros(4),
        "radial-tangential",
        752,
        480,
        None,
        None,
        None,
        "mav0/cam0/sensor.yaml",
        "AVAILABLE",
        source_values=source_values,
    )

    assert calibration.source_values["intrinsics"] is value
    source_values.clear()
    assert "intrinsics" in calibration.source_values
    with pytest.raises(TypeError):
        calibration.source_values["resolution"] = value


def test_tum_pose_consistency_and_unavailable_values():
    position = np.array([1.0, 2.0, 3.0])
    quaternion = np.array([0.0, 0.0, 0.0, 1.0])
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = position

    tum = EuRoCTUMPose(valid_timestamp(), 0, position, quaternion, pose, "NUMERICALLY_MATCHED_CAM0_NOT_INDEPENDENTLY_DOCUMENTED", "VALID")
    assert tum.pose_RC0 is not None

    inconsistent = pose.copy()
    inconsistent[0, 3] = 99.0
    with pytest.raises(ValueError, match="inconsistent"):
        EuRoCTUMPose(valid_timestamp(), 0, position, quaternion, inconsistent, "NUMERICALLY_MATCHED_CAM0_NOT_INDEPENDENTLY_DOCUMENTED", "VALID")


def test_stereo_exact_match_and_unmatched_validation():
    stereo = EuRoCStereoSync(10, 12, 100, 100, 0, "EXACT_MATCH")
    assert stereo.residual_ns == 0

    with pytest.raises(ValueError, match="equal"):
        EuRoCStereoSync(10, 12, 100, 101, 1, "EXACT_MATCH")
    with pytest.raises(ValueError, match="residual_ns equal"):
        EuRoCStereoSync(10, 12, 100, 100, 1, "EXACT_MATCH")
    with pytest.raises(ValueError, match="residual_ns"):
        EuRoCStereoSync(10, None, 100, None, 1, "UNMATCHED_CAM1")


def test_integrity_diagnostics_and_frame_sample_compatibility():
    first_image = EuRoCImageRecord("cam0", 1, "100", 100, "mav0/cam0/data/100.png")
    second_image = EuRoCImageRecord("cam0", 2, "100", 100, "mav0/cam0/data/100.png")
    diagnostics = EuRoCIntegrityDiagnostics(
        duplicate_timestamps=(1,),
        non_monotonic_rows=(2,),
        invalid_rows=(EuRoCSourceRow("cam0", 3),),
        missing_images=(first_image,),
        unmatched_stereo=(),
        malformed_values=(EuRoCSourceRow("cam1", 6),),
        invalid_timestamp_rows=(EuRoCSourceRow("cam0", 3),),
        missing_camera_csvs=(EuRoCMissingCameraCSV("cam1", "mav0/cam1/data.csv"),),
        duplicate_image_records=(EuRoCDuplicateImageRecord("cam0", "mav0/cam0/data/100.png", (first_image, second_image)),),
        orphan_image_records=(EuRoCOrphanImageRecord("cam1", "mav0/cam1/data/orphan.png"),),
    )
    assert diagnostics.invalid_rows == (EuRoCSourceRow("cam0", 3),)
    assert diagnostics.missing_images == (first_image,)
    assert diagnostics.duplicate_image_records[0].records == (first_image, second_image)

    sample = FrameSample(frame_id=1, image_path=Path("frame.jpg"))
    assert sample.frame_id == 1


def test_timestamp_diagnostic_legacy_constructor_compatibility_and_empty_defaults():
    stream_positional = EuRoCStreamDiagnostics(
        3, 2, 1, True, 0, 0, (100,), (2,),
    )
    stream_keyword = EuRoCStreamDiagnostics(
        csv_rows=3,
        valid_rows=2,
        invalid_rows=1,
        duplicate_timestamps=(100,),
        non_monotonic_source_indices=(2,),
    )
    integrity_positional = EuRoCIntegrityDiagnostics((100,), (2,), (), (), (), ())
    integrity_keyword = EuRoCIntegrityDiagnostics(
        duplicate_timestamps=(100,),
        non_monotonic_rows=(2,),
        invalid_rows=(),
        missing_images=(),
        unmatched_stereo=(),
        malformed_values=(),
    )
    empty_stream = EuRoCStreamDiagnostics(0, 0, 0)
    empty_integrity = EuRoCIntegrityDiagnostics((), (), (), (), (), ())

    assert stream_positional.duplicate_timestamps == stream_keyword.duplicate_timestamps == (100,)
    assert stream_positional.non_monotonic_source_indices == stream_keyword.non_monotonic_source_indices == (2,)
    assert integrity_positional.duplicate_timestamps == integrity_keyword.duplicate_timestamps == (100,)
    assert integrity_positional.non_monotonic_rows == integrity_keyword.non_monotonic_rows == (2,)
    assert empty_stream.duplicate_timestamps == empty_stream.non_monotonic_source_indices == ()
    assert empty_stream.duplicate_timestamp_records == empty_stream.timestamp_regression_records == ()
    assert empty_integrity.duplicate_timestamps == empty_integrity.non_monotonic_rows == ()
    assert empty_integrity.duplicate_timestamp_records == empty_integrity.timestamp_regression_records == ()


def test_stereo_sync_contract_preserves_frame_references_and_reasons():
    calibration = valid_calibration()
    cam0_frame = EuRoCCameraFrame(
        "cam0", 1, valid_timestamp(), Path("sequence.zip"),
        "mav0/cam0/data/1403636579763555584.png", None, 752, 480, calibration,
    )
    cam1_frame = EuRoCCameraFrame(
        "cam1", 2, valid_timestamp(), Path("sequence.zip"),
        "mav0/cam1/data/1403636579763555584.png", None, 752, 480,
        valid_calibration("cam1"),
    )
    ambiguous_timestamp = EuRoCTimestampMetadata("200", 200, 3, "VALID")
    ambiguous_cam0_frame = EuRoCCameraFrame(
        "cam0", 3, ambiguous_timestamp, Path("sequence.zip"),
        "mav0/cam0/data/200_a.png", None, 752, 480, calibration,
    )
    duplicate_timestamp = EuRoCTimestampMetadata("200", 200, 5, "VALID")
    duplicate_cam0_frame = EuRoCCameraFrame(
        "cam0", 5, duplicate_timestamp, Path("sequence.zip"),
        "mav0/cam0/data/200_b.png", None, 752, 480, calibration,
    )
    ambiguous_cam1_frame = EuRoCCameraFrame(
        "cam1", 4, EuRoCTimestampMetadata("200", 200, 4, "VALID"),
        Path("sequence.zip"), "mav0/cam1/data/200.png", None, 752, 480,
        valid_calibration("cam1"),
    )
    unmatched_timestamp = EuRoCTimestampMetadata("300", 300, 6, "VALID")
    unmatched_frame = EuRoCCameraFrame(
        "cam0", 6, unmatched_timestamp, Path("sequence.zip"),
        "mav0/cam0/data/300.png", None, 752, 480, calibration,
    )
    matched = EuRoCStereoSync(
        1, 2, valid_timestamp().parsed_ns, valid_timestamp().parsed_ns, 0,
        "EXACT_MATCH", cam0_frame, cam1_frame,
    )
    ambiguous = EuRoCAmbiguousStereoGroup(200, (ambiguous_cam0_frame, duplicate_cam0_frame), (ambiguous_cam1_frame,))
    unmatched = EuRoCStereoFrameIssue(unmatched_frame, "NO_EXACT_TIMESTAMP_MATCH")
    result = EuRoCStereoSyncResult(
        matched_pairs=(matched,),
        unmatched_cam0=(unmatched,),
        ambiguous_timestamp_groups=(ambiguous,),
    )

    assert result.matched_pairs[0].cam0_frame is cam0_frame
    assert result.matched_pairs[0].cam1_frame is cam1_frame
    assert [issue.reason for issue in result.unmatched_records].count("AMBIGUOUS_DUPLICATE_TIMESTAMP") == 3
    assert unmatched in result.unmatched_records


def test_asl_quaternion_adapter_matches_reference_rotation_matrices():
    for case_name, source_quaternion, expected_rotation in _asl_rotation_cases():
        converted = asl_quaternion_to_saru_wxyz(source_quaternion)
        asl_rotation = _asl_rotation_matrix(source_quaternion)
        saru_rotation = quaternion_to_rotation_matrix(converted, ordering="wxyz")

        np.testing.assert_allclose(asl_rotation, expected_rotation, atol=1e-12, err_msg=case_name)
        np.testing.assert_allclose(saru_rotation, expected_rotation, atol=1e-12, err_msg=case_name)
        assert np.linalg.det(saru_rotation) == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(saru_rotation.T @ saru_rotation, np.eye(3), atol=1e-12)
        assert not converted.flags.writeable


def test_asl_quaternion_adapter_normalizes_and_preserves_source_values():
    source_quaternion = 3.0 * np.array([np.sqrt(0.5), -np.sqrt(0.5), 0.0, 0.0])
    original_source = source_quaternion.copy()

    converted = asl_quaternion_to_saru_wxyz(source_quaternion)

    np.testing.assert_array_equal(source_quaternion, original_source)
    np.testing.assert_allclose(converted, [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0], atol=1e-12)
    assert not np.shares_memory(source_quaternion, converted)
    source_quaternion[:] = 0.0
    np.testing.assert_allclose(
        quaternion_to_rotation_matrix(converted, ordering="wxyz"),
        _asl_rotation_matrix(original_source),
        atol=1e-12,
    )


def test_asl_quaternion_adapter_rejects_invalid_inputs():
    for invalid_quaternion in (
        np.zeros(3),
        np.zeros(4),
        np.array([1.0, np.nan, 0.0, 0.0]),
        np.array([1.0, np.inf, 0.0, 0.0]),
    ):
        with pytest.raises(ValueError):
            asl_quaternion_to_saru_wxyz(invalid_quaternion)


def test_generic_hamilton_quaternion_convention_remains_unchanged():
    quaternion = np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0])
    expected_positive_x_rotation = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ])
    np.testing.assert_allclose(
        quaternion_to_rotation_matrix(quaternion, ordering="wxyz"),
        expected_positive_x_rotation,
        atol=1e-12,
    )


def test_source_pose_preserves_raw_quaternion_and_unresolved_frames():
    raw_quaternion = 2.5 * np.array([np.sqrt(0.5), -np.sqrt(0.5), 0.0, 0.0])
    converted_quaternion = asl_quaternion_to_saru_wxyz(raw_quaternion)
    source_position = np.array([1.25, -2.5, 0.75])
    pose = EuRoCSourcePose(
        timestamp=EuRoCTimestampMetadata(
            "1403636579763555584", 1403636579763555584, 9, "VALID",
        ),
        source_index=9,
        source_stream="state_groundtruth_estimate0",
        reference_frame="R",
        source_frame="S",
        position_source_in_reference_m=source_position,
        raw_quaternion_source_to_reference_asl_wxyz=raw_quaternion,
        quaternion_source_to_reference_saru_wxyz=converted_quaternion,
        status="VALID",
    )

    raw_quaternion[:] = 0.0
    source_position[:] = 0.0
    np.testing.assert_allclose(
        pose.raw_quaternion_source_to_reference_asl_wxyz,
        2.5 * np.array([np.sqrt(0.5), -np.sqrt(0.5), 0.0, 0.0]),
    )
    np.testing.assert_allclose(pose.position_source_in_reference_m, [1.25, -2.5, 0.75])
    np.testing.assert_allclose(
        quaternion_to_rotation_matrix(pose.quaternion_source_to_reference_saru_wxyz, ordering="wxyz"),
        _asl_rotation_matrix(pose.raw_quaternion_source_to_reference_asl_wxyz),
        atol=1e-12,
    )
    assert pose.physical_source_frame_identity == "UNRESOLVED"
    assert pose.body_frame_relationship == "UNRESOLVED"
    assert pose.source_stream == "state_groundtruth_estimate0"
    assert pose.source_index == 9
    assert not np.shares_memory(pose.position_source_in_reference_m, source_position)
    assert not np.shares_memory(pose.raw_quaternion_source_to_reference_asl_wxyz, raw_quaternion)
    assert not pose.position_source_in_reference_m.flags.writeable
    assert not pose.raw_quaternion_source_to_reference_asl_wxyz.flags.writeable
    assert not pose.quaternion_source_to_reference_saru_wxyz.flags.writeable
    assert not hasattr(pose, "pose_RB")
    assert not hasattr(pose, "pose_RC")


def test_source_pose_timestamp_and_source_row_must_agree():
    with pytest.raises(ValueError, match="timestamp.source_row"):
        EuRoCSourcePose(
            timestamp=valid_timestamp(),
            source_index=9,
            source_stream="state_groundtruth_estimate0",
            reference_frame="R",
            source_frame="S",
            position_source_in_reference_m=np.zeros(3),
            raw_quaternion_source_to_reference_asl_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            quaternion_source_to_reference_saru_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            status="VALID",
        )


def test_source_pose_readonly_arrays_can_be_explicitly_made_writeable():
    raw_quaternion = np.array([1.0, 0.0, 0.0, 0.0])
    pose = EuRoCSourcePose(
        timestamp=valid_timestamp(),
        source_index=1,
        source_stream="state_groundtruth_estimate0",
        reference_frame="R",
        source_frame="S",
        position_source_in_reference_m=np.array([1.0, 2.0, 3.0]),
        raw_quaternion_source_to_reference_asl_wxyz=raw_quaternion,
        quaternion_source_to_reference_saru_wxyz=asl_quaternion_to_saru_wxyz(raw_quaternion),
        status="VALID",
    )

    for array in (
        pose.position_source_in_reference_m,
        pose.raw_quaternion_source_to_reference_asl_wxyz,
        pose.quaternion_source_to_reference_saru_wxyz,
    ):
        assert not array.flags.writeable
        array.setflags(write=True)
        array[0] += 1.0
        assert array.flags.writeable


def test_source_pose_rejects_invalid_quaternions_and_inconsistent_conversion():
    def create_pose(raw_quaternion, converted_quaternion, *, status="VALID"):
        return EuRoCSourcePose(
            timestamp=valid_timestamp(),
            source_index=1,
            source_stream="state_groundtruth_estimate0",
            reference_frame="R",
            source_frame="S",
            position_source_in_reference_m=np.array([1.0, 2.0, 3.0]),
            raw_quaternion_source_to_reference_asl_wxyz=raw_quaternion,
            quaternion_source_to_reference_saru_wxyz=converted_quaternion,
            status=status,
        )

    for invalid_quaternion in (
        np.zeros(3),
        np.zeros(4),
        np.array([1.0, np.nan, 0.0, 0.0]),
        np.array([1.0, np.inf, 0.0, 0.0]),
    ):
        with pytest.raises(ValueError):
            create_pose(invalid_quaternion, asl_quaternion_to_saru_wxyz(np.array([1.0, 0.0, 0.0, 0.0])))

    raw = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="inconsistent"):
        create_pose(raw, np.array([0.0, 1.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="UNRESOLVED"):
        EuRoCSourcePose(
            timestamp=valid_timestamp(),
            source_index=1,
            source_stream="state_groundtruth_estimate0",
            reference_frame="R",
            source_frame="S",
            position_source_in_reference_m=np.zeros(3),
            raw_quaternion_source_to_reference_asl_wxyz=raw,
            quaternion_source_to_reference_saru_wxyz=asl_quaternion_to_saru_wxyz(raw),
            status="VALID",
            body_frame_relationship="IDENTICAL",
        )


def _identity(stream_name="cam0", sequence_name="MH_01_easy", dataset_name="euRoC_mav"):
    dataset = DatasetIdentity(dataset_name)
    sequence = SequenceIdentity(dataset, sequence_name, sequence_name)
    stream = StreamIdentity(sequence, stream_name, stream_name)
    return dataset, sequence, stream


def test_generic_identity_is_hashable_and_source_rows_are_unique():
    _, _, stream = _identity()
    record1 = RecordIdentity(stream, 1, "100.png")
    record2 = RecordIdentity(stream, 2, "200.png")

    assert record1 == RecordIdentity(stream, 1, "100.png")
    assert len({record1, record2}) == 2
    assert record1.stream.source_stream_name == "cam0"


def test_identity_rejects_empty_identifiers_and_invalid_source_rows():
    with pytest.raises(ValueError):
        DatasetIdentity("   ")
    with pytest.raises(ValueError):
        SequenceIdentity(DatasetIdentity("euRoC_mav"), " ")
    with pytest.raises(ValueError):
        StreamIdentity(SequenceIdentity(DatasetIdentity("euRoC_mav"), "MH_01_easy"), "")

    _, _, stream = _identity()
    for invalid_row in (0, -1, True):
        with pytest.raises(ValueError, match="1-based"):
            RecordIdentity(stream, invalid_row)


def test_different_dataset_and_sequence_names_do_not_collapse_identity():
    dataset_a, sequence_a, stream_a = _identity(dataset_name="dataset_a")
    dataset_b, sequence_b, stream_b = _identity(dataset_name="dataset_b")

    assert dataset_a != dataset_b
    assert sequence_a != sequence_b
    assert stream_a != stream_b

    _, other_sequence, _ = _identity(sequence_name="MH_02_easy")
    assert sequence_a != other_sequence


def test_exact_timestamp_preserves_raw_and_integer_value():
    _, _, stream = _identity()
    record = RecordIdentity(stream, 1)
    timestamp = ExactTimestampMetadata(
        raw_token="  1403636579763555584  ",
        value=1403636579763555584,
        unit=TimestampUnit.NANOSECOND,
        parse_status=TimestampParseStatus.VALID,
        clock_domain_id="camera-logical-clock",
        epoch=TimestampEpoch(TimestampEpochStatus.UNKNOWN),
        synchronization_status=TimestampSynchronizationStatus.UNKNOWN,
        synchronization_evidence=None,
        source_record=record,
    )

    assert timestamp.raw_token == "  1403636579763555584  "
    assert timestamp.normalized_token == "1403636579763555584"
    assert timestamp.value == 1403636579763555584
    assert isinstance(timestamp.value, int)


@pytest.mark.parametrize(
    ("raw_token", "expected_status", "expected_value", "expected_normalized"),
    [
        (" 100", "VALID", 100, "100"),
        ("100 ", "VALID", 100, "100"),
        (" 100 ", "VALID", 100, "100"),
        ("", "MISSING", None, None),
        ("   ", "MISSING", None, None),
        ("bad", "INVALID_SYNTAX", None, "bad"),
        ("0", "VALID", 0, "0"),
    ],
)
def test_euroc_timestamp_metadata_preserves_raw_token_consistently(
    raw_token,
    expected_status,
    expected_value,
    expected_normalized,
):
    from drone3d.datasets.euroc_reader import EuRoCZipReader

    _, _, stream = _identity()
    reader = object.__new__(EuRoCZipReader)
    timestamp = reader._parse_timestamp(raw_token, 7, stream)

    assert timestamp.raw_token == raw_token
    assert timestamp.parse_status == expected_status
    assert timestamp.parsed_ns == expected_value
    assert timestamp.exact_timestamp.raw_token == raw_token
    assert timestamp.exact_timestamp.normalized_token == expected_normalized
    assert timestamp.exact_timestamp.value == timestamp.parsed_ns
    assert timestamp.exact_timestamp.source_record == timestamp.record_identity


def test_missing_timestamp_field_is_distinct_from_empty_token():
    from drone3d.datasets.euroc_reader import EuRoCZipReader

    _, _, stream = _identity()
    reader = object.__new__(EuRoCZipReader)
    missing_field = reader._parse_timestamp(None, 8, stream)
    empty_field = reader._parse_timestamp("", 9, stream)

    assert missing_field.parse_status == empty_field.parse_status == "MISSING"
    assert missing_field.raw_token == empty_field.raw_token == ""
    assert missing_field.exact_timestamp.raw_token is None
    assert empty_field.exact_timestamp.raw_token == ""
    assert missing_field.record_identity.source_row == 8
    assert empty_field.record_identity.source_row == 9


def test_timestamp_missing_invalid_negative_and_parse_consistency():
    _, _, stream = _identity()
    record = RecordIdentity(stream, 3)

    missing = ExactTimestampMetadata("  ", None, TimestampUnit.NANOSECOND, TimestampParseStatus.MISSING,
                                      "camera-logical-clock", TimestampEpoch(TimestampEpochStatus.UNKNOWN),
                                      TimestampSynchronizationStatus.UNKNOWN, None, record)
    invalid = ExactTimestampMetadata("bad", None, TimestampUnit.NANOSECOND, TimestampParseStatus.INVALID_SYNTAX,
                                     "camera-logical-clock", TimestampEpoch(TimestampEpochStatus.UNKNOWN),
                                     TimestampSynchronizationStatus.UNKNOWN, None, record)
    negative = ExactTimestampMetadata("-20", None, TimestampUnit.NANOSECOND, TimestampParseStatus.INVALID_NEGATIVE,
                                      "camera-logical-clock", TimestampEpoch(TimestampEpochStatus.UNKNOWN),
                                      TimestampSynchronizationStatus.UNKNOWN, None, record)

    assert missing.normalized_token is None
    assert invalid.normalized_token == "bad"
    assert negative.normalized_token == "-20"
    with pytest.raises(ValueError, match="VALID timestamps"):
        ExactTimestampMetadata("100", None, TimestampUnit.NANOSECOND, TimestampParseStatus.VALID,
                               None, TimestampEpoch(TimestampEpochStatus.UNKNOWN),
                               TimestampSynchronizationStatus.UNKNOWN, None, record)


def test_verified_timestamp_sync_requires_evidence():
    _, _, stream = _identity()
    record = RecordIdentity(stream, 1)
    with pytest.raises(ValueError, match="synchronization_evidence"):
        ExactTimestampMetadata("100", 100, TimestampUnit.NANOSECOND, TimestampParseStatus.VALID,
                               None, TimestampEpoch(TimestampEpochStatus.UNKNOWN),
                               TimestampSynchronizationStatus.VERIFIED, None, record)


def test_stream_qualified_duplicate_and_regression_diagnostics():
    _, _, cam0 = _identity("cam0")
    _, _, cam1 = _identity("cam1")

    duplicate = DuplicateTimestampDiagnostic(cam0, 100, (1, 3))
    cam1_duplicate = DuplicateTimestampDiagnostic(cam1, 100, (2, 4))
    regression = TimestampRegressionDiagnostic(cam0, 1, 100, 2, 90)

    assert duplicate.timestamp_ns == cam1_duplicate.timestamp_ns
    assert duplicate.stream != cam1_duplicate.stream
    assert duplicate.source_rows == (1, 3)
    assert regression.previous_timestamp_ns == 100
    assert regression.current_timestamp_ns == 90


def test_duplicate_diagnostic_order_and_invalid_source_rows():
    _, _, stream = _identity()
    with pytest.raises(ValueError, match="deterministically ordered"):
        DuplicateTimestampDiagnostic(stream, 100, (3, 1))
    with pytest.raises(ValueError, match="at least two"):
        DuplicateTimestampDiagnostic(stream, 100, (1,))
