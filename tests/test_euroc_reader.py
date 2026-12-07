from importlib import import_module
from pathlib import Path
import hashlib
import zipfile

import numpy as np
import pytest

from drone3d.datasets import (
    CalibrationFrameSemanticsStatus,
    CalibrationParseStatus,
    CalibrationPresenceStatus,
    CalibrationScientificStatus,
    CalibrationStructureStatus,
    CalibrationUnitStatus,
    EuRoCCalibrationLoadError,
    EuRoCCalibrationParseOutcome,
    EuRoCCalibrationParseSource,
    TimestampEpochStatus,
    TimestampSynchronizationStatus,
    TimestampUnit,
    EuRoCSourcePose,
    EuRoCSourceRow,
    EuRoCZipReader,
    SourceDocument,
    SourceDocumentOutcome,
    YamlParserConfig,
    asl_quaternion_to_saru_wxyz,
)
from drone3d.geometry import quaternion_to_rotation_matrix


CAM0_SENSOR = """# General sensor definitions.
sensor_type: camera
comment: VI-Sensor cam0
T_BS:
  cols: 4
  rows: 4
  data: [1.0, 0.0, 0.0, 0.1,
         0.0, 1.0, 0.0, 0.2,
         0.0, 0.0, 1.0, 0.3,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [458.654, 457.296, 367.215, 248.375]
distortion_model: radial-tangential
distortion_coefficients: [-0.28340811, 0.07395907, 0.00019359, 0.0000176187114]
"""

CAM1_SENSOR = """# General sensor definitions.
sensor_type: camera
comment: VI-Sensor cam1
T_BS:
  cols: 4
  rows: 4
  data: [1.0, 0.0, 0.0, -0.0198435579556,
         0.0, 1.0, 0.0, 0.0453689425024,
         0.0, 0.0, 1.0, 0.00786212447038,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [457.587, 456.134, 379.999, 255.238]
distortion_model: radial-tangential
distortion_coefficients: [-0.28368365, 0.07451284, -0.00010473, -0.00003555907]
"""

IMU_SENSOR = """sensor_type: imu
T_BS:
  cols: 4
  rows: 4
  data: [1.0, 0.0, 0.0, 0.0,
         0.0, 1.0, 0.0, 0.0,
         0.0, 0.0, 1.0, 0.0,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 200
gyroscope_noise_density: 1.6968e-04
gyroscope_random_walk: 1.9393e-05
accelerometer_noise_density: 2.0000e-3
accelerometer_random_walk: 3.0000e-3
"""


def write_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member, content in members.items():
            archive.writestr(member, content)
    return path


def valid_members():
    cam0_csv = (
        "#timestamp [ns],filename\n"
        "100,100.png\n"
        "200,200.png\n"
    )
    cam1_csv = (
        "#timestamp [ns],filename\n"
        "100,100.png\n"
        "300,300.png\n"
    )
    imu_csv = (
        "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n"
        "50,0.1,0.2,0.3,9.8,0.0,0.0\n"
        "100,0.2,0.3,0.4,9.8,0.1,0.0\n"
        "150,0.3,0.4,0.5,9.8,0.2,0.0\n"
    )
    gt_csv = (
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z,b_w_RS_S_x,b_w_RS_S_y,b_w_RS_S_z,b_a_RS_S_x,b_a_RS_S_y,b_a_RS_S_z\n"
        "100,1.0,2.0,3.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0\n"
        "200,1.1,2.1,3.1,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0\n"
    )
    return {
        "mav0/cam0/data.csv": cam0_csv.encode(),
        "mav0/cam1/data.csv": cam1_csv.encode(),
        "mav0/imu0/data.csv": imu_csv.encode(),
        "mav0/state_groundtruth_estimate0/data.csv": gt_csv.encode(),
        "mav0/cam0/sensor.yaml": CAM0_SENSOR.encode(),
        "mav0/cam1/sensor.yaml": CAM1_SENSOR.encode(),
        "mav0/imu0/sensor.yaml": IMU_SENSOR.encode(),
        "mav0/cam0/data/100.png": b"cam0-100",
        "mav0/cam0/data/200.png": b"cam0-200",
        "mav0/cam1/data/100.png": b"cam1-100",
        "mav0/cam1/data/300.png": b"cam1-300",
    }


def set_camera_records(members, camera_name, records, image_filenames=None):
    prefix = f"mav0/{camera_name}/data/"
    for member in tuple(members):
        if member.startswith(prefix) and member.endswith(".png"):
            members.pop(member)

    csv_rows = ["#timestamp [ns],filename"]
    csv_rows.extend(f"{timestamp},{filename}" for timestamp, filename in records)
    members[f"mav0/{camera_name}/data.csv"] = ("\n".join(csv_rows) + "\n").encode()

    filenames = image_filenames
    if filenames is None:
        filenames = tuple(filename for _, filename in records)
    for filename in filenames:
        members[f"{prefix}{filename}"] = f"{camera_name}:{filename}".encode()


def test_generic_record_identity_and_exact_timestamp_are_attached(tmp_path):
    archive = write_zip(tmp_path / "identity.zip", valid_members())
    result = EuRoCZipReader(archive).load_sequence()

    cam_frame = result.camera_frames["cam0"][0]
    imu_sample = result.imu_samples[0]
    source_pose = result.ground_truth[0]

    for record in (cam_frame, imu_sample, source_pose):
        identity = record.record_identity
        assert identity is not None
        assert identity.stream.sequence.dataset.dataset_namespace == "euroc_mav"
        assert identity.stream.sequence.sequence_id == "identity"
        assert identity.source_row >= 1

    assert cam_frame.record_identity.stream.source_stream_name == "cam0"
    assert imu_sample.record_identity.stream.source_stream_name == "imu0"
    assert source_pose.record_identity.stream.source_stream_name == "state_groundtruth_estimate0"

    for timestamp in (
        cam_frame.timestamp,
        imu_sample.timestamp,
        source_pose.timestamp,
    ):
        exact = timestamp.exact_timestamp
        assert exact is not None
        assert exact.unit == TimestampUnit.NANOSECOND
        assert exact.epoch.status == TimestampEpochStatus.UNKNOWN
        assert exact.synchronization_status == TimestampSynchronizationStatus.UNKNOWN
        assert exact.source_record == timestamp.record_identity

    assert cam_frame.timestamp.raw_token == "100"
    assert cam_frame.timestamp.exact_timestamp.raw_token == "100"
    assert cam_frame.timestamp.parsed_ns == 100
    assert isinstance(cam_frame.timestamp.parsed_ns, int)
    assert source_pose.physical_source_frame_identity == "UNRESOLVED"
    assert source_pose.body_frame_relationship == "UNRESOLVED"


def test_reader_preserves_raw_timestamp_tokens_and_missing_row_identity(tmp_path):
    members = valid_members()
    members["mav0/cam0/data.csv"] = (
        "#timestamp [ns],filename\n"
        " 100,100.png\n"
        "200 ,200.png\n"
        " 300 ,300.png\n"
        ",empty.png\n"
        "   ,spaces.png\n"
        "bad,invalid.png\n"
        "0,0.png\n"
    ).encode()
    members["mav0/imu0/data.csv"] = (
        "#timestamp [ns],w_RS_S_x,w_RS_S_y,w_RS_S_z,a_RS_S_x,a_RS_S_y,a_RS_S_z\n"
        "\n"
        "bad,0.1,0.2,0.3,9.8,0.0,0.0\n"
        "0,0.1,0.2,0.3,9.8,0.0,0.0\n"
    ).encode()
    for token, filename in (
        (" 100", "100.png"),
        ("200 ", "200.png"),
        (" 300 ", "300.png"),
        ("", "empty.png"),
        ("   ", "spaces.png"),
        ("bad", "invalid.png"),
        ("0", "0.png"),
    ):
        members[f"mav0/cam0/data/{filename}"] = token.encode()

    result = EuRoCZipReader(write_zip(tmp_path / "timestamp_tokens.zip", members)).load_sequence()
    frames = result.camera_frames["cam0"]

    assert [frame.timestamp.raw_token for frame in frames] == [
        " 100", "200 ", " 300 ", "", "   ", "bad", "0",
    ]
    assert [frame.timestamp.parse_status for frame in frames] == [
        "VALID", "VALID", "VALID", "MISSING", "MISSING", "INVALID_SYNTAX", "VALID",
    ]
    assert [frame.timestamp.parsed_ns for frame in frames] == [100, 200, 300, None, None, None, 0]
    assert all(
        frame.timestamp.exact_timestamp.raw_token == frame.timestamp.raw_token
        for frame in frames
    )
    assert all(
        frame.timestamp.exact_timestamp.value == frame.timestamp.parsed_ns
        and frame.timestamp.exact_timestamp.source_record == frame.record_identity
        for frame in frames
    )

    imu_missing = result.imu_samples[0]
    imu_invalid = result.imu_samples[1]
    assert imu_missing.timestamp.parse_status == "MISSING"
    assert imu_missing.timestamp.exact_timestamp.raw_token is None
    assert imu_missing.record_identity.source_row == 1
    assert imu_invalid.timestamp.parse_status == "INVALID_SYNTAX"
    assert imu_invalid.record_identity.source_row == 2


def test_valid_sequence_loads_stream_counts_and_lazy_images(tmp_path):
    archive = write_zip(tmp_path / "MH_01_easy.zip", valid_members())
    before = hashlib.sha256(archive.read_bytes()).digest()

    reader = EuRoCZipReader(archive)
    result = reader.load_sequence()

    assert result.sequence.name == "MH_01_easy"
    assert result.camera_diagnostics["cam0"].csv_rows == 2
    assert result.camera_diagnostics["cam1"].csv_rows == 2
    assert result.imu_diagnostics.csv_rows == 3
    assert result.ground_truth_diagnostics.csv_rows == 2

    cam0_frame = result.camera_frames["cam0"][0]
    assert cam0_frame.timestamp.parsed_ns == 100
    assert reader.load_image_frame(cam0_frame) == b"cam0-100"

    assert hashlib.sha256(archive.read_bytes()).digest() == before


def test_reader_calibration_values_retain_camera_and_imu_source_provenance(tmp_path):
    result = EuRoCZipReader(write_zip(tmp_path / "calibration_provenance.zip", valid_members())).load_sequence()
    camera = result.calibrations["cam0"]
    imu = result.imu_calibration

    assert imu is not None
    assert set(camera.source_values) == {
        "intrinsics",
        "distortion_model",
        "distortion_coefficients",
        "resolution",
        "T_BS",
    }
    assert set(imu.source_values) == {
        "rate_hz",
        "T_BS",
        "gyroscope_noise_density",
        "gyroscope_random_walk",
        "accelerometer_noise_density",
        "accelerometer_random_walk",
    }
    assert camera.source_values["intrinsics"].source_member == "mav0/cam0/sensor.yaml"
    assert camera.source_values["intrinsics"].source_key == "intrinsics"
    assert camera.source_values["intrinsics"].presence == CalibrationPresenceStatus.PRESENT
    assert camera.source_values["intrinsics"].parse_source == EuRoCCalibrationParseSource.YAML_PARSER
    assert camera.source_values["intrinsics"].raw_text == " [458.654, 457.296, 367.215, 248.375]"
    assert camera.source_values["intrinsics"].outcome == EuRoCCalibrationParseOutcome.PARSED
    assert camera.source_values["intrinsics"].parsed_value == (458.654, 457.296, 367.215, 248.375)
    intrinsics_location = camera.source_values["intrinsics"].source_location
    assert intrinsics_location.field_path == ("intrinsics",)
    model_value = camera.source_values["distortion_model"]
    assert model_value.source_location.field_path == ("distortion_model",)
    assert model_value.source_location.source_span == "radial-tangential"
    assert camera.distortion_model == "radial-tangential"
    assert camera.distortion_model_defaulted is False
    assert intrinsics_location.source_span == "[458.654, 457.296, 367.215, 248.375]"
    assert camera.component_evidence["camera.intrinsics"].source_provenance[0].location == intrinsics_location
    assert camera.source_values["distortion_model"].raw_text == " radial-tangential"
    assert camera.source_values["distortion_model"].parsed_value == "radial-tangential"
    assert camera.source_values["distortion_coefficients"].outcome == EuRoCCalibrationParseOutcome.PARSED
    assert camera.source_values["resolution"].parsed_value == (752, 480)
    assert camera.source_values["T_BS"].source_member == camera.source
    assert len(camera.source_values["T_BS"].parsed_value) == 16
    transform_value = camera.source_values["T_BS"]
    assert transform_value.raw_text.startswith("\n  cols: 4\n  rows: 4\n  data: [")
    assert transform_value.source_location.source_span.startswith("cols: 4\n  rows: 4\n  data: [")
    assert tuple(camera.component_evidence) == (
        "camera.distortion_coefficients",
        "camera.distortion_model",
        "camera.extrinsic",
        "camera.intrinsics",
        "camera.original_dimensions",
    )
    assert camera.component_evidence["camera.intrinsics"].structure_status == CalibrationStructureStatus.VALID
    assert camera.component_evidence["camera.distortion_coefficients"].structure_status == CalibrationStructureStatus.VALID
    assert camera.component_evidence["camera.original_dimensions"].structure_status == CalibrationStructureStatus.VALID
    assert camera.component_evidence["camera.distortion_model"].structure_status == CalibrationStructureStatus.NOT_ASSESSED
    assert camera.component_evidence["camera.distortion_model"].unit_status == CalibrationUnitStatus.UNKNOWN
    assert camera.component_evidence["camera.intrinsics"].unit_status == CalibrationUnitStatus.UNKNOWN
    assert camera.component_evidence["camera.extrinsic"].unit_status == CalibrationUnitStatus.UNKNOWN
    model_evidence = camera.component_evidence["camera.distortion_model"]
    assert model_evidence.frame_semantics_status == CalibrationFrameSemanticsStatus.UNKNOWN
    assert model_evidence.frame_claim is None
    assert model_evidence.scientific_status == CalibrationScientificStatus.UNASSESSED
    camera_extrinsic = camera.component_evidence["camera.extrinsic"]
    assert camera_extrinsic.frame_semantics_status == CalibrationFrameSemanticsStatus.SOURCE_DECLARED
    assert camera_extrinsic.frame_claim.convention == "T_BS"
    assert camera_extrinsic.frame_claim.source_frame is None
    assert camera_extrinsic.frame_claim.destination_frame is None


    assert imu.source_values["rate_hz"].source_member == "mav0/imu0/sensor.yaml"
    assert imu.source_values["rate_hz"].source_key == "rate_hz"
    assert imu.source_values["rate_hz"].raw_text == " 200"
    assert imu.source_values["rate_hz"].parsed_value == 200.0
    assert imu.source_values["T_BS"].outcome == EuRoCCalibrationParseOutcome.PARSED
    assert imu.source_values["gyroscope_noise_density"].parsed_value == pytest.approx(1.6968e-4)
    assert imu.source_values["gyroscope_random_walk"].parsed_value == pytest.approx(1.9393e-5)
    assert imu.source_values["accelerometer_noise_density"].parsed_value == pytest.approx(2.0e-3)
    assert imu.source_values["accelerometer_random_walk"].parsed_value == pytest.approx(3.0e-3)
    assert tuple(imu.component_evidence) == (
        "imu.accelerometer_noise_density",
        "imu.accelerometer_random_walk",
        "imu.extrinsic",
        "imu.gyroscope_noise_density",
        "imu.gyroscope_random_walk",
        "imu.nominal_frequency",
    )
    imu_extrinsic = imu.component_evidence["imu.extrinsic"]
    assert imu_extrinsic.structure_status == CalibrationStructureStatus.VALID
    assert imu_extrinsic.frame_semantics_status == CalibrationFrameSemanticsStatus.SOURCE_DECLARED
    assert imu_extrinsic.frame_claim.convention == "T_BS"
    assert imu_extrinsic.frame_claim.source_frame is None
    assert imu_extrinsic.frame_claim.destination_frame is None
    nominal_frequency = imu.component_evidence["imu.nominal_frequency"]
    assert nominal_frequency.unit_status == CalibrationUnitStatus.SOURCE_DECLARED

    assert nominal_frequency.unit == "Hz"
    assert imu_extrinsic.unit_status == CalibrationUnitStatus.UNKNOWN
    assert imu.component_evidence["imu.gyroscope_noise_density"].unit_status == CalibrationUnitStatus.UNKNOWN
    assert all(
        evidence.scientific_status == CalibrationScientificStatus.UNASSESSED
        for evidence in (*camera.component_evidence.values(), *imu.component_evidence.values())
    )
    assert result.calibration_yaml_results["mav0/cam0/sensor.yaml"].outcome.value == "PARSED"
    assert result.calibration_yaml_results["mav0/imu0/sensor.yaml"].outcome.value == "PARSED"


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("[1, 2, 367, 248]", (1.0, 2.0, 367.0, 248.0)),
        ("[1, 2.5, 367, 248]", (1.0, 2.5, 367.0, 248.0)),
        ("[1.0e+2, 2.5e+2, 367, 248]", (100.0, 250.0, 367.0, 248.0)),
        ("[0x1, 2, 367, 248]", (1.0, 2.0, 367.0, 248.0)),
    ],
)
def test_reader_uses_yaml_numeric_values_and_retains_raw_provenance(tmp_path, sequence, expected):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(
        "intrinsics: [458.654, 457.296, 367.215, 248.375]",
        f"intrinsics: {sequence}",
    ).encode()

    result = EuRoCZipReader(write_zip(tmp_path / "yaml_numeric_values.zip", members)).load_sequence()
    source_value = result.calibrations["cam0"].source_values["intrinsics"]

    assert source_value.parsed_value == expected
    assert source_value.raw_text == f" {sequence}"
    assert source_value.source_location.source_span == sequence
    assert source_value.source_location.field_path == ("intrinsics",)


@pytest.mark.parametrize(
    ("key_declaration", "tag_directive"),
    [
        ("intrinsics", ""),
        ('"intrinsics"', ""),
        ("!!str intrinsics", ""),
        ("!!str 'intrinsics'", ""),
        ("!<tag:yaml.org,2002:str> intrinsics", ""),
        ("!s!str intrinsics", "%TAG !s! tag:yaml.org,2002:\n---\n"),
    ],
)
def test_reader_extracts_plain_and_explicitly_tagged_string_root_keys(
    tmp_path,
    key_declaration,
    tag_directive,
):
    members = valid_members()
    original = "intrinsics: [458.654, 457.296, 367.215, 248.375]"
    sensor_text = CAM0_SENSOR.replace(
        original,
        f"{key_declaration}: [458.654, 457.296, 367.215, 248.375]",
    )
    members["mav0/cam0/sensor.yaml"] = (tag_directive + sensor_text).encode()

    result = EuRoCZipReader(write_zip(tmp_path / "tagged_root_key.zip", members)).load_sequence()
    source_value = result.calibrations["cam0"].source_values["intrinsics"]

    assert source_value.outcome == EuRoCCalibrationParseOutcome.PARSED
    assert source_value.parsed_value == (458.654, 457.296, 367.215, 248.375)
    assert source_value.raw_text == " [458.654, 457.296, 367.215, 248.375]"
    assert source_value.source_location.field_path == ("intrinsics",)
    assert source_value.source_location.source_span == "[458.654, 457.296, 367.215, 248.375]"


@pytest.mark.parametrize(
    ("field", "expected", "raw_fragment"),
    [
        (
            "intrinsics:\n  - 1 # inline\n  # retained comment\n  - 2\n  - 367\n  - 248",
            (1.0, 2.0, 367.0, 248.0),
            "\n  - 1 # inline\n  # retained comment\n  - 2\n  - 367\n  - 248\n",
        ),
        (
            "intrinsics: [1, 2,\n  367, 248]",
            (1.0, 2.0, 367.0, 248.0),
            " [1, 2,\n  367, 248]",
        ),
    ],
)
def test_reader_preserves_complete_multiline_sequence_source_fragments(tmp_path, field, expected, raw_fragment):
    members = valid_members()
    original = "intrinsics: [458.654, 457.296, 367.215, 248.375]"
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(original, field).encode()

    result = EuRoCZipReader(write_zip(tmp_path / "multiline_intrinsics.zip", members)).load_sequence()
    source_value = result.calibrations["cam0"].source_values["intrinsics"]

    assert source_value.parsed_value == expected
    assert source_value.raw_text == raw_fragment
    source_document = result.calibration_yaml_results["mav0/cam0/sensor.yaml"].document
    assert source_value.source_location.extract(source_document) == source_value.source_location.source_span
    assert source_value.source_location.extract(result.calibration_yaml_results["mav0/cam0/sensor.yaml"].document) == source_value.source_location.source_span


@pytest.mark.parametrize(
    ("style", "parsed_value", "supported"),
    [
        ("|", "radial-tangential\n", False),
        (">", "radial-tangential\n", False),
        ("|-", "radial-tangential", True),
        (">-", "radial-tangential", True),
        ("|+", "radial-tangential\n", False),
        (">+", "radial-tangential\n", False),
    ],
)
def test_reader_preserves_block_scalar_model_fragment(tmp_path, style, parsed_value, supported):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(
        "distortion_model: radial-tangential",
        f"distortion_model: {style}\n  radial-tangential",
    ).encode()

    reader = EuRoCZipReader(write_zip(tmp_path / "block_scalar_model.zip", members))
    if supported:
        result = reader.load_sequence()
        model_value = result.calibrations["cam0"].source_values["distortion_model"]
        assert result.calibrations["cam0"].distortion_model == "radial-tangential"
        document = result.calibration_yaml_results["mav0/cam0/sensor.yaml"].document
    else:
        with pytest.raises(EuRoCCalibrationLoadError) as error:
            reader.load_sequence()
        model_value = error.value.source_values["distortion_model"]
        document = error.value.yaml_result.document

    assert model_value.parsed_value == parsed_value
    assert model_value.raw_text == f" {style}\n  radial-tangential\n"
    assert model_value.source_location.source_span == f"{style}\n  radial-tangential\n"
    assert model_value.source_location.extract(document) == model_value.source_location.source_span


@pytest.mark.parametrize(
    ("field", "expected_reason"),
    [
        ('intrinsics: ["1", 2, 367, 248]', "non-numeric"),
        ("intrinsics: [nan, 2, 367, 248]", "non-numeric"),
        ("intrinsics: [.nan, 2, 367, 248]", "non-finite"),
        ("intrinsics: null", "sequence notation"),
        ("intrinsics: [1, 2, 367]", "Expected 4 values"),
    ],
)
def test_reader_rejects_invalid_yaml_calibration_values_with_location(tmp_path, field, expected_reason):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(
        "intrinsics: [458.654, 457.296, 367.215, 248.375]",
        field,
    ).encode()

    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "invalid_yaml_value.zip", members)).load_sequence()

    source_value = error.value.source_values["intrinsics"]
    assert source_value.outcome == EuRoCCalibrationParseOutcome.INVALID
    assert source_value.parse_source == EuRoCCalibrationParseSource.YAML_PARSER
    assert expected_reason in source_value.reason
    assert source_value.source_location.field_path == ("intrinsics",)
    assert source_value.source_location.source_span in field
    assert error.value.component_evidence["camera.intrinsics"].scientific_status == CalibrationScientificStatus.UNASSESSED


@pytest.mark.parametrize("declaration", ["null", '""'])
def test_explicit_null_or_empty_distortion_model_never_uses_legacy_fallback(tmp_path, declaration):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(
        "distortion_model: radial-tangential",
        f"distortion_model: {declaration}",
    ).encode()

    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "empty_distortion_model.zip", members)).load_sequence()

    source_value = error.value.source_values["distortion_model"]
    evidence = error.value.component_evidence["camera.distortion_model"]
    assert source_value.outcome == EuRoCCalibrationParseOutcome.INVALID
    assert source_value.parsed_value is None
    assert source_value.source_location.field_path == ("distortion_model",)
    assert evidence.presence == CalibrationPresenceStatus.PRESENT
    assert evidence.parse_status == CalibrationParseStatus.INVALID
    assert evidence.source_provenance[0].location == source_value.source_location
    assert evidence.scientific_status == CalibrationScientificStatus.UNASSESSED


def test_unsupported_explicit_distortion_model_is_rejected_with_source_evidence(tmp_path):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(
        "distortion_model: radial-tangential",
        "distortion_model: equidistant",
    ).encode()

    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "unsupported_distortion_model.zip", members)).load_sequence()

    source_value = error.value.source_values["distortion_model"]
    evidence = error.value.component_evidence["camera.distortion_model"]
    assert source_value.outcome == EuRoCCalibrationParseOutcome.PARSED
    assert source_value.parsed_value == "equidistant"
    assert source_value.source_location.source_span == "equidistant"
    assert evidence.parse_status == CalibrationParseStatus.PARSED
    assert evidence.structure_status == CalibrationStructureStatus.INVALID
    assert evidence.source_provenance[0].location == source_value.source_location
    assert evidence.scientific_status == CalibrationScientificStatus.UNASSESSED


@pytest.mark.parametrize(
    "invalid_yaml",
    [
        CAM0_SENSOR + "intrinsics: [1, 2, 3, 4]\n",
        CAM0_SENSOR + "alias_source: &source value\nalias_copy: *source\n",
        CAM0_SENSOR + "merge_source: &source {extra: value}\nmerged: {<<: *source}\n",
        CAM0_SENSOR + "unknown: !custom value\n",
        CAM0_SENSOR + "1: numeric-key\n",
        CAM0_SENSOR + "!!int intrinsics: [1, 2, 3, 4]\n",
        CAM0_SENSOR + "!!str intrinsics: [1, 2, 3, 4]\n",
        CAM0_SENSOR + "---\nsecond_document: true\n",
        "intrinsics: [1, 2\n",
    ],
)
def test_reader_rejects_yaml_policy_violations_with_parse_evidence(tmp_path, invalid_yaml):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = invalid_yaml.encode()

    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "invalid_sensor_yaml.zip", members)).load_sequence()

    assert error.value.source_values["intrinsics"].outcome == EuRoCCalibrationParseOutcome.NOT_ATTEMPTED
    assert error.value.source_values["intrinsics"].presence == CalibrationPresenceStatus.UNKNOWN
    assert error.value.component_evidence["camera.intrinsics"].presence == CalibrationPresenceStatus.UNKNOWN
    assert error.value.component_evidence["camera.intrinsics"].parse_status == CalibrationParseStatus.NOT_ATTEMPTED
    assert error.value.yaml_result.outcome.value == "INVALID"
    assert error.value.yaml_result.document.original_bytes == invalid_yaml.encode()
    assert all(value.presence == CalibrationPresenceStatus.UNKNOWN for value in error.value.source_values.values())
    assert all(value.presence == CalibrationPresenceStatus.UNKNOWN for value in error.value.component_evidence.values())
    assert error.value.component_evidence["camera.extrinsic"].frame_semantics_status == CalibrationFrameSemanticsStatus.UNKNOWN
    assert error.value.component_evidence["camera.extrinsic"].frame_claim is None


def test_reader_applies_yaml_document_limit_before_retaining_calibration_source(tmp_path):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = b"sensor_type: camera\n" + b"#" + b"x" * 256
    archive = write_zip(tmp_path / "oversized_sensor_yaml.zip", members)


    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(
            archive,
            yaml_config=YamlParserConfig(max_document_bytes=32),
        ).load_sequence()

    document = error.value.yaml_result.document
    assert document.outcome.value == "TOO_LARGE"
    assert document.original_bytes is None
    assert document.bytes_observed > 32
    assert all(value.presence == CalibrationPresenceStatus.UNKNOWN for value in error.value.source_values.values())
    assert all(value.presence == CalibrationPresenceStatus.UNKNOWN for value in error.value.component_evidence.values())


def test_missing_camera_sensor_member_has_unknown_field_presence(tmp_path):
    members = valid_members()
    members.pop("mav0/cam0/sensor.yaml")

    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "missing_camera_sensor.yaml.zip", members)).load_sequence()

    assert error.value.yaml_result.document.outcome == SourceDocumentOutcome.MISSING
    assert error.value.yaml_result.outcome.value == "NOT_ATTEMPTED"
    assert all(value.presence == CalibrationPresenceStatus.UNKNOWN for value in error.value.source_values.values())
    assert all(value.outcome == EuRoCCalibrationParseOutcome.NOT_ATTEMPTED for value in error.value.source_values.values())


def test_invalid_utf8_camera_document_has_unknown_field_presence(tmp_path):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = b"intrinsics: \xff"

    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "invalid_utf8_camera_sensor.zip", members)).load_sequence()

    assert error.value.yaml_result.document.outcome == SourceDocumentOutcome.MALFORMED
    assert error.value.yaml_result.outcome.value == "NOT_ATTEMPTED"
    assert error.value.yaml_result.document.original_bytes == b"intrinsics: \xff"
    assert all(value.presence == CalibrationPresenceStatus.UNKNOWN for value in error.value.source_values.values())


@pytest.mark.parametrize(
    ("raw_document", "document_outcome"),
    [(b"", SourceDocumentOutcome.EMPTY), (b"# comment only\n", SourceDocumentOutcome.LOADED)],
)
def test_empty_and_comment_only_imu_documents_remain_distinguishable(tmp_path, raw_document, document_outcome):
    members = valid_members()
    members["mav0/imu0/sensor.yaml"] = raw_document

    result = EuRoCZipReader(write_zip(tmp_path / "empty_imu_sensor.zip", members)).load_sequence()
    yaml_result = result.calibration_yaml_results["mav0/imu0/sensor.yaml"]

    assert result.imu_calibration is None
    assert yaml_result.document.outcome == document_outcome
    assert yaml_result.outcome.value == "EMPTY"


def test_reader_retains_synthetic_zip_read_failure_as_unknown_presence(tmp_path, monkeypatch):
    members = valid_members()
    archive_path = write_zip(tmp_path / "zip_read_failure.zip", members)
    reader_module = import_module("drone3d.datasets.euroc_reader")

    def failed_member_read(_archive, member_path, *, config):
        return SourceDocument(
            document_id=member_path,
            source_identifier=member_path,
            member_path=member_path,
            original_bytes=None,
            decoded_text=None,
            outcome=SourceDocumentOutcome.MALFORMED,
            bytes_observed=0,
            reason="Could not read ZIP member: synthetic decompression failure.",
        )

    monkeypatch.setattr(reader_module, "read_zip_member_document", failed_member_read)
    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(archive_path).load_sequence()

    assert error.value.yaml_result.document.outcome == SourceDocumentOutcome.MALFORMED
    assert "synthetic decompression failure" in error.value.yaml_result.document.reason
    assert all(value.presence == CalibrationPresenceStatus.UNKNOWN for value in error.value.source_values.values())


def test_invalid_imu_document_has_unknown_presence_and_no_source_claims(tmp_path):
    members = valid_members()
    members["mav0/imu0/sensor.yaml"] = b"rate_hz: [\n"

    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "invalid_imu_sensor.yaml.zip", members)).load_sequence()

    assert error.value.yaml_result.outcome.value == "INVALID"
    assert all(value.presence == CalibrationPresenceStatus.UNKNOWN for value in error.value.source_values.values())
    assert all(value.presence == CalibrationPresenceStatus.UNKNOWN for value in error.value.component_evidence.values())
    assert error.value.component_evidence["imu.nominal_frequency"].unit_status == CalibrationUnitStatus.UNKNOWN
    extrinsic = error.value.component_evidence["imu.extrinsic"]
    assert extrinsic.frame_semantics_status == CalibrationFrameSemanticsStatus.UNKNOWN
    assert extrinsic.frame_claim is None
    assert all(
        evidence.scientific_status == CalibrationScientificStatus.UNASSESSED
        for evidence in error.value.component_evidence.values()
    )


def test_nested_same_name_key_does_not_shadow_root_calibration_field(tmp_path):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(
        "intrinsics: [458.654, 457.296, 367.215, 248.375]\n",
        "metadata:\n  intrinsics: [not, a, calibration]\n"
        "intrinsics: [458.654, 457.296, 367.215, 248.375]\n",
    ).encode()

    result = EuRoCZipReader(write_zip(tmp_path / "nested_key.zip", members)).load_sequence()
    intrinsics = result.calibrations["cam0"].source_values["intrinsics"]

    assert intrinsics.outcome == EuRoCCalibrationParseOutcome.PARSED
    assert intrinsics.parsed_value == (458.654, 457.296, 367.215, 248.375)
    assert intrinsics.raw_text == " [458.654, 457.296, 367.215, 248.375]"


def test_missing_camera_source_key_is_retained_on_load_error(tmp_path):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(
        "intrinsics: [458.654, 457.296, 367.215, 248.375]\n",
        "",
    ).encode()

    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "missing_camera_intrinsics.zip", members)).load_sequence()

    evidence = error.value.source_values["intrinsics"]
    assert error.value.source_member == "mav0/cam0/sensor.yaml"
    assert evidence.source_member == "mav0/cam0/sensor.yaml"
    assert evidence.source_key == "intrinsics"
    assert evidence.outcome == EuRoCCalibrationParseOutcome.MISSING
    assert evidence.presence == CalibrationPresenceStatus.MISSING
    assert evidence.raw_text is None and evidence.parsed_value is None


def test_missing_distortion_model_is_distinct_from_legacy_model_value(tmp_path):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(
        "distortion_model: radial-tangential\n",
        "",
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "missing_distortion_model.zip", members)).load_sequence()
    camera = result.calibrations["cam0"]

    assert camera.distortion_model == "radial-tangential"
    assert camera.source_values["distortion_model"].outcome == EuRoCCalibrationParseOutcome.MISSING
    assert camera.source_values["distortion_model"].parsed_value is None
    assert camera.distortion_model_defaulted is True
    model_evidence = camera.component_evidence["camera.distortion_model"]
    assert model_evidence.presence == CalibrationPresenceStatus.MISSING
    assert model_evidence.parse_status == CalibrationParseStatus.NOT_ATTEMPTED
    assert model_evidence.source_provenance[0].location is None
    assert model_evidence.scientific_status == CalibrationScientificStatus.UNASSESSED


def test_missing_camera_extrinsic_maps_to_component_missing(tmp_path):
    members = valid_members()
    sensor_text = members["mav0/cam0/sensor.yaml"].decode()
    start = sensor_text.index("T_BS:")
    end = sensor_text.index("rate_hz:")
    members["mav0/cam0/sensor.yaml"] = (sensor_text[:start] + sensor_text[end:]).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "missing_camera_extrinsic.zip", members)).load_sequence()
    camera = result.calibrations["cam0"]
    extrinsic = camera.component_evidence["camera.extrinsic"]

    assert camera.status == "AVAILABLE"
    assert camera.extrinsic_body_from_camera is None
    assert extrinsic.presence == CalibrationPresenceStatus.MISSING
    assert extrinsic.parse_status == CalibrationParseStatus.NOT_ATTEMPTED
    assert extrinsic.frame_semantics_status == CalibrationFrameSemanticsStatus.UNKNOWN


def test_inline_malformed_camera_transform_is_present_and_invalid(tmp_path):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(
        "T_BS:\n  cols: 4\n  rows: 4\n  data: [1.0, 0.0, 0.0, 0.1,\n         0.0, 1.0, 0.0, 0.2,\n         0.0, 0.0, 1.0, 0.3,\n         0.0, 0.0, 0.0, 1.0]",
        "T_BS: [not-a-matrix]",
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "inline_invalid_camera_transform.zip", members)).load_sequence()
    source_value = result.calibrations["cam0"].source_values["T_BS"]

    assert source_value.outcome == EuRoCCalibrationParseOutcome.INVALID
    assert source_value.raw_text == " [not-a-matrix]"
    assert source_value.parsed_value is None
    assert result.calibrations["cam0"].extrinsic_body_from_camera is None
    extrinsic_evidence = result.calibrations["cam0"].component_evidence["camera.extrinsic"]
    assert extrinsic_evidence.presence == CalibrationPresenceStatus.PRESENT
    assert extrinsic_evidence.parse_status == CalibrationParseStatus.INVALID
    assert extrinsic_evidence.structure_status == CalibrationStructureStatus.NOT_ASSESSED


@pytest.mark.parametrize(
    ("replacement", "expected_reason"),
    [
        ("         0.0, 0.0, 0.0, bad]", "non-numeric"),
        ("         0.0, 0.0, 0.0, .inf]", "non-finite"),
    ],
)
def test_invalid_camera_transform_source_is_retained_on_load_error(tmp_path, replacement, expected_reason):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(
        "         0.0, 0.0, 0.0, 1.0]",
        replacement,
    ).encode()

    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "invalid_camera_transform.zip", members)).load_sequence()

    evidence = error.value.source_values["T_BS"]
    assert evidence.source_member == "mav0/cam0/sensor.yaml"
    assert evidence.source_key == "T_BS"
    assert evidence.outcome == EuRoCCalibrationParseOutcome.INVALID
    assert evidence.parsed_value is None
    assert expected_reason in evidence.reason


def test_parsed_but_structurally_invalid_camera_extrinsic_has_invalid_structure_evidence(tmp_path):
    members = valid_members()
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(
        "         0.0, 0.0, 0.0, 1.0]",
        "         0.0, 0.0, 0.0, 0.5]",
    ).encode()

    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "structurally_invalid_camera_extrinsic.zip", members)).load_sequence()

    evidence = error.value.component_evidence["camera.extrinsic"]
    assert evidence.presence == CalibrationPresenceStatus.PRESENT
    assert evidence.parse_status == CalibrationParseStatus.PARSED
    assert evidence.structure_status == CalibrationStructureStatus.INVALID
    assert "homogeneous bottom row" in evidence.structure_reason
    assert evidence.scientific_status == CalibrationScientificStatus.UNASSESSED


def test_parsed_but_structurally_invalid_imu_extrinsic_has_invalid_structure_evidence(tmp_path):
    members = valid_members()
    members["mav0/imu0/sensor.yaml"] = IMU_SENSOR.replace(
        "         0.0, 0.0, 0.0, 1.0]",
        "         0.0, 0.0, 0.0, 0.5]",
    ).encode()

    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "structurally_invalid_imu_extrinsic.zip", members)).load_sequence()

    evidence = error.value.component_evidence["imu.extrinsic"]
    assert evidence.presence == CalibrationPresenceStatus.PRESENT
    assert evidence.parse_status == CalibrationParseStatus.PARSED
    assert evidence.structure_status == CalibrationStructureStatus.INVALID
    assert "homogeneous bottom row" in evidence.structure_reason
    assert evidence.scientific_status == CalibrationScientificStatus.UNASSESSED


@pytest.mark.parametrize(
    ("replacement", "expected_reason"),
    [
        ("intrinsics: [bad, 457.296, 367.215, 248.375]", "non-numeric"),
        ("intrinsics: [nan, 457.296, 367.215, 248.375]", "non-numeric"),
        ("intrinsics: [.nan, 457.296, 367.215, 248.375]", "non-finite"),
        ("intrinsics: [458.654, 457.296, 367.215]", "Expected 4 values"),
    ],
)
def test_invalid_camera_source_values_are_attached_to_load_error(tmp_path, replacement, expected_reason):
    members = valid_members()
    original = "intrinsics: [458.654, 457.296, 367.215, 248.375]"
    members["mav0/cam0/sensor.yaml"] = CAM0_SENSOR.replace(original, replacement).encode()

    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "invalid_camera_intrinsics.zip", members)).load_sequence()

    evidence = error.value.source_values["intrinsics"]
    assert evidence.outcome == EuRoCCalibrationParseOutcome.INVALID
    assert evidence.raw_text == replacement.split(":", 1)[1]
    assert evidence.parsed_value is None
    assert expected_reason in evidence.reason


def test_missing_and_whitespace_imu_values_are_not_reported_as_parsed(tmp_path):
    members = valid_members()
    members["mav0/imu0/sensor.yaml"] = IMU_SENSOR.replace("rate_hz: 200\n", "").encode()
    missing_result = EuRoCZipReader(write_zip(tmp_path / "missing_imu_rate.zip", members)).load_sequence()
    missing_imu = missing_result.imu_calibration

    assert missing_imu is not None
    assert missing_imu.nominal_frequency_hz == 200.0
    assert missing_imu.source_values["rate_hz"].outcome == EuRoCCalibrationParseOutcome.MISSING
    assert missing_imu.source_values["rate_hz"].parsed_value is None
    rate_evidence = missing_imu.component_evidence["imu.nominal_frequency"]
    assert rate_evidence.presence == CalibrationPresenceStatus.MISSING
    assert rate_evidence.parse_status == CalibrationParseStatus.NOT_ATTEMPTED
    assert rate_evidence.structure_status == CalibrationStructureStatus.NOT_ASSESSED
    assert rate_evidence.unit_status == CalibrationUnitStatus.UNKNOWN

    members["mav0/imu0/sensor.yaml"] = IMU_SENSOR.replace("rate_hz: 200", "rate_hz:   ").encode()
    whitespace_result = EuRoCZipReader(write_zip(tmp_path / "whitespace_imu_rate.zip", members)).load_sequence()
    whitespace_imu = whitespace_result.imu_calibration

    assert whitespace_imu is not None
    assert whitespace_imu.source_values["rate_hz"].outcome == EuRoCCalibrationParseOutcome.INVALID
    assert whitespace_imu.source_values["rate_hz"].raw_text == "   "
    assert whitespace_imu.source_values["rate_hz"].parsed_value is None
    assert whitespace_imu.nominal_frequency_hz == 200.0
    whitespace_rate = whitespace_imu.component_evidence["imu.nominal_frequency"]
    assert whitespace_rate.presence == CalibrationPresenceStatus.PRESENT
    assert whitespace_rate.parse_status == CalibrationParseStatus.INVALID
    assert whitespace_rate.unit_status == CalibrationUnitStatus.SOURCE_DECLARED
    assert whitespace_rate.unit == "Hz"


def test_absent_imu_sensor_yaml_keeps_none_reader_behavior(tmp_path):
    members = valid_members()
    members.pop("mav0/imu0/sensor.yaml")
    result = EuRoCZipReader(write_zip(tmp_path / "missing_imu_sensor_yaml.zip", members)).load_sequence()

    assert result.imu_calibration is None
    yaml_result = result.calibration_yaml_results["mav0/imu0/sensor.yaml"]
    assert yaml_result.document.outcome == SourceDocumentOutcome.MISSING
    assert yaml_result.outcome.value == "NOT_ATTEMPTED"


def test_invalid_imu_noise_and_matrix_fields_retain_source_provenance(tmp_path):
    members = valid_members()
    members["mav0/imu0/sensor.yaml"] = IMU_SENSOR.replace(
        "gyroscope_noise_density: 1.6968e-04",
        "gyroscope_noise_density: .nan",
    ).encode()
    with pytest.raises(EuRoCCalibrationLoadError) as error:
        EuRoCZipReader(write_zip(tmp_path / "invalid_imu_noise.zip", members)).load_sequence()

    noise = error.value.source_values["gyroscope_noise_density"]
    assert noise.outcome == EuRoCCalibrationParseOutcome.INVALID
    assert noise.raw_text == " .nan"
    assert noise.parsed_value is None

    members = valid_members()
    members["mav0/imu0/sensor.yaml"] = IMU_SENSOR.replace(
        "         0.0, 0.0, 0.0, 1.0]",
        "         0.0, 0.0, 0.0]",
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "invalid_imu_matrix.zip", members)).load_sequence()
    imu = result.imu_calibration
    assert imu is not None
    assert imu.source_values["T_BS"].outcome == EuRoCCalibrationParseOutcome.INVALID
    assert imu.source_values["T_BS"].source_member == "mav0/imu0/sensor.yaml"
    assert imu.extrinsic_body_from_imu.status == "UNAVAILABLE"
    imu_extrinsic = imu.component_evidence["imu.extrinsic"]
    assert imu_extrinsic.presence == CalibrationPresenceStatus.PRESENT
    assert imu_extrinsic.parse_status == CalibrationParseStatus.INVALID
    assert imu_extrinsic.structure_status == CalibrationStructureStatus.NOT_ASSESSED


def test_missing_csv_files_are_reported_without_fabrication(tmp_path):
    members = valid_members()
    members.pop("mav0/cam1/data.csv")
    archive = write_zip(tmp_path / "missing_cam1.zip", members)

    result = EuRoCZipReader(archive).load_sequence()

    assert result.camera_diagnostics["cam1"].csv_rows == 0
    assert not result.camera_diagnostics["cam1"].csv_present
    assert result.camera_frames["cam1"] == ()
    assert result.integrity.missing_camera_csvs[0].camera_name == "cam1"
    assert result.integrity.missing_camera_csvs[0].expected_archive_member == "mav0/cam1/data.csv"


def test_missing_and_orphan_image_members_are_counted(tmp_path):
    members = valid_members()
    members.pop("mav0/cam0/data/200.png")
    members["mav0/cam0/data/orphan.png"] = b"orphan"
    archive = write_zip(tmp_path / "camera_integrity.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert diagnostics.missing_image_members == 1
    assert diagnostics.orphan_image_members == 1
    missing = diagnostics.missing_image_records[0]
    assert missing.camera_name == "cam0"
    assert missing.source_row == 2
    assert missing.raw_timestamp == "200"
    assert missing.parsed_timestamp_ns == 200
    assert missing.expected_archive_member == "mav0/cam0/data/200.png"
    assert result.integrity.missing_images == (missing,)
    assert result.integrity.invalid_timestamp_rows == ()
    assert diagnostics.orphan_image_records[0].archive_member == "mav0/cam0/data/orphan.png"


def test_missing_cam1_images_preserve_records_and_aggregate_order(tmp_path):
    members = valid_members()
    members.pop("mav0/cam0/data/200.png")
    members.pop("mav0/cam1/data/100.png")
    members.pop("mav0/cam1/data/300.png")
    archive = write_zip(tmp_path / "missing_camera_images.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    cam1_missing = result.camera_diagnostics["cam1"].missing_image_records

    assert [(record.source_row, record.raw_timestamp, record.parsed_timestamp_ns, record.expected_archive_member) for record in cam1_missing] == [
        (1, "100", 100, "mav0/cam1/data/100.png"),
        (2, "300", 300, "mav0/cam1/data/300.png"),
    ]
    assert [(record.camera_name, record.source_row) for record in result.integrity.missing_images] == [
        ("cam0", 2),
        ("cam1", 1),
        ("cam1", 2),
    ]
    stream_missing_count = sum(diagnostics.missing_image_members for diagnostics in result.camera_diagnostics.values())
    assert len(result.integrity.missing_images) == stream_missing_count == 3


def test_duplicate_image_filename_records_keep_all_source_rows(tmp_path):
    members = valid_members()
    members["mav0/cam0/data.csv"] = (
        "#timestamp [ns],filename\n"
        "100,100.png\n"
        "100,100.png\n"
        "200,200.png\n"
    ).encode()
    archive = write_zip(tmp_path / "duplicate_image_records.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert [frame.source_index for frame in result.camera_frames["cam0"]] == [1, 2, 3]
    assert len(diagnostics.duplicate_image_records) == 1
    duplicate = diagnostics.duplicate_image_records[0]
    assert duplicate.camera_name == "cam0"
    assert duplicate.archive_member == "mav0/cam0/data/100.png"
    assert [record.source_row for record in duplicate.records] == [1, 2]
    assert [record.raw_timestamp for record in duplicate.records] == ["100", "100"]
    assert result.integrity.duplicate_image_records == diagnostics.duplicate_image_records


def test_missing_images_are_separate_from_invalid_timestamps(tmp_path):
    members = valid_members()
    members["mav0/cam0/data.csv"] = (
        "#timestamp [ns],filename\n"
        "bad,100.png\n"
        "200,200.png\n"
    ).encode()
    members.pop("mav0/cam0/data/200.png")
    archive = write_zip(tmp_path / "separate_image_and_timestamp_issues.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert diagnostics.invalid_timestamp_rows == (1,)
    assert diagnostics.missing_image_members == 1
    assert [(record.source_row, record.expected_archive_member) for record in diagnostics.missing_image_records] == [
        (2, "mav0/cam0/data/200.png"),
    ]
    assert result.integrity.invalid_timestamp_rows == (EuRoCSourceRow("cam0", 1),)
    assert result.integrity.invalid_rows == (EuRoCSourceRow("cam0", 1),)
    assert result.integrity.missing_images[0].source_row == 2


def test_malformed_camera_rows_are_aggregated_without_image_confusion(tmp_path):
    members = valid_members()
    members["mav0/cam0/data.csv"] = (
        "#timestamp [ns],filename\n"
        "100,100.png\n"
        "200,200.png,extra\n"
    ).encode()
    archive = write_zip(tmp_path / "malformed_camera_row.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert diagnostics.malformed_rows == (2,)
    assert diagnostics.invalid_timestamp_rows == ()
    assert diagnostics.missing_image_members == 0
    assert result.integrity.invalid_rows == (EuRoCSourceRow("cam0", 2),)
    assert result.integrity.malformed_values == (EuRoCSourceRow("cam0", 2),)


def test_malformed_negative_duplicate_and_nonmonotonic_camera_timestamps(tmp_path):
    members = valid_members()
    members["mav0/cam0/data.csv"] = (
        "#timestamp [ns],filename\n"
        "100,100.png\n"
        "bad,bad.png\n"
        "-20,-20.png\n"
        "100,100.png\n"
        "150,150.png\n"
        "140,140.png\n"
    ).encode()
    archive = write_zip(tmp_path / "camera_bad_timestamps.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert diagnostics.csv_rows == 6
    assert diagnostics.valid_rows == 4
    assert diagnostics.invalid_rows >= 2
    assert diagnostics.duplicate_timestamps == (100,)
    assert diagnostics.non_monotonic_source_indices == (6,)


def test_imu_invalid_numeric_and_negative_timestamp_rows(tmp_path):
    members = valid_members()
    members["mav0/imu0/data.csv"] = (
        "#timestamp [ns],w_RS_S_x,w_RS_S_y,w_RS_S_z,a_RS_S_x,a_RS_S_y,a_RS_S_z\n"
        "50,0.1,0.2,0.3,9.8,0.0,0.0\n"
        "bad,0.1,0.2,0.3,9.8,0.0,0.0\n"
        "150,0.3,0.4,nan,9.8,0.2,0.0\n"
        "-10,0.1,0.2,0.3,9.8,0.0,0.0\n"
    ).encode()
    archive = write_zip(tmp_path / "imu_bad.zip", members)

    result = EuRoCZipReader(archive).load_sequence()

    assert result.imu_diagnostics.csv_rows == 4
    assert result.imu_diagnostics.valid_rows == 1
    assert result.imu_diagnostics.invalid_rows >= 3


def test_ground_truth_invalid_quaternion_and_numeric_rows(tmp_path):
    members = valid_members()
    members["mav0/state_groundtruth_estimate0/data.csv"] = (
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z,b_w_RS_S_x,b_w_RS_S_y,b_w_RS_S_z,b_a_RS_S_x,b_a_RS_S_y,b_a_RS_S_z\n"
        "100,1,2,3,1,0,0,0,0,0,0,0,0,0,0,0,0\n"
        "200,1,2,3,0,0,0,0,0,0,0,0,0,0,0,0,0\n"
        "300,1,2,nan,1,0,0,0,0,0,0,0,0,0,0,0,0\n"
    ).encode()
    archive = write_zip(tmp_path / "gt_bad.zip", members)

    result = EuRoCZipReader(archive).load_sequence()

    assert result.ground_truth_diagnostics.csv_rows == 3
    assert result.ground_truth_diagnostics.valid_rows == 1
    assert result.ground_truth_diagnostics.invalid_rows >= 2


def test_reader_returns_source_frame_safe_ground_truth_pose(tmp_path):
    members = valid_members()
    source_quaternion = np.array([np.sqrt(0.5), -np.sqrt(0.5), 0.0, 0.0])
    members["mav0/state_groundtruth_estimate0/data.csv"] = (
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z,b_w_RS_S_x,b_w_RS_S_y,b_w_RS_S_z,b_a_RS_S_x,b_a_RS_S_y,b_a_RS_S_z\n"
        "123456789,1.25,-2.5,0.75,"
        + ",".join(str(value) for value in source_quaternion)
        + ",0,0,0,0,0,0,0,0,0\n"
    ).encode()
    archive = write_zip(tmp_path / "source_pose_sequence.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    source_pose = result.ground_truth[0]
    expected_converted = asl_quaternion_to_saru_wxyz(source_quaternion)
    expected_rotation = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ])

    assert result.sequence.name == "source_pose_sequence"
    assert isinstance(source_pose, EuRoCSourcePose)
    assert source_pose.timestamp.parsed_ns == 123456789
    assert source_pose.source_index == 1
    assert source_pose.source_stream == "state_groundtruth_estimate0"
    assert (source_pose.reference_frame, source_pose.source_frame) == ("R", "S")
    np.testing.assert_array_equal(source_pose.position_source_in_reference_m, [1.25, -2.5, 0.75])
    np.testing.assert_array_equal(source_pose.raw_quaternion_source_to_reference_asl_wxyz, source_quaternion)
    np.testing.assert_allclose(source_pose.quaternion_source_to_reference_saru_wxyz, expected_converted, atol=1e-12)
    np.testing.assert_allclose(
        quaternion_to_rotation_matrix(source_pose.quaternion_source_to_reference_saru_wxyz, ordering="wxyz"),
        expected_rotation,
        atol=1e-12,
    )
    assert source_pose.physical_source_frame_identity == "UNRESOLVED"
    assert source_pose.body_frame_relationship == "UNRESOLVED"
    assert not hasattr(source_pose, "pose_RB")
    assert not hasattr(source_pose, "pose_RC")


def test_reader_invokes_quaternion_adapter_once_per_valid_quaternion(tmp_path, monkeypatch):
    reader_module = import_module("drone3d.datasets.euroc_reader")
    original_adapter = reader_module.asl_quaternion_to_saru_wxyz
    adapter_inputs = []

    def counting_adapter(quaternion):
        adapter_inputs.append(np.array(quaternion, dtype=np.float64, copy=True))
        return original_adapter(quaternion)

    monkeypatch.setattr(reader_module, "asl_quaternion_to_saru_wxyz", counting_adapter)
    result = EuRoCZipReader(write_zip(tmp_path / "adapter_call_count.zip", valid_members())).load_sequence()

    valid_source_quaternions = [pose for pose in result.ground_truth if pose.raw_quaternion_source_to_reference_asl_wxyz is not None and np.linalg.norm(pose.raw_quaternion_source_to_reference_asl_wxyz) > 1e-12]
    assert len(result.ground_truth) == len(valid_source_quaternions) == 2
    assert len(adapter_inputs) == len(valid_source_quaternions)
    assert all(pose.status == "VALID" for pose in valid_source_quaternions)


@pytest.mark.parametrize(
    ("quaternion_fields", "expected_raw"),
    [
        (("0", "0", "0", "0"), [0.0, 0.0, 0.0, 0.0]),
        (("1", "nan", "0", "0"), None),
        (("1", "inf", "0", "0"), None),
    ],
)
def test_reader_marks_invalid_ground_truth_quaternions_invalid(tmp_path, quaternion_fields, expected_raw):
    members = valid_members()
    values = ["1.25", "-2.5", "0.75", *quaternion_fields, *(["0"] * 9)]
    members["mav0/state_groundtruth_estimate0/data.csv"] = (
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z,b_w_RS_S_x,b_w_RS_S_y,b_w_RS_S_z,b_a_RS_S_x,b_a_RS_S_y,b_a_RS_S_z\n"
        "123456789," + ",".join(values) + "\n"
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "invalid_gt_quaternion.zip", members)).load_sequence()

    pose = result.ground_truth[0]
    assert pose.status == "INVALID"
    assert pose.timestamp.parsed_ns == 123456789
    assert pose.source_index == pose.timestamp.source_row == 1
    np.testing.assert_array_equal(pose.position_source_in_reference_m, [1.25, -2.5, 0.75])
    if expected_raw is None:
        assert pose.raw_quaternion_source_to_reference_asl_wxyz is None
    else:
        np.testing.assert_array_equal(pose.raw_quaternion_source_to_reference_asl_wxyz, expected_raw)
    assert pose.quaternion_source_to_reference_saru_wxyz is None
    assert result.ground_truth_diagnostics.valid_rows == 0
    assert result.ground_truth_diagnostics.invalid_rows == 1
    assert result.ground_truth_diagnostics.malformed_rows == (1,)


def test_reader_keeps_valid_pose_values_but_marks_invalid_timestamp_row_invalid(tmp_path):
    members = valid_members()
    members["mav0/state_groundtruth_estimate0/data.csv"] = (
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z,b_w_RS_S_x,b_w_RS_S_y,b_w_RS_S_z,b_a_RS_S_x,b_a_RS_S_y,b_a_RS_S_z\n"
        "bad,1.25,-2.5,0.75,0.7071067811865476,-0.7071067811865476,0,0,0,0,0,0,0,0,0,0,0\n"
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "invalid_gt_timestamp.zip", members)).load_sequence()

    pose = result.ground_truth[0]
    assert pose.status == "INVALID"
    assert pose.timestamp.parse_status == "INVALID_SYNTAX"
    assert pose.timestamp.source_row == pose.source_index == 1
    np.testing.assert_array_equal(pose.position_source_in_reference_m, [1.25, -2.5, 0.75])
    assert pose.raw_quaternion_source_to_reference_asl_wxyz is not None
    assert pose.quaternion_source_to_reference_saru_wxyz is not None
    assert result.ground_truth_diagnostics.invalid_timestamp_rows == (1,)
    assert result.ground_truth_diagnostics.valid_rows == 0


def test_camera_stream_asymmetry_is_preserved(tmp_path):
    members = valid_members()
    cam0_csv = "#timestamp [ns],filename\n" + "".join(f"{i},cam0_{i}.png\n" for i in range(1, 1923))
    cam1_csv = "#timestamp [ns],filename\n" + "".join(f"{i},cam1_{i}.png\n" for i in range(1, 2337))
    members["mav0/cam0/data.csv"] = cam0_csv.encode()
    members["mav0/cam1/data.csv"] = cam1_csv.encode()
    members.pop("mav0/cam0/data/100.png")
    members.pop("mav0/cam0/data/200.png")
    members.pop("mav0/cam1/data/100.png")
    members.pop("mav0/cam1/data/300.png")

    archive = write_zip(tmp_path / "V2_03_difficult.zip", members)
    result = EuRoCZipReader(archive).load_sequence()

    assert len(result.camera_frames["cam0"]) == 1922
    assert len(result.camera_frames["cam1"]) == 2336


def test_lazy_image_access_does_not_extract_and_closes_zip(tmp_path):
    archive = write_zip(tmp_path / "lazy.zip", valid_members())
    result = EuRoCZipReader(archive).load_sequence()
    frame = result.camera_frames["cam0"][0]

    first = EuRoCZipReader(archive).load_image_frame(frame)
    second = EuRoCZipReader(archive).load_image_frame(frame)

    assert first == b"cam0-100"
    assert second == b"cam0-100"
    assert not any(path.is_dir() for path in tmp_path.iterdir())


def test_single_exact_stereo_match_references_both_source_frames(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_100.png")])
    set_camera_records(members, "cam1", [("100", "cam1_100.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_one_match.zip", members)).load_sequence()

    assert len(result.stereo_sync.matched_pairs) == 1
    pair = result.stereo_sync.matched_pairs[0]
    assert (pair.cam0_timestamp_ns, pair.cam1_timestamp_ns, pair.residual_ns) == (100, 100, 0)
    assert pair.cam0_frame is result.camera_frames["cam0"][0]
    assert pair.cam1_frame is result.camera_frames["cam1"][0]
    assert result.stereo_sync.unmatched_records == ()
    assert result.integrity.unmatched_stereo == ()


def test_multiple_exact_matches_are_timestamp_ordered_not_row_paired(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("20", "cam0_20.png"), ("10", "cam0_10.png")])
    set_camera_records(members, "cam1", [("10", "cam1_10.png"), ("20", "cam1_20.png")])
    archive = write_zip(tmp_path / "stereo_multiple_matches.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    repeated = EuRoCZipReader(archive).load_sequence()
    pairs = result.stereo_sync.matched_pairs

    assert [(pair.cam0_timestamp_ns, pair.cam0_source_index, pair.cam1_source_index) for pair in pairs] == [
        (10, 2, 1),
        (20, 1, 2),
    ]
    assert [frame.timestamp.parsed_ns for frame in result.camera_frames["cam0"]] == [20, 10]
    assert [frame.timestamp.parsed_ns for frame in result.camera_frames["cam1"]] == [10, 20]
    assert [pair.cam0_timestamp_ns for pair in repeated.stereo_sync.matched_pairs] == [10, 20]
    assert result.integrity.unmatched_stereo == result.stereo_sync.unmatched_records


def test_cam0_frame_without_cam1_match_is_preserved(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_100.png")])
    set_camera_records(members, "cam1", [("200", "cam1_200.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_cam0_unmatched.zip", members)).load_sequence()

    assert result.stereo_sync.matched_pairs == ()
    assert [(issue.frame.source_index, issue.frame.timestamp.parsed_ns, issue.reason) for issue in result.stereo_sync.unmatched_cam0] == [
        (1, 100, "NO_EXACT_TIMESTAMP_MATCH"),
    ]
    assert [(issue.frame.source_index, issue.frame.timestamp.parsed_ns) for issue in result.stereo_sync.unmatched_cam1] == [
        (1, 200),
    ]
    assert result.integrity.unmatched_stereo == result.stereo_sync.unmatched_records


def test_cam1_frame_without_cam0_match_is_preserved(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [])
    set_camera_records(members, "cam1", [("300", "cam1_300.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_cam1_unmatched.zip", members)).load_sequence()

    assert result.stereo_sync.unmatched_cam0 == ()
    assert [(issue.frame.camera_name, issue.frame.source_index, issue.frame.timestamp.parsed_ns) for issue in result.stereo_sync.unmatched_cam1] == [
        ("cam1", 1, 300),
    ]


def test_different_timestamps_do_not_match_or_use_tolerance(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_100.png")])
    set_camera_records(members, "cam1", [("101", "cam1_101.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_timestamp_mismatch.zip", members)).load_sequence()

    assert result.stereo_sync.matched_pairs == ()
    assert result.stereo_sync.unmatched_cam0[0].frame.timestamp.parsed_ns == 100
    assert result.stereo_sync.unmatched_cam1[0].frame.timestamp.parsed_ns == 101


def test_duplicate_cam0_timestamp_group_is_ambiguous(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_a.png"), ("100", "cam0_b.png")])
    set_camera_records(members, "cam1", [("100", "cam1_100.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_duplicate_cam0.zip", members)).load_sequence()

    group = result.stereo_sync.ambiguous_timestamp_groups[0]
    assert group.timestamp_ns == 100
    assert [frame.source_index for frame in group.cam0_frames] == [1, 2]
    assert [frame.archive_member for frame in group.cam0_frames] == ["mav0/cam0/data/cam0_a.png", "mav0/cam0/data/cam0_b.png"]
    assert [frame.source_index for frame in group.cam1_frames] == [1]
    assert result.stereo_sync.matched_pairs == ()


def test_duplicate_cam1_timestamp_group_is_ambiguous(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_100.png")])
    set_camera_records(members, "cam1", [("100", "cam1_a.png"), ("100", "cam1_b.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_duplicate_cam1.zip", members)).load_sequence()

    group = result.stereo_sync.ambiguous_timestamp_groups[0]
    assert group.timestamp_ns == 100
    assert [frame.source_index for frame in group.cam0_frames] == [1]
    assert [frame.source_index for frame in group.cam1_frames] == [1, 2]
    assert result.stereo_sync.matched_pairs == ()


def test_duplicates_in_both_cameras_are_preserved_as_one_ambiguous_group(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_a.png"), ("100", "cam0_b.png")])
    set_camera_records(members, "cam1", [("100", "cam1_a.png"), ("100", "cam1_b.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_duplicates_both.zip", members)).load_sequence()

    assert result.stereo_sync.matched_pairs == ()
    assert len(result.stereo_sync.ambiguous_timestamp_groups) == 1
    group = result.stereo_sync.ambiguous_timestamp_groups[0]
    assert group.timestamp_ns == 100
    assert [frame.archive_member for frame in group.cam0_frames] == ["mav0/cam0/data/cam0_a.png", "mav0/cam0/data/cam0_b.png"]
    assert [frame.archive_member for frame in group.cam1_frames] == ["mav0/cam1/data/cam1_a.png", "mav0/cam1/data/cam1_b.png"]


def test_invalid_timestamps_are_separate_from_exact_matches(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("invalid", "cam0_invalid.png"), ("100", "cam0_100.png")])
    set_camera_records(members, "cam1", [("-1", "cam1_negative.png"), ("100", "cam1_100.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_invalid_timestamps.zip", members)).load_sequence()

    assert [(pair.cam0_timestamp_ns, pair.cam0_frame.source_index, pair.cam1_frame.source_index) for pair in result.stereo_sync.matched_pairs] == [
        (100, 2, 2),
    ]
    assert [(issue.frame.source_index, issue.frame.timestamp.raw_token, issue.reason) for issue in result.stereo_sync.invalid_timestamp_cam0] == [
        (1, "invalid", "INVALID_TIMESTAMP"),
    ]
    assert [(issue.frame.source_index, issue.frame.timestamp.raw_token, issue.reason) for issue in result.stereo_sync.invalid_timestamp_cam1] == [
        (1, "-1", "INVALID_TIMESTAMP"),
    ]


def test_sync_partitions_every_camera_frame_and_matches_integrity(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [
        ("100", "cam0_100.png"),
        ("200", "cam0_200_a.png"),
        ("200", "cam0_200_b.png"),
        ("bad", "cam0_bad.png"),
        ("400", "cam0_400.png"),
    ])
    set_camera_records(members, "cam1", [
        ("100", "cam1_100.png"),
        ("300", "cam1_300_a.png"),
        ("300", "cam1_300_b.png"),
        ("-1", "cam1_negative.png"),
        ("500", "cam1_500.png"),
    ])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_complete_partition.zip", members)).load_sequence()
    sync = result.stereo_sync

    categorized = [
        ("cam0", pair.cam0_frame.source_index) for pair in sync.matched_pairs
    ] + [
        ("cam1", pair.cam1_frame.source_index) for pair in sync.matched_pairs
    ]
    categorized.extend((issue.frame.camera_name, issue.frame.source_index) for issue in sync.unmatched_cam0)
    categorized.extend((issue.frame.camera_name, issue.frame.source_index) for issue in sync.unmatched_cam1)
    categorized.extend((issue.frame.camera_name, issue.frame.source_index) for issue in sync.invalid_timestamp_cam0)
    categorized.extend((issue.frame.camera_name, issue.frame.source_index) for issue in sync.invalid_timestamp_cam1)
    for group in sync.ambiguous_timestamp_groups:
        categorized.extend((frame.camera_name, frame.source_index) for frame in (*group.cam0_frames, *group.cam1_frames))

    expected = [
        (camera_name, frame.source_index)
        for camera_name in ("cam0", "cam1")
        for frame in result.camera_frames[camera_name]
    ]
    assert [group.timestamp_ns for group in sync.ambiguous_timestamp_groups] == [200, 300]
    assert sorted(categorized) == sorted(expected)
    assert len(categorized) == len(set(categorized)) == len(expected)
    assert result.integrity.unmatched_stereo == sync.unmatched_records


def test_same_timestamp_across_streams_is_not_a_cross_stream_duplicate(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_100.png")])
    set_camera_records(members, "cam1", [("100", "cam1_100.png")])

    result = EuRoCZipReader(write_zip(tmp_path / "cross_stream_overlap.zip", members)).load_sequence()

    assert result.camera_diagnostics["cam0"].duplicate_timestamp_records == ()
    assert result.camera_diagnostics["cam1"].duplicate_timestamp_records == ()
    assert result.integrity.duplicate_timestamp_records == ()
    assert result.camera_diagnostics["cam0"].stream_identity.stream_id == "cam0"
    assert result.camera_diagnostics["cam1"].stream_identity.stream_id == "cam1"


def test_duplicate_timestamp_is_stream_qualified(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "a.png"), ("100", "b.png")])

    result = EuRoCZipReader(write_zip(tmp_path / "stream_duplicate.zip", members)).load_sequence()

    duplicate = result.camera_diagnostics["cam0"].duplicate_timestamp_records[0]
    assert duplicate.timestamp_ns == 100
    assert duplicate.source_rows == (1, 2)
    assert duplicate.stream.source_stream_name == "cam0"
    assert duplicate.stream.sequence.sequence_id == "stream_duplicate"


def test_malformed_camera_row_timestamp_participates_in_duplicate_group(tmp_path):
    members = valid_members()
    members["mav0/cam0/data.csv"] = (
        "#timestamp [ns],filename\n"
        "100,\n"
        "100,100.png,extra\n"
        "100,100.png\n"
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "malformed_camera_duplicate.zip", members)).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert diagnostics.malformed_rows == (1, 2)
    assert [frame.source_index for frame in result.camera_frames["cam0"]] == [3]
    assert len(diagnostics.duplicate_timestamp_records) == 1
    duplicate = diagnostics.duplicate_timestamp_records[0]
    assert duplicate.timestamp_ns == 100
    assert duplicate.source_rows == (1, 2, 3)
    assert duplicate.stream.source_stream_name == "cam0"
    assert duplicate.stream.sequence.sequence_id == "malformed_camera_duplicate"
    assert duplicate.stream.sequence.dataset.dataset_namespace == "euroc_mav"
    assert diagnostics.duplicate_timestamps == tuple(sorted({
        record.timestamp_ns for record in diagnostics.duplicate_timestamp_records
    }))


def test_malformed_imu_row_timestamp_participates_in_duplicate_group(tmp_path):
    members = valid_members()
    members["mav0/imu0/data.csv"] = (
        "#timestamp [ns],w_RS_S_x,w_RS_S_y,w_RS_S_z,a_RS_S_x,a_RS_S_y,a_RS_S_z\n"
        "100,0.1,0.2\n"
        "100,0.1,0.2,0.3,9.8,0.0,0.0\n"
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "malformed_imu_duplicate.zip", members)).load_sequence()
    diagnostics = result.imu_diagnostics

    assert diagnostics.malformed_rows == (1,)
    assert len(diagnostics.duplicate_timestamp_records) == 1
    duplicate = diagnostics.duplicate_timestamp_records[0]
    assert duplicate.timestamp_ns == 100
    assert duplicate.source_rows == (1, 2)
    assert duplicate.stream.source_stream_name == "imu0"
    assert duplicate.stream.sequence.sequence_id == "malformed_imu_duplicate"
    assert diagnostics.duplicate_timestamps == tuple(sorted({
        record.timestamp_ns for record in diagnostics.duplicate_timestamp_records
    }))


def test_malformed_ground_truth_row_timestamp_participates_in_duplicate_group(tmp_path):
    members = valid_members()
    valid_gt_row = valid_members()["mav0/state_groundtruth_estimate0/data.csv"].decode().splitlines()[1]
    members["mav0/state_groundtruth_estimate0/data.csv"] = (
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z,b_w_RS_S_x,b_w_RS_S_y,b_w_RS_S_z,b_a_RS_S_x,b_a_RS_S_y,b_a_RS_S_z\n"
        "100,1,2\n"
        + valid_gt_row
        + "\n"
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "malformed_gt_duplicate.zip", members)).load_sequence()
    diagnostics = result.ground_truth_diagnostics

    assert diagnostics.malformed_rows == (1,)
    assert len(diagnostics.duplicate_timestamp_records) == 1
    duplicate = diagnostics.duplicate_timestamp_records[0]
    assert duplicate.timestamp_ns == 100
    assert duplicate.source_rows == (1, 2)
    assert duplicate.stream.source_stream_name == "state_groundtruth_estimate0"
    assert duplicate.stream.sequence.sequence_id == "malformed_gt_duplicate"
    assert diagnostics.duplicate_timestamps == tuple(sorted({
        record.timestamp_ns for record in diagnostics.duplicate_timestamp_records
    }))


def test_malformed_timestamp_row_participates_in_regression_with_source_provenance(tmp_path):
    members = valid_members()
    members["mav0/cam0/data.csv"] = (
        "#timestamp [ns],filename\n"
        "200,200.png,extra\n"
        "bad,bad.png\n"
        "100,100.png,extra\n"
        "50,50.png\n"
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "malformed_camera_regression.zip", members)).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert diagnostics.malformed_rows == (1, 3)
    assert diagnostics.invalid_timestamp_rows == (2,)
    assert len(diagnostics.timestamp_regression_records) == 2
    first, second = diagnostics.timestamp_regression_records
    assert (first.previous_source_row, first.previous_timestamp_ns) == (1, 200)
    assert (first.current_source_row, first.current_timestamp_ns) == (3, 100)
    assert (second.previous_source_row, second.previous_timestamp_ns) == (3, 100)
    assert (second.current_source_row, second.current_timestamp_ns) == (4, 50)
    assert first.stream == second.stream
    assert first.stream.sequence.sequence_id == "malformed_camera_regression"


def test_timestamp_diagnostics_are_deterministic_and_do_not_merge_streams(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [
        ("200", "cam0_200_a.png"),
        ("100", "cam0_100_a.png"),
        ("200", "cam0_200_b.png"),
        ("100", "cam0_100_b.png"),
    ])
    set_camera_records(members, "cam1", [
        ("100", "cam1_100_a.png"),
        ("100", "cam1_100_b.png"),
    ])
    members["mav0/imu0/data.csv"] = (
        "#timestamp [ns],w_RS_S_x,w_RS_S_y,w_RS_S_z,a_RS_S_x,a_RS_S_y,a_RS_S_z\n"
        "200,0.1,0.2,0.3,9.8,0.0,0.0\n"
        "100,0.1,0.2,0.3,9.8,0.0,0.0\n"
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "deterministic_timestamp_groups.zip", members)).load_sequence()

    cam0_diagnostics = result.camera_diagnostics["cam0"]
    camera_records = cam0_diagnostics.duplicate_timestamp_records
    assert [(record.timestamp_ns, record.source_rows) for record in camera_records] == [
        (100, (2, 4)),
        (200, (1, 3)),
    ]
    cam1_diagnostics = result.camera_diagnostics["cam1"]
    assert [(record.timestamp_ns, record.source_rows) for record in cam1_diagnostics.duplicate_timestamp_records] == [
        (100, (1, 2)),
    ]
    aggregate = result.integrity.duplicate_timestamp_records
    assert [(record.stream.stream_id, record.timestamp_ns, record.source_rows) for record in aggregate] == [
        ("cam0", 100, (2, 4)),
        ("cam0", 200, (1, 3)),
        ("cam1", 100, (1, 2)),
    ]
    assert cam0_diagnostics.duplicate_timestamps == tuple(sorted({
        record.timestamp_ns for record in cam0_diagnostics.duplicate_timestamp_records
    })) == (100, 200)
    assert cam1_diagnostics.duplicate_timestamps == tuple(sorted({
        record.timestamp_ns for record in cam1_diagnostics.duplicate_timestamp_records
    })) == (100,)
    assert result.integrity.duplicate_timestamps == tuple(sorted({
        record.timestamp_ns for record in aggregate
    })) == (100, 200)

    cam0_regressions = cam0_diagnostics.timestamp_regression_records
    imu_diagnostics = result.imu_diagnostics
    imu_regressions = imu_diagnostics.timestamp_regression_records
    assert [record.current_source_row for record in cam0_regressions] == [2, 4]
    assert [record.current_source_row for record in imu_regressions] == [2]
    assert cam0_diagnostics.non_monotonic_source_indices == tuple(sorted({
        record.current_source_row for record in cam0_regressions
    })) == (2, 4)
    assert imu_diagnostics.non_monotonic_source_indices == tuple(sorted({
        record.current_source_row for record in imu_regressions
    })) == (2,)
    assert result.integrity.non_monotonic_rows == tuple(sorted({
        record.current_source_row
        for record in result.integrity.timestamp_regression_records
    })) == (2, 4)
    assert [record.stream.stream_id for record in result.integrity.timestamp_regression_records] == [
        "cam0", "cam0", "imu0",
    ]
    assert all(
        record.stream.sequence.dataset.dataset_namespace == "euroc_mav"
        and record.stream.sequence.sequence_id == "deterministic_timestamp_groups"
        for record in aggregate
    )
    assert len([
        record for record in aggregate
        if record.timestamp_ns == 100
    ]) == 2
    assert [record.stream.stream_id for record in result.integrity.timestamp_regression_records if record.current_source_row == 2] == [
        "cam0", "imu0",
    ]


def test_invalid_and_missing_timestamps_are_excluded_from_numeric_groups(tmp_path):
    members = valid_members()
    members["mav0/cam0/data.csv"] = (
        "#timestamp [ns],filename\n"
        "100,100.png\n"
        "bad,bad.png\n"
        ",missing.png\n"
        "100,duplicate.png\n"
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "invalid_timestamp_groups.zip", members)).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert diagnostics.invalid_timestamp_rows == (2, 3)
    assert [(record.timestamp_ns, record.source_rows) for record in diagnostics.duplicate_timestamp_records] == [
        (100, (1, 4)),
    ]
    assert diagnostics.timestamp_regression_records == ()
