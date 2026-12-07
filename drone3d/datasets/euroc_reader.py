from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping, Optional

import numpy as np

from ..geometry.transforms import validate_homogeneous_transform
from .contracts import (
    CalibrationComponentEvidence,
    CalibrationPresenceStatus,
    DatasetIdentity,
    DuplicateTimestampDiagnostic,
    ExactTimestampMetadata,
    RecordIdentity,
    SequenceIdentity,
    SourceDocumentOutcome,
    StreamIdentity,
    TimestampEpoch,
    TimestampEpochStatus,
    TimestampParseStatus,
    TimestampSynchronizationStatus,
    TimestampUnit,
    TimestampRegressionDiagnostic,
    YamlParseOutcome,
)
from .euroc_types import (
    asl_quaternion_to_saru_wxyz,
    EuRoCCameraCalibration,
    EuRoCCameraFrame,
    EuRoCCalibrationParseOutcome,
    EuRoCCalibrationParseSource,
    EuRoCCalibrationSourceValue,
    EuRoCCalibrationValueKind,
    EuRoCIMUCalibration,
    EuRoCIMUSample,
    EuRoCAmbiguousStereoGroup,
    EuRoCDuplicateImageRecord,
    EuRoCImageRecord,
    EuRoCIntegrityDiagnostics,
    EuRoCMissingCameraCSV,
    EuRoCOrphanImageRecord,
    EuRoCSensorExtrinsic,
    EuRoCSequenceMetadata,
    EuRoCSourceRow,
    EuRoCSourcePose,
    EuRoCStereoFrameIssue,
    EuRoCStereoSync,
    EuRoCStereoSyncResult,
    EuRoCTimestampMetadata,
    SUPPORTED_CAMERA_DISTORTION_MODELS,
    _normalize_yaml_calibration_value,
    _camera_component_evidence,
    _imu_component_evidence,
)
from .yaml_source import YamlParseResult, YamlParserConfig, parse_yaml_document, read_zip_member_document


class EuRoCCalibrationLoadError(ValueError):
    """Calibration load failure retaining source-field parse evidence."""

    def __init__(
        self,
        message: str,
        *,
        source_member: str,
        source_values: Mapping[str, EuRoCCalibrationSourceValue],
        component_evidence: Optional[Mapping[str, CalibrationComponentEvidence]] = None,
        yaml_result: Optional[YamlParseResult] = None,
    ) -> None:
        super().__init__(message)
        self.source_member = source_member
        self.source_values = MappingProxyType(dict(source_values))
        self.component_evidence = MappingProxyType(dict(component_evidence or {}))
        self.yaml_result = yaml_result


@dataclass(frozen=True)
class _EuRoCSensorYamlRead:
    source_values: dict[str, EuRoCCalibrationSourceValue]
    yaml_result: YamlParseResult


def _raw_calibration_field_text(
    text: str,
    key: str,
    root_indent: str,
    location: SourceLocation,
) -> Optional[str]:
    tag_prefix = r"(?:(?:!![^\s]+|![^\s]+)\s+)?"
    key_pattern = rf"{tag_prefix}(?:{re.escape(key)}|['\"]{re.escape(key)}['\"]):"
    match = re.search(rf"(?m)^{re.escape(root_indent)}{key_pattern}", text)
    if match is None or location.end_offset < match.end():
        return None
    raw_text = text[match.end():location.end_offset]
    if raw_text or location.start_offset != location.end_offset:
        return raw_text
    line_end = text.find("\n", location.start_offset)
    if line_end < 0:
        line_end = len(text)
    same_line_value = text[match.end():line_end].split("#", 1)[0]
    return same_line_value if not same_line_value.strip() else raw_text


@dataclass(frozen=True)
class EuRoCStreamDiagnostics:
    """Per-stream data-row counts and source-qualified integrity details.

    Structured duplicate and regression records are canonical. The legacy
    ``duplicate_timestamps`` and ``non_monotonic_source_indices`` fields are
    reader-generated projections from those records. They remain constructor
    fields for compatibility; manually supplied values are not reconciled.
    External consumer compatibility has not been established, so the legacy
    fields should not drive scientific reporting or authoritative evaluation.

    ``invalid_rows`` counts unique rows with an invalid timestamp or malformed
    record. Missing image files are counted separately and are not invalid rows.
    ``missing_image_members`` counts missing CSV references, including repeated
    references; ``orphan_image_members`` counts unique unreferenced ZIP members.
    """

    csv_rows: int
    valid_rows: int
    invalid_rows: int
    csv_present: bool = True
    missing_image_members: int = 0
    orphan_image_members: int = 0
    duplicate_timestamps: tuple[int, ...] = ()
    non_monotonic_source_indices: tuple[int, ...] = ()
    malformed_rows: tuple[int, ...] = ()
    invalid_timestamp_rows: tuple[int, ...] = ()
    filename_mismatch_rows: tuple[int, ...] = ()
    first_valid_timestamp_ns: Optional[int] = None
    last_valid_timestamp_ns: Optional[int] = None
    missing_image_records: tuple[EuRoCImageRecord, ...] = ()
    duplicate_image_records: tuple[EuRoCDuplicateImageRecord, ...] = ()
    orphan_image_records: tuple[EuRoCOrphanImageRecord, ...] = ()
    stream_identity: Optional[StreamIdentity] = None
    duplicate_timestamp_records: tuple[DuplicateTimestampDiagnostic, ...] = ()
    timestamp_regression_records: tuple[TimestampRegressionDiagnostic, ...] = ()


@dataclass
class _TimestampDiagnosticAccumulator:
    stream_identity: StreamIdentity
    timestamp_rows: dict[int, list[int]] = field(default_factory=dict)
    regression_records: list[TimestampRegressionDiagnostic] = field(default_factory=list)
    valid_timestamps: list[int] = field(default_factory=list)
    previous_valid_timestamp: Optional[int] = None
    previous_valid_source_row: Optional[int] = None

    def observe(self, timestamp: EuRoCTimestampMetadata, source_row: int) -> None:
        value = timestamp.parsed_ns
        if value is None:
            return

        rows = self.timestamp_rows.setdefault(value, [])
        rows.append(source_row)
        if self.previous_valid_timestamp is not None and value < self.previous_valid_timestamp:
            self.regression_records.append(TimestampRegressionDiagnostic(
                stream=self.stream_identity,
                previous_source_row=self.previous_valid_source_row,
                previous_timestamp_ns=self.previous_valid_timestamp,
                current_source_row=source_row,
                current_timestamp_ns=value,
            ))
        self.previous_valid_timestamp = value
        self.previous_valid_source_row = source_row
        self.valid_timestamps.append(value)

    def duplicate_records(self) -> tuple[DuplicateTimestampDiagnostic, ...]:
        return tuple(
            DuplicateTimestampDiagnostic(
                stream=self.stream_identity,
                timestamp_ns=value,
                source_rows=tuple(self.timestamp_rows[value]),
            )
            for value, rows in sorted(self.timestamp_rows.items())
            if len(rows) > 1
        )


@dataclass(frozen=True)
class EuRoCReaderResult:
    """Reader output; ``ground_truth`` contains source-frame ``EuRoCSourcePose`` records.

    These records preserve ``state_groundtruth_estimate0`` values in symbolic
    frames R and S. S's physical identity and its relationship to B are unresolved;
    the records are not body poses and imply no body or camera pose.
    """

    sequence: EuRoCSequenceMetadata
    camera_frames: dict[str, tuple[EuRoCCameraFrame, ...]]
    imu_samples: tuple[EuRoCIMUSample, ...]
    ground_truth: tuple[EuRoCSourcePose, ...]
    calibrations: dict[str, EuRoCCameraCalibration]
    imu_calibration: Optional[EuRoCIMUCalibration]
    camera_diagnostics: dict[str, EuRoCStreamDiagnostics]
    imu_diagnostics: EuRoCStreamDiagnostics
    ground_truth_diagnostics: EuRoCStreamDiagnostics
    integrity: EuRoCIntegrityDiagnostics
    stereo_sync: EuRoCStereoSyncResult = EuRoCStereoSyncResult()
    calibration_yaml_results: Mapping[str, YamlParseResult] = field(default_factory=dict)


class EuRoCZipReader:
    """Read EuRoC ZIP metadata and individual image members without extraction."""

    def __init__(
        self,
        archive_path: Path | str,
        *,
        yaml_config: YamlParserConfig = YamlParserConfig(),
    ) -> None:
        self.archive_path = Path(archive_path)
        if not isinstance(yaml_config, YamlParserConfig):
            raise ValueError("yaml_config must be a YamlParserConfig.")
        self.yaml_config = yaml_config
        if not self.archive_path.is_file():
            raise FileNotFoundError(f"EuRoC ZIP archive not found: {self.archive_path}")
        if self.archive_path.suffix.lower() != ".zip":
            raise ValueError("EuRoC reader requires a .zip archive.")

    def load_sequence(self, name: Optional[str] = None, group: Optional[str] = None) -> EuRoCReaderResult:
        sequence_name = name or self.archive_path.stem
        sequence_group = group or (
            self.archive_path.parent.parent.name
            if self.archive_path.parent.name
            else "unknown"
        )
        dataset_identity = DatasetIdentity(
            dataset_namespace="euroc_mav",
            dataset_revision=None,
        )
        sequence_identity = SequenceIdentity(
            dataset=dataset_identity,
            sequence_id=sequence_name,
            source_sequence_name=self.archive_path.stem,
        )
        sequence = EuRoCSequenceMetadata(
            name=sequence_name,
            group=sequence_group,
            archive_path=self.archive_path,
            archive_format="zip",
            dataset_identity=dataset_identity,
            sequence_identity=sequence_identity,
        )

        calibrations, calibration_yaml_results = self._load_calibrations()
        camera_frames: dict[str, tuple[EuRoCCameraFrame, ...]] = {}
        camera_diagnostics: dict[str, EuRoCStreamDiagnostics] = {}

        for camera_name in ("cam0", "cam1"):
            camera_stream = StreamIdentity(
                sequence=sequence_identity,
                stream_id=camera_name,
                source_stream_name=camera_name,
            )
            frames, diagnostics = self._load_camera_stream(
                camera_name,
                calibrations[camera_name],
                sequence_identity,
            )
            camera_frames[camera_name] = frames
            camera_diagnostics[camera_name] = diagnostics

        imu_samples, imu_diagnostics = self._load_imu_stream(sequence_identity)
        ground_truth, gt_diagnostics = self._load_ground_truth(sequence_identity)
        imu_calibration, imu_yaml_result = self._load_imu_calibration(calibrations)
        calibration_yaml_results["mav0/imu0/sensor.yaml"] = imu_yaml_result

        stream_diagnostics = tuple(camera_diagnostics.items()) + (
            ("imu0", imu_diagnostics),
            ("state_groundtruth_estimate0", gt_diagnostics),
        )
        invalid_timestamp_rows = tuple(sorted({
            EuRoCSourceRow(stream_name, row)
            for stream_name, diagnostics in stream_diagnostics
            for row in diagnostics.invalid_timestamp_rows
        }, key=lambda row: (row.stream_name, row.source_row)))
        malformed_values = tuple(sorted({
            EuRoCSourceRow(stream_name, row)
            for stream_name, diagnostics in stream_diagnostics
            for row in diagnostics.malformed_rows
        }, key=lambda row: (row.stream_name, row.source_row)))
        invalid_rows = tuple(sorted(
            set(invalid_timestamp_rows) | set(malformed_values),
            key=lambda row: (row.stream_name, row.source_row),
        ))

        missing_images = tuple(sorted(
            (
                record
                for diagnostics in camera_diagnostics.values()
                for record in diagnostics.missing_image_records
            ),
            key=lambda record: (record.camera_name, record.source_row),
        ))
        duplicate_image_records = tuple(sorted(
            (
                record
                for diagnostics in camera_diagnostics.values()
                for record in diagnostics.duplicate_image_records
            ),
            key=lambda record: (record.camera_name, record.archive_member),
        ))
        orphan_image_records = tuple(sorted(
            (
                record
                for diagnostics in camera_diagnostics.values()
                for record in diagnostics.orphan_image_records
            ),
            key=lambda record: (record.camera_name, record.archive_member),
        ))
        missing_camera_csvs = tuple(
            EuRoCMissingCameraCSV(camera_name, f"mav0/{camera_name}/data.csv")
            for camera_name, diagnostics in camera_diagnostics.items()
            if not diagnostics.csv_present
        )

        stereo_sync = self._synchronize_stereo(camera_frames["cam0"], camera_frames["cam1"])

        duplicate_timestamp_records = tuple(sorted(
            (
                record
                for diagnostics in (
                    *camera_diagnostics.values(),
                    imu_diagnostics,
                    gt_diagnostics,
                )
                for record in diagnostics.duplicate_timestamp_records
            ),
            key=lambda record: (
                record.stream.stream_id,
                record.timestamp_ns,
                record.source_rows,
            ),
        ))
        timestamp_regression_records = tuple(sorted(
            (
                record
                for diagnostics in (
                    *camera_diagnostics.values(),
                    imu_diagnostics,
                    gt_diagnostics,
                )
                for record in diagnostics.timestamp_regression_records
            ),
            key=lambda record: (
                record.stream.stream_id,
                record.current_source_row,
                record.previous_source_row,
            ),
        ))
        duplicate_timestamps = tuple(sorted({
            record.timestamp_ns for record in duplicate_timestamp_records
        }))
        non_monotonic_rows = tuple(sorted({
            record.current_source_row for record in timestamp_regression_records
        }))

        integrity = EuRoCIntegrityDiagnostics(
            duplicate_timestamps=duplicate_timestamps,
            non_monotonic_rows=non_monotonic_rows,
            invalid_rows=invalid_rows,
            missing_images=missing_images,
            unmatched_stereo=stereo_sync.unmatched_records,
            malformed_values=malformed_values,
            invalid_timestamp_rows=invalid_timestamp_rows,
            missing_camera_csvs=missing_camera_csvs,
            duplicate_image_records=duplicate_image_records,
            orphan_image_records=orphan_image_records,
            duplicate_timestamp_records=duplicate_timestamp_records,
            timestamp_regression_records=timestamp_regression_records,
        )

        return EuRoCReaderResult(
            sequence=sequence,
            camera_frames=camera_frames,
            imu_samples=imu_samples,
            ground_truth=ground_truth,
            calibrations=calibrations,
            imu_calibration=imu_calibration,
            camera_diagnostics=camera_diagnostics,
            imu_diagnostics=imu_diagnostics,
            ground_truth_diagnostics=gt_diagnostics,
            stereo_sync=stereo_sync,
            integrity=integrity,
            calibration_yaml_results=MappingProxyType(calibration_yaml_results),
        )

    @staticmethod
    def _synchronize_stereo(
        cam0_frames: tuple[EuRoCCameraFrame, ...],
        cam1_frames: tuple[EuRoCCameraFrame, ...],
    ) -> EuRoCStereoSyncResult:
        timestamp_groups: dict[str, dict[int, list[EuRoCCameraFrame]]] = {
            "cam0": {},
            "cam1": {},
        }
        invalid_timestamp_cam0: list[EuRoCStereoFrameIssue] = []
        invalid_timestamp_cam1: list[EuRoCStereoFrameIssue] = []

        for camera_name, frames, invalid_records in (
            ("cam0", cam0_frames, invalid_timestamp_cam0),
            ("cam1", cam1_frames, invalid_timestamp_cam1),
        ):
            for frame in frames:
                timestamp = frame.timestamp
                if timestamp.parse_status != "VALID" or timestamp.parsed_ns is None:
                    invalid_records.append(EuRoCStereoFrameIssue(frame, "INVALID_TIMESTAMP"))
                    continue
                timestamp_groups[camera_name].setdefault(timestamp.parsed_ns, []).append(frame)

        matched_pairs: list[EuRoCStereoSync] = []
        unmatched_cam0: list[EuRoCStereoFrameIssue] = []
        unmatched_cam1: list[EuRoCStereoFrameIssue] = []
        ambiguous_groups: list[EuRoCAmbiguousStereoGroup] = []

        timestamps = sorted(set(timestamp_groups["cam0"]) | set(timestamp_groups["cam1"]))
        for timestamp_ns in timestamps:
            cam0_group = tuple(timestamp_groups["cam0"].get(timestamp_ns, ()))
            cam1_group = tuple(timestamp_groups["cam1"].get(timestamp_ns, ()))

            if len(cam0_group) > 1 or len(cam1_group) > 1:
                ambiguous_groups.append(
                    EuRoCAmbiguousStereoGroup(timestamp_ns, cam0_group, cam1_group)
                )
            elif len(cam0_group) == 1 and len(cam1_group) == 1:
                cam0_frame = cam0_group[0]
                cam1_frame = cam1_group[0]
                matched_pairs.append(EuRoCStereoSync(
                    cam0_source_index=cam0_frame.source_index,
                    cam1_source_index=cam1_frame.source_index,
                    cam0_timestamp_ns=timestamp_ns,
                    cam1_timestamp_ns=timestamp_ns,
                    residual_ns=0,
                    status="EXACT_MATCH",
                    cam0_frame=cam0_frame,
                    cam1_frame=cam1_frame,
                ))
            elif cam0_group:
                unmatched_cam0.append(
                    EuRoCStereoFrameIssue(cam0_group[0], "NO_EXACT_TIMESTAMP_MATCH")
                )
            elif cam1_group:
                unmatched_cam1.append(
                    EuRoCStereoFrameIssue(cam1_group[0], "NO_EXACT_TIMESTAMP_MATCH")
                )

        return EuRoCStereoSyncResult(
            matched_pairs=tuple(matched_pairs),
            unmatched_cam0=tuple(unmatched_cam0),
            unmatched_cam1=tuple(unmatched_cam1),
            ambiguous_timestamp_groups=tuple(ambiguous_groups),
            invalid_timestamp_cam0=tuple(invalid_timestamp_cam0),
            invalid_timestamp_cam1=tuple(invalid_timestamp_cam1),
        )

    def load_image_bytes(self, member: str) -> bytes:
        if not member:
            raise ValueError("archive member must not be empty.")
        with zipfile.ZipFile(self.archive_path, "r") as archive:
            try:
                with archive.open(member, "r") as source:
                    return source.read()
            except KeyError as exc:
                raise FileNotFoundError(f"ZIP image member not found: {member}") from exc

    def load_image_frame(self, frame: EuRoCCameraFrame) -> bytes:
        return self.load_image_bytes(frame.archive_member)

    def _read_csv(self, member: str) -> list[list[str]]:
        with zipfile.ZipFile(self.archive_path, "r") as archive:
            try:
                with archive.open(member, "r") as source:
                    text = io.TextIOWrapper(source, encoding="utf-8", newline="")
                    return list(csv.reader(text))
            except KeyError:
                return []

    def _zip_names(self) -> set[str]:
        with zipfile.ZipFile(self.archive_path, "r") as archive:
            return set(archive.namelist())

    def _parse_timestamp(
        self,
        raw_token: Optional[str],
        source_row: int,
        stream_identity: StreamIdentity,
        integrity_flags: tuple[str, ...] = (),
        source_identifier: Optional[str] = None,
    ) -> EuRoCTimestampMetadata:
        euorc_raw = "" if raw_token is None else raw_token
        normalized = "" if raw_token is None else raw_token.strip()
        record_identity = RecordIdentity(
            stream=stream_identity,
            source_row=source_row,
            source_identifier=source_identifier,
        )

        if not normalized:
            euorc_status = "MISSING"
            generic_status = TimestampParseStatus.MISSING
            parsed = None
            reason = "Missing timestamp field"
            exact_raw = raw_token
        else:
            try:
                parsed = int(normalized)
            except (TypeError, ValueError):
                euorc_status = "INVALID_SYNTAX"
                generic_status = TimestampParseStatus.INVALID_SYNTAX
                parsed = None
                reason = "Timestamp is not an integer"
                exact_raw = euorc_raw
            else:
                if parsed < 0:
                    euorc_status = "INVALID_NEGATIVE"
                    generic_status = TimestampParseStatus.INVALID_NEGATIVE
                    parsed = None
                    reason = "Timestamp is negative"
                else:
                    euorc_status = "VALID"
                    generic_status = TimestampParseStatus.VALID
                    reason = None
                exact_raw = euorc_raw

        exact_timestamp = ExactTimestampMetadata(
            raw_token=exact_raw,
            value=parsed,
            unit=TimestampUnit.NANOSECOND,
            parse_status=generic_status,
            clock_domain_id=f"euRoC_mav:{stream_identity.stream_id}:numeric-clock",
            epoch=TimestampEpoch(status=TimestampEpochStatus.UNKNOWN),
            synchronization_status=TimestampSynchronizationStatus.UNKNOWN,
            synchronization_evidence=None,
            source_record=record_identity,
        )
        return EuRoCTimestampMetadata(
            euorc_raw,
            parsed,
            source_row,
            euorc_status,
            integrity_flags,
            reason,
            record_identity,
            exact_timestamp,
        )

    def _load_calibrations(
        self,
    ) -> tuple[dict[str, EuRoCCameraCalibration], dict[str, YamlParseResult]]:
        result: dict[str, EuRoCCameraCalibration] = {}
        yaml_results: dict[str, YamlParseResult] = {}
        for camera_name in ("cam0", "cam1"):
            source_member = f"mav0/{camera_name}/sensor.yaml"
            sensor_yaml = self._read_sensor_yaml(source_member)
            source_values = sensor_yaml.source_values
            yaml_result = sensor_yaml.yaml_result
            yaml_results[source_member] = yaml_result
            if (
                yaml_result.document.outcome
                in {SourceDocumentOutcome.MISSING, SourceDocumentOutcome.MALFORMED, SourceDocumentOutcome.TOO_LARGE}
                or yaml_result.outcome == YamlParseOutcome.INVALID
            ):
                reason = yaml_result.reason or yaml_result.document.reason or "Source YAML could not be parsed."
                raise EuRoCCalibrationLoadError(
                    f"EuRoC {camera_name} sensor document is unavailable: {reason}",
                    source_member=source_member,
                    source_values=source_values,
                    component_evidence=_camera_component_evidence(source_values),
                    yaml_result=yaml_result,
                )
            distortion_model_source = source_values["distortion_model"]
            if distortion_model_source.outcome == EuRoCCalibrationParseOutcome.INVALID:
                raise EuRoCCalibrationLoadError(
                    f"EuRoC {camera_name} distortion model is invalid: {distortion_model_source.reason}",
                    source_member=source_member,
                    source_values=source_values,
                    component_evidence=_camera_component_evidence(source_values),
                    yaml_result=yaml_result,
                )
            if (
                distortion_model_source.outcome == EuRoCCalibrationParseOutcome.PARSED
                and distortion_model_source.parsed_value not in SUPPORTED_CAMERA_DISTORTION_MODELS
            ):
                reason = f"Unsupported camera distortion model {distortion_model_source.parsed_value!r}."
                raise EuRoCCalibrationLoadError(
                    f"EuRoC {camera_name} calibration is invalid: {reason}",
                    source_member=source_member,
                    source_values=source_values,
                    component_evidence=_camera_component_evidence(
                        source_values,
                        structural_failure=("camera.distortion_model", reason),
                    ),
                    yaml_result=yaml_result,
                )
            distortion_model_defaulted = (
                distortion_model_source.outcome == EuRoCCalibrationParseOutcome.MISSING
            )
            distortion_model = (
                "radial-tangential"
                if distortion_model_defaulted
                else str(distortion_model_source.parsed_value)
            )
            intrinsics = source_values["intrinsics"].parsed_value
            distortion = source_values["distortion_coefficients"].parsed_value
            resolution = source_values["resolution"].parsed_value
            matrix_values = source_values["T_BS"].parsed_value

            status = "AVAILABLE"
            reason = None
            intrinsics_array = None
            distortion_array = None
            extrinsic_array = None

            if intrinsics is None:
                status = "INVALID" if status == "AVAILABLE" else status
                reason = source_values["intrinsics"].reason or "Camera intrinsics must contain fu, fv, cu, cv."
            else:
                fu, fv, cu, cv = (float(value) for value in intrinsics)
                intrinsics_array = np.array([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]], dtype=np.float64)

            if distortion is None:
                status = "INVALID"
                reason = reason or source_values["distortion_coefficients"].reason or "Radial-tangential distortion must contain four coefficients."
            else:
                distortion_array = np.asarray(distortion, dtype=np.float64)

            width = height = None
            if resolution is not None:
                width, height = int(resolution[0]), int(resolution[1])
            else:
                status = "INVALID"
                reason = reason or source_values["resolution"].reason or "Camera resolution is invalid."

            if matrix_values is not None:
                extrinsic_array = np.asarray(matrix_values, dtype=np.float64).reshape(4, 4)
            elif source_values["T_BS"].outcome == EuRoCCalibrationParseOutcome.INVALID and (
                "non-numeric" in (source_values["T_BS"].reason or "")
                or "non-finite" in (source_values["T_BS"].reason or "")
            ):
                raise EuRoCCalibrationLoadError(
                    f"EuRoC {camera_name} T_BS calibration is malformed: {source_values['T_BS'].reason}",
                    source_member=source_member,
                    source_values=source_values,
                    component_evidence=_camera_component_evidence(source_values),
                    yaml_result=yaml_result,
                )

            if status != "AVAILABLE" or intrinsics_array is None or distortion_array is None or width is None or height is None:
                raise EuRoCCalibrationLoadError(
                    f"EuRoC {camera_name} calibration is unavailable or invalid: {reason or 'missing required calibration fields'}",
                    source_member=source_member,
                    source_values=source_values,
                    component_evidence=_camera_component_evidence(source_values),
                    yaml_result=yaml_result,
                )
            else:
                try:
                    result[camera_name] = EuRoCCameraCalibration(
                        camera_name=camera_name,
                        original_intrinsics=intrinsics_array,
                        effective_intrinsics=None,
                        distortion_coefficients=distortion_array,
                        distortion_model=distortion_model,
                        original_width=width,
                        original_height=height,
                        effective_width=None,
                        effective_height=None,
                        extrinsic_body_from_camera=extrinsic_array,
                        source=source_member,
                        status="AVAILABLE",
                        reason=None,
                        source_values=source_values,
                        distortion_model_defaulted=distortion_model_defaulted,
                    )
                except ValueError as exc:
                    message = str(exc)
                    normalized_message = message.lower()
                    if "distortion_coefficients" in normalized_message:
                        failed_component = "camera.distortion_coefficients"
                    elif "original_width" in normalized_message or "original_height" in normalized_message:
                        failed_component = "camera.original_dimensions"
                    elif "extrinsic_body_from_camera" in normalized_message or "transform" in normalized_message:
                        failed_component = "camera.extrinsic"
                    elif "intrinsic" in normalized_message:
                        failed_component = "camera.intrinsics"
                    else:
                        failed_component = None
                    structural_failure = (
                        (failed_component, message)
                        if failed_component is not None
                        else None
                    )
                    raise EuRoCCalibrationLoadError(
                        f"EuRoC {camera_name} calibration failed structural validation: {exc}",
                        source_member=source_member,
                        source_values=source_values,
                        component_evidence=_camera_component_evidence(
                            source_values,
                            structural_failure=structural_failure,
                        ),
                        yaml_result=yaml_result,
                    ) from exc
        return result, yaml_results

    def _read_sensor_yaml(self, member: str) -> _EuRoCSensorYamlRead:
        """Load supported EuRoC fields through the bounded, policy-checked YAML parser."""
        with zipfile.ZipFile(self.archive_path, "r") as archive:
            document = read_zip_member_document(archive, member, config=self.yaml_config)
        yaml_result = parse_yaml_document(document, config=self.yaml_config)

        camera_specifications = {
            "intrinsics": (EuRoCCalibrationValueKind.FLOAT_ARRAY, 4),
            "distortion_model": (EuRoCCalibrationValueKind.STRING, None),
            "distortion_coefficients": (EuRoCCalibrationValueKind.FLOAT_ARRAY, 4),
            "resolution": (EuRoCCalibrationValueKind.INTEGER_ARRAY, 2),
            "T_BS": (EuRoCCalibrationValueKind.TRANSFORM_4X4, 16),
        }
        imu_specifications = {
            "rate_hz": (EuRoCCalibrationValueKind.FLOAT, None),
            "T_BS": (EuRoCCalibrationValueKind.TRANSFORM_4X4, 16),
            "gyroscope_noise_density": (EuRoCCalibrationValueKind.FLOAT, None),
            "gyroscope_random_walk": (EuRoCCalibrationValueKind.FLOAT, None),
            "accelerometer_noise_density": (EuRoCCalibrationValueKind.FLOAT, None),
            "accelerometer_random_walk": (EuRoCCalibrationValueKind.FLOAT, None),
        }
        specifications = imu_specifications if "mav0/imu0/" in member else camera_specifications

        if (
            document.outcome
            in {SourceDocumentOutcome.MISSING, SourceDocumentOutcome.MALFORMED, SourceDocumentOutcome.TOO_LARGE}
            or yaml_result.outcome == YamlParseOutcome.INVALID
        ):
            reason = yaml_result.reason or document.reason or "Source YAML could not be parsed."
            source_values = {
                key: EuRoCCalibrationSourceValue(
                    source_member=member,
                    source_key=key,
                    raw_text=None,
                    outcome=EuRoCCalibrationParseOutcome.NOT_ATTEMPTED,
                    value_kind=value_kind,
                    reason=reason,
                    expected_length=expected_length,
                    presence=CalibrationPresenceStatus.UNKNOWN,
                )
                for key, (value_kind, expected_length) in specifications.items()
            }
            return _EuRoCSensorYamlRead(source_values, yaml_result)

        text = document.decoded_text or ""
        parsed_document = yaml_result.value if yaml_result.outcome == YamlParseOutcome.PARSED else {}
        root_location = yaml_result.location_for(())
        source_lines = text.splitlines(keepends=True)
        root_line = (
            source_lines[root_location.start_line - 1]
            if root_location is not None and root_location.start_line <= len(source_lines)
            else ""
        )
        root_indent = root_line[:len(root_line) - len(root_line.lstrip(" \t"))]
        source_values: dict[str, EuRoCCalibrationSourceValue] = {}
        for key, (value_kind, expected_length) in specifications.items():
            if key not in parsed_document:
                source_values[key] = EuRoCCalibrationSourceValue.from_raw_text(
                    member,
                    key,
                    None,
                    value_kind,
                    expected_length,
                )
                continue

            location = yaml_result.location_for((key,))
            if location is None:
                raise ValueError(f"Parsed YAML field {key!r} has no source location.")
            field_raw_text = _raw_calibration_field_text(text, key, root_indent, location)
            if field_raw_text is None:
                raise ValueError(f"Could not extract raw source text for parsed YAML field {key!r}.")
            try:
                normalized = _normalize_yaml_calibration_value(
                    parsed_document[key],
                    value_kind,
                    expected_length,
                )
            except (TypeError, ValueError, OverflowError) as exc:
                source_value = EuRoCCalibrationSourceValue(
                    source_member=member,
                    source_key=key,
                    raw_text=field_raw_text,
                    outcome=EuRoCCalibrationParseOutcome.INVALID,
                    value_kind=value_kind,
                    reason=str(exc) or "Source value could not be parsed.",
                    expected_length=expected_length,
                    source_location=location,
                    parse_source=EuRoCCalibrationParseSource.YAML_PARSER,
                )
            else:
                source_value = EuRoCCalibrationSourceValue.from_parsed_value(
                    member,
                    key,
                    field_raw_text,
                    value_kind,
                    normalized,
                    expected_length,
                    source_location=location,
                )
            source_values[key] = source_value
        return _EuRoCSensorYamlRead(source_values, yaml_result)

    def _load_imu_calibration(
        self,
        calibrations: dict[str, EuRoCCameraCalibration],
    ) -> tuple[Optional[EuRoCIMUCalibration], YamlParseResult]:
        source_member = "mav0/imu0/sensor.yaml"
        sensor_yaml = self._read_sensor_yaml(source_member)
        source_values = sensor_yaml.source_values
        yaml_result = sensor_yaml.yaml_result
        if yaml_result.document.outcome == SourceDocumentOutcome.MISSING:
            return None, yaml_result
        if (
            yaml_result.document.outcome in {SourceDocumentOutcome.MALFORMED, SourceDocumentOutcome.TOO_LARGE}
            or yaml_result.outcome == YamlParseOutcome.INVALID
        ):
            reason = yaml_result.reason or yaml_result.document.reason or "Source YAML could not be parsed."
            raise EuRoCCalibrationLoadError(
                f"EuRoC IMU sensor document is unavailable: {reason}",
                source_member=source_member,
                source_values=source_values,
                component_evidence=_imu_component_evidence(source_values),
                yaml_result=yaml_result,
            )
        if all(value.outcome == EuRoCCalibrationParseOutcome.MISSING for value in source_values.values()):
            return None, yaml_result
        matrix_values = source_values["T_BS"].parsed_value
        extrinsic_array = None
        if matrix_values is not None:
            extrinsic_array = np.asarray(matrix_values, dtype=np.float64).reshape(4, 4)
        elif source_values["T_BS"].outcome == EuRoCCalibrationParseOutcome.INVALID and (
            "non-numeric" in (source_values["T_BS"].reason or "")
            or "non-finite" in (source_values["T_BS"].reason or "")
        ):
            raise EuRoCCalibrationLoadError(
                f"EuRoC IMU T_BS calibration is malformed: {source_values['T_BS'].reason}",
                source_member=source_member,
                source_values=source_values,
                component_evidence=_imu_component_evidence(source_values),
                yaml_result=yaml_result,
            )
        extrinsic_status = "AVAILABLE" if extrinsic_array is not None else "UNAVAILABLE"
        for key in (
            "rate_hz",
            "gyroscope_noise_density",
            "gyroscope_random_walk",
            "accelerometer_noise_density",
            "accelerometer_random_walk",
        ):
            value = source_values[key]
            if value.outcome == EuRoCCalibrationParseOutcome.INVALID and "not finite" in (value.reason or ""):
                raise EuRoCCalibrationLoadError(
                    f"EuRoC IMU calibration field {key} is invalid: {value.reason}",
                    source_member=source_member,
                    source_values=source_values,
                    component_evidence=_imu_component_evidence(source_values),
                    yaml_result=yaml_result,
                )

        gyro = {
            key: float(source_values[key].parsed_value)
            for key in ("gyroscope_noise_density", "gyroscope_random_walk")
            if source_values[key].outcome == EuRoCCalibrationParseOutcome.PARSED
        }
        accel = {
            key: float(source_values[key].parsed_value)
            for key in ("accelerometer_noise_density", "accelerometer_random_walk")
            if source_values[key].outcome == EuRoCCalibrationParseOutcome.PARSED
        }

        try:
            extrinsic = EuRoCSensorExtrinsic(
                source_frame="I",
                destination_frame="B",
                transform_destination_from_source=extrinsic_array,
                source=source_member,
                status=extrinsic_status,
                reason=None if extrinsic_array is not None else "IMU T_BS matrix is missing.",
            )
        except ValueError as exc:
            message = str(exc)
            raise EuRoCCalibrationLoadError(
                f"EuRoC IMU extrinsic failed structural validation: {exc}",
                source_member=source_member,
                source_values=source_values,
                component_evidence=_imu_component_evidence(
                    source_values,
                    structural_failure=("imu.extrinsic", message),
                ),
                yaml_result=yaml_result,
            ) from exc

        try:
            imu_calibration = EuRoCIMUCalibration(
                extrinsic_body_from_imu=extrinsic,
                nominal_frequency_hz=float(
                    source_values["rate_hz"].parsed_value
                    if source_values["rate_hz"].outcome == EuRoCCalibrationParseOutcome.PARSED
                    else 200.0
                ),
                gyroscope_noise_parameters=gyro or None,
                accelerometer_noise_parameters=accel or None,
                source=source_member,
                status="AVAILABLE" if extrinsic_status == "AVAILABLE" else "UNAVAILABLE",
                source_values=source_values,
            )
            return imu_calibration, yaml_result
        except ValueError as exc:
            message = str(exc)
            normalized_message = message.lower()
            if "nominal_frequency_hz" in normalized_message:
                failed_component = "imu.nominal_frequency"
            elif "gyroscope" in normalized_message:
                failed_component = (
                    "imu.gyroscope_noise_density"
                    if "density" in normalized_message
                    else "imu.gyroscope_random_walk"
                )
            elif "accelerometer" in normalized_message:
                failed_component = (
                    "imu.accelerometer_noise_density"
                    if "density" in normalized_message
                    else "imu.accelerometer_random_walk"
                )
            else:
                failed_component = None
            structural_failure = (
                (failed_component, message)
                if failed_component is not None
                else None
            )
            raise EuRoCCalibrationLoadError(
                f"EuRoC IMU calibration failed validation: {exc}",
                source_member=source_member,
                source_values=source_values,
                component_evidence=_imu_component_evidence(
                    source_values,
                    structural_failure=structural_failure,
                ),
                yaml_result=yaml_result,
            ) from exc

    def _load_camera_stream(
        self,
        camera_name: str,
        calibration: EuRoCCameraCalibration,
        sequence_identity: SequenceIdentity,
    ) -> tuple[tuple[EuRoCCameraFrame, ...], EuRoCStreamDiagnostics]:
        stream_identity = StreamIdentity(
            sequence=sequence_identity,
            stream_id=camera_name,
            source_stream_name=camera_name,
        )
        names = self._zip_names()
        csv_member = f"mav0/{camera_name}/data.csv"
        csv_present = csv_member in names
        rows = self._read_csv(csv_member)
        png_prefix = f"mav0/{camera_name}/data/"
        png_members = {name for name in names if name.startswith(png_prefix) and name.endswith(".png")}

        frames: list[EuRoCCameraFrame] = []
        malformed: list[int] = []
        invalid_timestamp_rows: list[int] = []
        filename_mismatches: list[int] = []
        missing_image_records: list[EuRoCImageRecord] = []
        timestamp_diagnostics = _TimestampDiagnosticAccumulator(stream_identity)

        csv_filename_set: set[str] = set()
        records_by_member: dict[str, list[EuRoCImageRecord]] = {}

        for source_row, row in enumerate(rows[1:] if rows else [], start=1):
            raw_token = row[0] if row else None
            filename = row[1].strip() if len(row) > 1 else None
            timestamp = self._parse_timestamp(
                raw_token,
                source_row,
                stream_identity,
                source_identifier=filename or None,
            )
            if timestamp.parsed_ns is None:
                invalid_timestamp_rows.append(source_row)
            else:
                timestamp_diagnostics.observe(timestamp, source_row)

            if len(row) != 2:
                malformed.append(source_row)
                continue

            filename = row[1].strip()
            if not filename:
                malformed.append(source_row)
                continue

            member = f"{png_prefix}{filename}"

            normalized_timestamp_token = (
                timestamp.exact_timestamp.normalized_token
                if timestamp.exact_timestamp is not None
                else timestamp.raw_token.strip()
            )
            if filename != f"{normalized_timestamp_token}.png":
                filename_mismatches.append(source_row)
            image_record = EuRoCImageRecord(
                camera_name=camera_name,
                source_row=source_row,
                raw_timestamp=raw_token,
                parsed_timestamp_ns=timestamp.parsed_ns,
                expected_archive_member=member,
                record_identity=timestamp.record_identity,
            )
            records_by_member.setdefault(member, []).append(image_record)
            if member not in png_members:
                missing_image_records.append(image_record)

            csv_filename_set.add(member)
            frames.append(EuRoCCameraFrame(
                camera_name=camera_name,
                source_index=source_row,
                timestamp=timestamp,
                archive_path=self.archive_path,
                archive_member=member,
                image_path=None,
                original_width=calibration.original_width,
                original_height=calibration.original_height,
                calibration=calibration,
            ))

        orphan_members = png_members - csv_filename_set
        duplicate_image_records = tuple(
            EuRoCDuplicateImageRecord(camera_name, member, tuple(records))
            for member, records in sorted(records_by_member.items())
            if len(records) > 1
        )
        orphan_image_records = tuple(
            EuRoCOrphanImageRecord(camera_name, member)
            for member in sorted(orphan_members)
        )
        duplicate_timestamp_records = timestamp_diagnostics.duplicate_records()
        duplicate_rows = tuple(sorted({
            record.timestamp_ns for record in duplicate_timestamp_records
        }))
        non_monotonic_source_indices = tuple(sorted({
            record.current_source_row for record in timestamp_diagnostics.regression_records
        }))
        first_valid = timestamp_diagnostics.valid_timestamps[0] if timestamp_diagnostics.valid_timestamps else None
        last_valid = timestamp_diagnostics.valid_timestamps[-1] if timestamp_diagnostics.valid_timestamps else None

        diagnostics = EuRoCStreamDiagnostics(
            csv_rows=len(rows) - 1 if rows else 0,
            valid_rows=sum(1 for frame in frames if frame.timestamp.parse_status == "VALID"),
            invalid_rows=len(set(invalid_timestamp_rows) | set(malformed)),
            csv_present=csv_present,
            missing_image_members=len(missing_image_records),
            orphan_image_members=len(orphan_members),
            duplicate_timestamps=duplicate_rows,
            non_monotonic_source_indices=non_monotonic_source_indices,
            malformed_rows=tuple(sorted(set(malformed))),
            invalid_timestamp_rows=tuple(sorted(set(invalid_timestamp_rows))),
            filename_mismatch_rows=tuple(filename_mismatches),
            first_valid_timestamp_ns=first_valid,
            last_valid_timestamp_ns=last_valid,
            missing_image_records=tuple(missing_image_records),
            duplicate_image_records=duplicate_image_records,
            orphan_image_records=orphan_image_records,
            stream_identity=stream_identity,
            duplicate_timestamp_records=duplicate_timestamp_records,
            timestamp_regression_records=tuple(timestamp_diagnostics.regression_records),
        )
        return tuple(frames), diagnostics

    def _load_imu_stream(self, sequence_identity: SequenceIdentity) -> tuple[tuple[EuRoCIMUSample, ...], EuRoCStreamDiagnostics]:
        stream_identity = StreamIdentity(
            sequence=sequence_identity,
            stream_id="imu0",
            source_stream_name="imu0",
        )
        rows = self._read_csv("mav0/imu0/data.csv")
        samples: list[EuRoCIMUSample] = []
        malformed: list[int] = []
        invalid_timestamp_rows: list[int] = []
        timestamp_diagnostics = _TimestampDiagnosticAccumulator(stream_identity)

        for source_row, row in enumerate(rows[1:] if rows else [], start=1):
            timestamp = self._parse_timestamp(
                row[0] if row else None,
                source_row,
                stream_identity,
            )
            if timestamp.parsed_ns is None:
                invalid_timestamp_rows.append(source_row)
            else:
                timestamp_diagnostics.observe(timestamp, source_row)

            if len(row) != 7:
                malformed.append(source_row)
                samples.append(EuRoCIMUSample(
                    timestamp=timestamp,
                    source_index=source_row,
                    angular_velocity_rad_s=None,
                    acceleration_m_s2=None,
                    status="INVALID",
                    reason=f"Expected 7 CSV fields, received {len(row)}.",
                ))
                continue

            omega = None
            accel = None
            status = "VALID"
            reason = None
            if timestamp.parsed_ns is None:
                status = "INVALID"
                reason = timestamp.reason
            try:
                values = [float(value) for value in row[1:]]
                if not all(np.isfinite(value) for value in values):
                    raise ValueError("non-finite IMU value")
                omega = np.asarray(values[:3], dtype=np.float64)
                accel = np.asarray(values[3:], dtype=np.float64)
            except (TypeError, ValueError):
                status = "INVALID"
                reason = reason or "Invalid IMU numeric value"
                malformed.append(source_row)

            samples.append(EuRoCIMUSample(
                timestamp=timestamp,
                source_index=source_row,
                angular_velocity_rad_s=omega,
                acceleration_m_s2=accel,
                status=status,
                reason=reason,
            ))

        duplicate_timestamp_records = timestamp_diagnostics.duplicate_records()
        duplicate_timestamps = tuple(sorted({
            record.timestamp_ns for record in duplicate_timestamp_records
        }))
        non_monotonic_source_indices = tuple(sorted({
            record.current_source_row for record in timestamp_diagnostics.regression_records
        }))
        diagnostics = EuRoCStreamDiagnostics(
            csv_rows=len(rows) - 1 if rows else 0,
            valid_rows=sum(sample.status == "VALID" for sample in samples),
            invalid_rows=len(set(malformed) | set(invalid_timestamp_rows)),
            duplicate_timestamps=duplicate_timestamps,
            non_monotonic_source_indices=non_monotonic_source_indices,
            malformed_rows=tuple(sorted(set(malformed))),
            invalid_timestamp_rows=tuple(sorted(set(invalid_timestamp_rows))),
            first_valid_timestamp_ns=timestamp_diagnostics.valid_timestamps[0] if timestamp_diagnostics.valid_timestamps else None,
            last_valid_timestamp_ns=timestamp_diagnostics.valid_timestamps[-1] if timestamp_diagnostics.valid_timestamps else None,
            stream_identity=stream_identity,
            duplicate_timestamp_records=duplicate_timestamp_records,
            timestamp_regression_records=tuple(timestamp_diagnostics.regression_records),
        )
        return tuple(samples), diagnostics

    def _load_ground_truth(self, sequence_identity: SequenceIdentity) -> tuple[tuple[EuRoCSourcePose, ...], EuRoCStreamDiagnostics]:
        stream_identity = StreamIdentity(
            sequence=sequence_identity,
            stream_id="state_groundtruth_estimate0",
            source_stream_name="state_groundtruth_estimate0",
        )
        rows = self._read_csv("mav0/state_groundtruth_estimate0/data.csv")
        poses: list[EuRoCSourcePose] = []
        malformed: list[int] = []
        invalid_timestamp_rows: list[int] = []
        timestamp_diagnostics = _TimestampDiagnosticAccumulator(stream_identity)

        for source_row, row in enumerate(rows[1:] if rows else [], start=1):
            timestamp = self._parse_timestamp(
                row[0] if row else None,
                source_row,
                stream_identity,
            )
            if timestamp.parsed_ns is None:
                invalid_timestamp_rows.append(source_row)
            else:
                timestamp_diagnostics.observe(timestamp, source_row)

            if len(row) != 17:
                malformed.append(source_row)
                poses.append(EuRoCSourcePose(
                    timestamp=timestamp,
                    source_index=source_row,
                    source_stream="state_groundtruth_estimate0",
                    reference_frame="R",
                    source_frame="S",
                    position_source_in_reference_m=None,
                    raw_quaternion_source_to_reference_asl_wxyz=None,
                    quaternion_source_to_reference_saru_wxyz=None,
                    status="INVALID",
                    reason=f"Expected 17 CSV fields, received {len(row)}.",
                ))
                continue
            status = "VALID"
            reason = None
            position = None
            raw_quaternion = None
            converted_quaternion = None
            if timestamp.parsed_ns is None:
                status = "INVALID"
                reason = timestamp.reason
            numeric_values: list[float] = []
            try:
                numeric_values = [float(value) for value in row[1:]]
            except (TypeError, ValueError):
                status = "INVALID"
                reason = reason or "Invalid ground-truth numeric value"
                malformed.append(source_row)

            if len(numeric_values) == 16:
                position_values = np.asarray(numeric_values[:3], dtype=np.float64)
                quaternion_values = np.asarray(numeric_values[3:7], dtype=np.float64)
                if np.all(np.isfinite(position_values)):
                    position = position_values
                else:
                    status = "INVALID"
                    reason = reason or "Non-finite ground-truth position"
                    malformed.append(source_row)

                if np.all(np.isfinite(quaternion_values)):
                    raw_quaternion = quaternion_values
                    if float(np.linalg.norm(raw_quaternion)) > 1e-12:
                        converted_quaternion = asl_quaternion_to_saru_wxyz(raw_quaternion)
                    else:
                        status = "INVALID"
                        reason = reason or "Zero-norm ground-truth quaternion"
                        malformed.append(source_row)
                else:
                    status = "INVALID"
                    reason = reason or "Non-finite ground-truth quaternion"
                    malformed.append(source_row)

                if not np.all(np.isfinite(numeric_values)):
                    status = "INVALID"
                    reason = reason or "Non-finite ground-truth value"
                    malformed.append(source_row)

            poses.append(EuRoCSourcePose(
                timestamp=timestamp,
                source_index=source_row,
                source_stream="state_groundtruth_estimate0",
                reference_frame="R",
                source_frame="S",
                position_source_in_reference_m=position,
                raw_quaternion_source_to_reference_asl_wxyz=raw_quaternion,
                quaternion_source_to_reference_saru_wxyz=converted_quaternion,
                status=status,
                reason=reason,
            ))

        duplicate_timestamp_records = timestamp_diagnostics.duplicate_records()
        duplicate_timestamps = tuple(sorted({
            record.timestamp_ns for record in duplicate_timestamp_records
        }))
        non_monotonic_source_indices = tuple(sorted({
            record.current_source_row for record in timestamp_diagnostics.regression_records
        }))
        diagnostics = EuRoCStreamDiagnostics(
            csv_rows=len(rows) - 1 if rows else 0,
            valid_rows=sum(pose.status == "VALID" for pose in poses),
            invalid_rows=len(set(malformed) | set(invalid_timestamp_rows)),
            duplicate_timestamps=duplicate_timestamps,
            non_monotonic_source_indices=non_monotonic_source_indices,
            malformed_rows=tuple(sorted(set(malformed))),
            invalid_timestamp_rows=tuple(sorted(set(invalid_timestamp_rows))),
            first_valid_timestamp_ns=timestamp_diagnostics.valid_timestamps[0] if timestamp_diagnostics.valid_timestamps else None,
            last_valid_timestamp_ns=timestamp_diagnostics.valid_timestamps[-1] if timestamp_diagnostics.valid_timestamps else None,
            stream_identity=stream_identity,
            duplicate_timestamp_records=duplicate_timestamp_records,
            timestamp_regression_records=tuple(timestamp_diagnostics.regression_records),
        )
        return tuple(poses), diagnostics
