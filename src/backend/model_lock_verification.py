from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict


REQUIRED_VERIFICATION_KEYS = (
    "model_file",
    "feature_list_file",
    "metadata_file",
    "threshold_config_file",
    "calibration_config_file",
    "sigmoid_calibrator_file",
)

DISPLAY_NAMES = {
    "model_file": "CatBoost model",
    "feature_list_file": "feature list",
    "metadata_file": "model metadata",
    "threshold_config_file": "threshold configuration",
    "calibration_config_file": "calibration configuration",
    "sigmoid_calibrator_file": "sigmoid calibrator",
}


class ModelLockVerificationError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_locked_artifacts(lock: Dict[str, Any], project_root: Path) -> Dict[str, Any]:
    verification = lock.get("verification")
    if not isinstance(verification, dict):
        raise ModelLockVerificationError("Model-lock verification metadata is missing.")

    verified = []
    for key in REQUIRED_VERIFICATION_KEYS:
        record = verification.get(key)
        display_name = DISPLAY_NAMES[key]
        if not isinstance(record, dict):
            raise ModelLockVerificationError(
                f"Model-lock verification metadata is incomplete for the {display_name}."
            )

        relative_path = record.get("path")
        expected_hash = record.get("sha256")
        expected_size = record.get("size_bytes")
        if not relative_path or not expected_hash:
            raise ModelLockVerificationError(
                f"Model-lock verification metadata is incomplete for the {display_name}."
            )

        artifact_path = project_root / relative_path
        if not artifact_path.is_file():
            raise ModelLockVerificationError(f"Required locked artefact is missing: {display_name}.")

        if expected_size is not None and artifact_path.stat().st_size != int(expected_size):
            raise ModelLockVerificationError(f"Locked artefact size verification failed: {display_name}.")

        if sha256_file(artifact_path) != expected_hash:
            raise ModelLockVerificationError(f"Locked artefact hash verification failed: {display_name}.")

        verified.append(key)

    active_sources = set(lock.get("active_backend_sources_only", []))
    verified_paths = {verification[key]["path"] for key in REQUIRED_VERIFICATION_KEYS}
    if active_sources != verified_paths:
        raise ModelLockVerificationError(
            "Model-lock active backend sources do not match the verified artefact set."
        )

    if lock.get("lock_status") != "locked_for_frontend_backend_integration":
        raise ModelLockVerificationError("Model-lock status is not approved for backend integration.")

    return {
        "verified": True,
        "verified_artifact_count": len(verified),
        "verified_artifacts": verified,
    }
