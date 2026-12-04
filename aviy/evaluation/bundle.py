"""Cross-bind the Phase 30 Batch 8 evaluation contract artifacts.

This module composes existing pure validators. It does not authenticate external
reviewers, verify rights, execute benchmarks, load models, or grant authorization.
"""

from __future__ import annotations

import hashlib
from typing import Any

from aviy.evaluation.admission import validate_measurement_admission
from aviy.evaluation.measurement_report import validate_measurement_report
from aviy.evaluation.review_contracts import (
    validate_adjudication,
    validate_review_protocol,
    validate_review_record,
    validate_rubric,
)
from aviy.evaluation.suite_manifest import validate_suite_manifest
from aviy.evaluation.task_blueprint import (
    canonical_json,
    validate_task_blueprint_collection,
)

EVALUATION_BUNDLE_FORMAT = "aviy-evaluation-suite-bundle-v1"
EVALUATION_BUNDLE_VERSION = 1
_REQUIRED_FIELDS = frozenset(
    {
        "format",
        "version",
        "suite_manifest",
        "task_blueprints",
        "rubrics",
        "review_protocol_bindings",
        "review_protocols",
        "review_records",
        "adjudications",
        "measurement_report",
        "admission",
        "bundle_sha256",
    }
)
_SHA256_LENGTH = 64


def compute_evaluation_bundle_sha256(bundle: dict[str, Any]) -> str:
    """Fingerprint the complete bundle, excluding its own fingerprint field."""
    if not isinstance(bundle, dict):
        raise TypeError("Evaluation bundle must be an object")
    payload = {key: value for key, value in bundle.items() if key != "bundle_sha256"}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _require_list(value: object, field: str, *, allow_empty: bool = True) -> list[Any]:
    if not isinstance(value, list) or (not allow_empty and not value):
        qualifier = "possibly empty " if allow_empty else "non-empty "
        raise ValueError(f"{field} must be a {qualifier}list")
    return value


def _validate_rubric_bindings(
    manifest: dict[str, Any],
    blueprints: list[dict[str, Any]],
    rubrics: list[dict[str, Any]],
    protocol_bindings: list[dict[str, Any]],
    protocols: list[dict[str, Any]],
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    blueprint_map = {
        (item["task_id"], item["revision"]): item for item in blueprints
    }
    rubric_map: dict[tuple[str, int], dict[str, Any]] = {}
    rubric_ids: set[tuple[str, int]] = set()
    for rubric in rubrics:
        validate_rubric(rubric)
        key = (rubric["rubric_id"], rubric["revision"])
        if key in rubric_ids:
            raise ValueError("Duplicate rubric identity/revision in evaluation bundle")
        rubric_ids.add(key)
        rubric_map[key] = rubric

    protocol_map: dict[tuple[str, int], dict[str, Any]] = {}
    protocol_ids: set[tuple[str, int]] = set()
    for protocol in protocols:
        validate_review_protocol(protocol)
        key = (protocol["protocol_id"], protocol["revision"])
        if key in protocol_ids:
            raise ValueError("Duplicate review protocol identity/revision in evaluation bundle")
        protocol_ids.add(key)
        protocol_map[key] = protocol

    bindings_by_task: dict[tuple[str, int], dict[str, Any]] = {}
    for index, raw in enumerate(protocol_bindings):
        if not isinstance(raw, dict) or set(raw) != {
            "task_id", "task_revision", "protocol_id", "protocol_revision",
            "protocol_sha256",
        }:
            raise ValueError(f"review_protocol_bindings[{index}] schema is invalid")
        task_key = (raw["task_id"], raw["task_revision"])
        if task_key not in blueprint_map or task_key in bindings_by_task:
            raise ValueError("Review protocol binding has an absent or duplicate task")
        protocol_key = (raw["protocol_id"], raw["protocol_revision"])
        protocol = protocol_map.get(protocol_key)
        if protocol is None:
            raise ValueError("Review protocol binding references an absent protocol")
        if raw["protocol_sha256"] != protocol["protocol_sha256"]:
            raise ValueError("Review protocol binding fingerprint mismatch")
        bindings_by_task[task_key] = raw

    manifest_contracts = {
        (item["task_id"], item["task_revision"]): item
        for item in manifest["measurement_contracts"]
    }
    human_task_keys: set[tuple[str, int]] = set()
    referenced_rubric_keys: set[tuple[str, int]] = set()
    for task_key, blueprint in blueprint_map.items():
        scoring = blueprint["scoring_contract"]
        if scoring["kind"] != "human_rubric":
            continue
        human_task_keys.add(task_key)
        candidates = [
            (key, value) for key, value in rubric_map.items()
            if key[0] == scoring["rubric_ref"]
        ]
        if len(candidates) != 1:
            raise ValueError(
                "Human-rubric task must resolve to exactly one supplied rubric revision"
            )
        rubric_key, rubric = candidates[0]
        referenced_rubric_keys.add(rubric_key)
        if rubric["status"] != "eligible_for_external_review":
            raise ValueError("Human rubric must be eligible_for_external_review")
        contract = manifest_contracts[task_key]
        if (
            contract["contract_id"] != rubric["rubric_id"]
            or contract["contract_version"] != str(rubric["revision"])
            or contract["contract_sha256"] != rubric["rubric_sha256"]
        ):
            raise ValueError(
                "Manifest human-rubric contract does not bind exact rubric revision and fingerprint"
            )
        if task_key not in bindings_by_task:
            raise ValueError("Every human-rubric task requires a review protocol binding")
    if set(bindings_by_task) != human_task_keys:
        raise ValueError("Review protocol bindings must match human-rubric tasks exactly")
    referenced_protocol_keys = {
        (item["protocol_id"], item["protocol_revision"])
        for item in bindings_by_task.values()
    }
    if referenced_protocol_keys != set(protocol_map):
        raise ValueError("Evaluation bundle contains an unreferenced review protocol")
    if referenced_rubric_keys != set(rubric_map):
        raise ValueError("Evaluation bundle contains an unreferenced rubric")
    return blueprint_map, rubric_map


def _validate_review_history(
    manifest: dict[str, Any],
    blueprint_map: dict[tuple[str, int], dict[str, Any]],
    rubric_map: dict[tuple[str, int], dict[str, Any]],
    review_records: list[dict[str, Any]],
    adjudications: list[dict[str, Any]],
    minimum_reviewers_by_task: dict[tuple[str, int], int],
) -> None:
    cases = {item["case_id"]: item for item in manifest["cases"]}
    record_map: dict[str, dict[str, Any]] = {}
    reviewer_assignments: set[tuple[str, str]] = set()
    reviewer_identity_assignments: set[tuple[str, str]] = set()
    for record in review_records:
        record_id = record.get("record_id") if isinstance(record, dict) else None
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("Review record requires a stable record_id")
        if record_id in record_map:
            raise ValueError("Duplicate review record ID in evaluation bundle")
        rubric_id = record.get("rubric_id")
        rubric_revision = record.get("rubric_revision")
        if (
            not isinstance(rubric_id, str)
            or isinstance(rubric_revision, bool)
            or not isinstance(rubric_revision, int)
        ):
            raise ValueError("Review record requires a valid rubric revision reference")
        rubric = rubric_map.get((rubric_id, rubric_revision))
        if rubric is None:
            raise ValueError("Review record references an absent rubric revision")
        validate_review_record(record, rubric)
        task_key = (record["task_id"], record["task_revision"])
        blueprint = blueprint_map.get(task_key)
        case = cases.get(record["case_id"])
        if (
            blueprint is None
            or case is None
            or case["task_id"] != record["task_id"]
            or case["task_revision"] != record["task_revision"]
            or blueprint["scoring_contract"]["kind"] != "human_rubric"
            or blueprint["scoring_contract"]["rubric_ref"] != rubric["rubric_id"]
        ):
            raise ValueError("Review record is not bound to its exact manifest task and case")
        assignment = (record["case_id"], record["reviewer_pseudonym_ref"])
        identity_assignment = (record["case_id"], record["reviewer_identity_evidence_ref"])
        if assignment in reviewer_assignments or identity_assignment in reviewer_identity_assignments:
            raise ValueError("A reviewer cannot submit duplicate records for one case")
        reviewer_assignments.add(assignment)
        reviewer_identity_assignments.add(identity_assignment)
        record_map[record_id] = record

    adjudication_ids: set[str] = set()
    for adjudication in adjudications:
        adjudication_id = adjudication.get("adjudication_id")
        if not isinstance(adjudication_id, str) or adjudication_id in adjudication_ids:
            raise ValueError("Adjudication IDs must be present and unique")
        adjudication_ids.add(adjudication_id)
        rubric_id = adjudication.get("rubric_id")
        rubric_revision = adjudication.get("rubric_revision")
        if (
            not isinstance(rubric_id, str)
            or isinstance(rubric_revision, bool)
            or not isinstance(rubric_revision, int)
        ):
            raise ValueError("Adjudication requires a valid rubric revision reference")
        rubric = rubric_map.get((rubric_id, rubric_revision))
        if rubric is None:
            raise ValueError("Adjudication references an absent rubric revision")
        validate_adjudication(adjudication, rubric)
        task_key = (adjudication["task_id"], adjudication["task_revision"])
        blueprint = blueprint_map.get(task_key)
        case = cases.get(adjudication["case_id"])
        if (
            blueprint is None
            or case is None
            or case["task_id"] != adjudication["task_id"]
            or case["task_revision"] != adjudication["task_revision"]
            or blueprint["scoring_contract"]["kind"] != "human_rubric"
            or blueprint["scoring_contract"]["rubric_ref"] != rubric["rubric_id"]
        ):
            raise ValueError("Adjudication is not bound to its exact manifest task and case")
        referenced = [record_map.get(ref) for ref in adjudication["independent_review_refs"]]
        if any(record is None for record in referenced):
            raise ValueError("Adjudication must preserve and reference included independent reviews")
        concrete = [record for record in referenced if record is not None]
        if any(
            record["task_id"] != adjudication["task_id"]
            or record["task_revision"] != adjudication["task_revision"]
            or record["case_id"] != adjudication["case_id"]
            or record["rubric_id"] != adjudication["rubric_id"]
            or record["rubric_revision"] != adjudication["rubric_revision"]
            or record["completion_state"] != "complete"
            for record in concrete
        ):
            raise ValueError("Adjudication references reviews from a different task, case, or rubric")
        reviewer_refs = {record["reviewer_pseudonym_ref"] for record in concrete}
        reviewer_identity_refs = {
            record["reviewer_identity_evidence_ref"] for record in concrete
        }
        minimum = minimum_reviewers_by_task[task_key]
        if (
            len(reviewer_refs) < minimum
            or adjudication["adjudicator_pseudonym_ref"] in reviewer_refs
            or adjudication["adjudicator_identity_evidence_ref"] in reviewer_identity_refs
        ):
            raise ValueError(
                "Adjudicator must be distinct from the protocol minimum of independent reviewers"
            )


def validate_evaluation_bundle(bundle: dict[str, Any]) -> None:
    """Validate all Batch 8 artifacts and their cross-bindings without execution."""
    if not isinstance(bundle, dict):
        raise TypeError("Evaluation bundle must be an object")
    canonical_json(bundle)
    if set(bundle) != _REQUIRED_FIELDS:
        missing = sorted(_REQUIRED_FIELDS - set(bundle))
        unknown = sorted(set(bundle) - _REQUIRED_FIELDS)
        raise ValueError(
            f"Evaluation bundle schema is invalid (missing={missing}, unknown={unknown})"
        )
    if (
        bundle["format"] != EVALUATION_BUNDLE_FORMAT
        or isinstance(bundle["version"], bool)
        or bundle["version"] != EVALUATION_BUNDLE_VERSION
    ):
        raise ValueError("Unsupported evaluation bundle format or version")

    blueprints = _require_list(bundle["task_blueprints"], "task_blueprints", allow_empty=False)
    validate_task_blueprint_collection(blueprints)
    rubrics = _require_list(bundle["rubrics"], "rubrics")
    bindings = _require_list(bundle["review_protocol_bindings"], "review_protocol_bindings")
    protocols = _require_list(bundle["review_protocols"], "review_protocols")
    records = _require_list(bundle["review_records"], "review_records")
    adjudications = _require_list(bundle["adjudications"], "adjudications")

    manifest = bundle["suite_manifest"]
    validate_suite_manifest(manifest, blueprints)
    blueprint_map, rubric_map = _validate_rubric_bindings(
        manifest, blueprints, rubrics, bindings, protocols
    )
    manifest_task_entries = {
        (item["task_id"], item["revision"]): item for item in manifest["tasks"]
    }
    if set(manifest_task_entries) != set(blueprint_map):
        raise ValueError("Suite manifest and supplied task blueprint collections must match exactly")
    for case in manifest["cases"]:
        task_key = (case["task_id"], case["task_revision"])
        blueprint = blueprint_map[task_key]
        task_entry = manifest_task_entries[task_key]
        if (
            case["dimension"] != blueprint["dimension"]
            or case["dimension"] != task_entry["dimension"]
            or case["stratum"] != task_entry["stratum"]
        ):
            raise ValueError("Manifest case dimension/stratum does not match its exact task revision")
    protocol_map = {
        (item["protocol_id"], item["revision"]): item for item in protocols
    }
    minimum_reviewers_by_task = {
        task_key: protocol_map[(binding["protocol_id"], binding["protocol_revision"])][
            "minimum_independent_reviewers"
        ]
        for task_key, binding in (
            ((item["task_id"], item["task_revision"]), item) for item in bindings
        )
    }
    _validate_review_history(
        manifest, blueprint_map, rubric_map, records, adjudications,
        minimum_reviewers_by_task,
    )

    report = bundle["measurement_report"]
    admission = bundle["admission"]
    if report is None:
        if admission is not None:
            raise ValueError("Admission cannot exist without a measurement report")
    else:
        validate_measurement_report(report, manifest, blueprints)
        expected_review_counts = {
            "assigned": len(records),
            "completed": sum(item["completion_state"] == "complete" for item in records),
            "abstained": sum(item["completion_state"] == "abstain" for item in records),
            "invalid": sum(item["completion_state"] == "invalid" for item in records),
            "adjudicated": len(adjudications),
            "unresolved": sum(item["resolution"] != "resolved" for item in adjudications),
        }
        if report["human_review"] != expected_review_counts:
            raise ValueError("Measurement report human-review counts do not match bundled review history")
        if admission is not None:
            validate_measurement_admission(admission)
            if (
                admission["measurement_report_sha256"] != report["report_sha256"]
                or admission["suite_manifest_sha256"] != manifest["manifest_sha256"]
                or admission["run_contract_sha256"] != report["run_contract_sha256"]
            ):
                raise ValueError("Admission does not bind the exact report and suite manifest")
            if admission["status"] == "eligible_for_external_review":
                if report["synthetic"] or report["run_status"] != "completed":
                    raise ValueError("Synthetic or incomplete report cannot have eligible admission")
                if manifest["status"] != "eligible_for_external_review":
                    raise ValueError("Eligible admission requires an externally reviewable manifest")
                if any(row["outcome"] != "scored" for row in report["cases"]):
                    raise ValueError("Eligible admission requires every case to be scored")
    digest = bundle["bundle_sha256"]
    if not isinstance(digest, str) or len(digest) != _SHA256_LENGTH:
        raise ValueError("bundle_sha256 must be a SHA-256 digest")
    if digest != compute_evaluation_bundle_sha256(bundle):
        raise ValueError("Evaluation bundle fingerprint mismatch")


def create_evaluation_bundle(fields: dict[str, Any]) -> dict[str, Any]:
    """Create a fingerprinted bundle from the existing Batch 8 artifacts."""
    if not isinstance(fields, dict):
        raise TypeError("Evaluation bundle fields must be an object")
    if "bundle_sha256" in fields:
        raise ValueError("Do not supply bundle_sha256 when creating an evaluation bundle")
    bundle = dict(fields)
    bundle["format"] = EVALUATION_BUNDLE_FORMAT
    bundle["version"] = EVALUATION_BUNDLE_VERSION
    bundle["bundle_sha256"] = compute_evaluation_bundle_sha256(bundle)
    validate_evaluation_bundle(bundle)
    return bundle
