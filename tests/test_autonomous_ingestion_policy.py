import pytest

from aviy.corpus_governance.engine import (
    REQUIRED_RIGHTS_EVIDENCE_GATES,
    content_hash,
)
from aviy.data_ingestion.autonomous_policy import (
    AutonomousIngestionPolicy,
    screen_candidate,
)

POLICY = AutonomousIngestionPolicy(
    policy_id="aviy-approved-public-domain-sources",
    version="1",
    allowed_source_ids=("trusted-public-domain-source",),
    allowed_public_domain_jurisdictions=("US",),
    minimum_characters=80,
    maximum_characters=1000,
)

TEXT = (
    "This is a sufficiently long synthetic educational record used to verify "
    "the deterministic autonomous ingestion policy without granting approval."
)


def _evidence(reviewer="independent-reviewer"):
    return {
        "status": "verified",
        "evidence_reference": "https://evidence.example.org/document/1",
        "reviewer": reviewer,
        "reviewed_at": "2026-12-01T10:00:00+00:00",
    }


def _source():
    return {
        "source_id": "trusted-public-domain-source",
        "approval_status": "approved",
        "license_status": "approved",
        "training_allowed": True,
        "license_id": "public-domain",
        "public_domain_status": "verified",
        "public_domain_jurisdiction": "US",
        "public_domain_basis": "Documented statutory basis and source-specific analysis.",
        "reviewer": "source-approver",
        "source_uri": "https://example.org/dataset.jsonl",
        "revision": "2026-01",
        "rights_evidence": {
            gate: _evidence() for gate in REQUIRED_RIGHTS_EVIDENCE_GATES
        },
        "public_domain_evidence": {
            gate: _evidence()
            for gate in (
                "underlying_content_rights",
                "jurisdiction_legal_basis",
                "collection_scope",
            )
        },
    }


def _candidate(source=None, **overrides):
    active_source = source or _source()
    candidate = {
        "record_id": "record-001",
        "source_id": active_source["source_id"],
        "source_uri": active_source["source_uri"],
        "source_revision": active_source["revision"],
        "license_id": active_source["license_id"],
        "language": "en",
        "text": TEXT,
        "content_sha256": content_hash(TEXT),
    }
    candidate.update(overrides)
    return candidate


def test_verified_allowlisted_candidate_passes_only_technical_screening():
    result = screen_candidate(_candidate(), _source(), POLICY)

    assert result.decision == "PASS_TECHNICAL_SCREENING"
    assert result.reasons == ()
    assert result.legal_clearance_granted is False
    assert result.privacy_clearance_granted is False
    assert result.record_approval_granted is False
    assert result.training_authorized is False


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"approval_status": "pending"}, "source_approval_missing"),
        ({"training_allowed": False}, "source_training_not_allowed"),
        ({"public_domain_status": "unverified"}, "public_domain_status_unverified"),
        ({"public_domain_jurisdiction": "KE"}, "jurisdiction_not_in_policy"),
        ({"license_id": "CC0-1.0"}, "not_public_domain"),
    ],
)
def test_untrusted_or_ineligible_source_is_quarantined(change, reason):
    source = _source()
    source.update(change)

    result = screen_candidate(_candidate(source), source, POLICY)

    assert result.decision == "QUARANTINE"
    assert reason in result.reasons


def test_missing_rights_evidence_fails_closed():
    source = _source()
    source["rights_evidence"].pop(REQUIRED_RIGHTS_EVIDENCE_GATES[0])

    result = screen_candidate(_candidate(source), source, POLICY)

    assert result.decision == "QUARANTINE"
    assert "rights_evidence_incomplete:" + REQUIRED_RIGHTS_EVIDENCE_GATES[0] in result.reasons


def test_candidate_privacy_flag_is_quarantined():
    text = TEXT + " Contact private.person@example.org for details."
    candidate = _candidate(text=text, content_sha256=content_hash(text))

    result = screen_candidate(candidate, _source(), POLICY)

    assert result.decision == "QUARANTINE"
    assert "privacy_screen_flag" in result.reasons
    assert result.privacy_clearance_granted is False


def test_provenance_mismatch_is_quarantined():
    result = screen_candidate(
        _candidate(source_revision="different-revision"), _source(), POLICY
    )

    assert result.decision == "QUARANTINE"
    assert "source_revision_mismatch" in result.reasons


def test_unknown_source_and_missing_source_are_quarantined():
    candidate = _candidate(source_id="unknown-source")

    result = screen_candidate(candidate, None, POLICY)

    assert result.decision == "QUARANTINE"
    assert "source_not_registered" in result.reasons
    assert "source_not_in_administrator_allowlist" in result.reasons


def test_policy_fingerprint_changes_when_trust_boundary_changes():
    changed = AutonomousIngestionPolicy(
        policy_id=POLICY.policy_id,
        version=POLICY.version,
        allowed_source_ids=POLICY.allowed_source_ids,
        allowed_public_domain_jurisdictions=("US", "KE"),
        minimum_characters=POLICY.minimum_characters,
        maximum_characters=POLICY.maximum_characters,
    )

    assert changed.fingerprint != POLICY.fingerprint


def test_policy_rejects_non_english_autonomous_configuration():
    with pytest.raises(ValueError, match="English-only"):
        AutonomousIngestionPolicy(
            policy_id="bad-policy",
            version="1",
            allowed_source_ids=("source",),
            allowed_public_domain_jurisdictions=("US",),
            required_language="sw",
        )
