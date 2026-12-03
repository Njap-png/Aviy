# M7 Batch 2 — Governed acquisition control

M7-B2 adds durable administrator-controlled acquisition policy, immutable
multi-source manifests, hard resource budgets, and resumable run state. It
coordinates retrieval only; it does not approve rights, public-domain status,
privacy, records, tokenizer training, pretraining, or training execution.

Policy writes require a live Aviy authentication token with the admin role.
Policy state is persisted as canonical JSON with a SHA-256 fingerprint. Changes
require a version increment; policy identity cannot be silently replaced.
The administrator allowlists exact source IDs and normalized HTTPS hosts.
Limits cover per-source bytes, aggregate run bytes, source count, and expected
record count. Per-source bytes cannot exceed the URL downloader's 50 MiB cap.

Manifest entries pin source ID, exact HTTPS URL, source revision, expected
SHA-256, expected byte length, format, expected record count, and optional split.
Credentials, fragments, non-HTTPS URLs, non-standard ports, unapproved source
IDs, and unapproved hosts are rejected. Manifest versions are immutable and
bound to the policy fingerprint used to create them.

Run IDs are deterministic for a manifest version. Reopening a run returns its
existing state. Each item completes only when retrieved SHA-256 and byte length
match the manifest. Mismatches durably fail the run; changed content cannot be
substituted on retry. Completed entries are idempotent. Failed and completed
runs are terminal. Training authorization flags remain false.

The store uses atomic same-directory replacement and in-process locking. It is
intended for a single acquisition-controller process, not shared independent
writers. Protect the authentication database, token signing key, and state
directory with host ACLs.

The proposed tests and code require Python 3.12 pytest, Ruff, and Pyright
verification in the Windows environment before merge. No dataset approval,
tokenizer authorization, or training has been initiated.
