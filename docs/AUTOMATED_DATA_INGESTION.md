# Automated dataset URL ingestion

Aviy supports downloading a dataset URL into its existing governed ingestion
service. This automates retrieval and preservation; it does not automate legal
decisions or grant training permission.

## Command

Prepare a metadata JSON file using the same source metadata schema as local
ingestion. Its `source_uri` must exactly match the dataset URL.

```powershell
python -m aviy ingest url `
  --url "https://datasets.example.org/releases/sample.jsonl" `
  --metadata "data/source_metadata/sample.json" `
  --allowed-host "datasets.example.org"
```

The host must be explicitly allowlisted. If a trusted download legitimately
redirects to another host, add another `--allowed-host` option for that exact
hostname. Only HTTP and HTTPS, standard ports, supported dataset suffixes,
and supported content types are accepted. Downloads are limited to 50 MiB.
The downloader disables environment-configured proxies, checks DNS results
and redirect destinations, and rejects non-global IP addresses.

For example, metadata must contain:

```json
{
  "source_id": "candidate-source-id",
  "source_name": "Candidate dataset",
  "source_uri": "https://datasets.example.org/releases/sample.jsonl",
  "revision": "release-or-commit-id",
  "license_id": "claimed-rights-status",
  "license_evidence_uri": "https://datasets.example.org/rights",
  "terms_uri": "https://datasets.example.org/terms",
  "attribution_text": "",
  "rights_scope": "dataset_and_underlying_contents",
  "underlying_rights_status": "unverified",
  "language": "en",
  "script": "Latn"
}
```

The example is a metadata shape, not an approved source or a legal conclusion.
A public download, a CC0 label, or a source's own public-domain statement does
not independently prove that every underlying work is in the public domain.

## Output and gates

Each successful retrieval is passed to `aviy.data_ingestion.service.intake_bytes`.
The ingestion run preserves the original bytes and writes
`url_retrieval_provenance.json`, including the original and final URL, retrieval
timestamp, content type, byte count, and SHA-256 digest.

The sidecar explicitly records `public_domain_status: UNVERIFIED` and all
training authorization flags as false. The existing evaluator is an automated
screen, not legal verification.

Before records can be considered for training, Aviy still requires:
1. Evidence for the rights in the underlying content, not merely the dataset
   container or download endpoint.
2. Jurisdiction, rights scope, evidence references, and independent legal
   review for the relevant public-domain determination.
3. Explicit source registration and approval under Aviy's governance rules.
4. Per-record human content review and separate independent privacy review.
5. Deduplication, quality checks, provenance checks, and a reviewed manifest.
6. A separate fingerprint-bound authorization for tokenizer training or base
   pretraining, as applicable.

This command does not approve sources or records, create authorizations, train
the tokenizer, initialize a model, or run pretraining.

## Security limitation

The downloader performs hostname allowlisting, DNS address screening, redirect
revalidation, proxy disabling, and byte limits. Standard-library URL clients
may resolve a hostname again when opening the connection, so this is not a
network-isolation boundary against a hostile or rebinding DNS environment.
Use only trusted dataset hosts and, for high-risk environments, enforce outbound
network restrictions outside Aviy as well.
