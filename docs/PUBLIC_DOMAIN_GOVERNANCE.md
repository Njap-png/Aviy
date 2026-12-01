# Aviy public-domain source approval policy

Aviy's initial base-model corpus is restricted to material independently
verified to be in the public domain. A public download, a dataset licence,
CC0 label, or a publisher's assertion is not sufficient by itself.

## Source registry requirements

A source registration must retain the existing source approval and complete
rights-evidence gates. It must additionally provide:

- `license_id`: exactly `PUBLIC-DOMAIN`
- `public_domain_status`: `verified`
- `public_domain_jurisdiction`: the jurisdiction(s) assessed
- `public_domain_basis`: a specific legal basis for the determination
- `public_domain_evidence`: independently reviewed evidence for all of:
  - `underlying_content_rights`
  - `jurisdiction_legal_basis`
  - `collection_scope`

Each public-domain evidence entry must contain `status: verified`,
`evidence_reference`, `reviewer`, and a timezone-aware `reviewed_at`.
The public-domain reviewer must be different from the source approver.

The evidence must address the underlying works, not only the dataset
container, database, website, or download endpoint. Where a corpus contains
works with different authors, dates, countries, or rights status, evidence
must support the scope actually being admitted. Unresolved or mixed-status
material must remain excluded or quarantined.

## Important distinction

This policy is deliberately stricter than generic open licensing. CC0,
CC-BY, CC-BY-SA, MIT, and other open licences do not automatically establish
public-domain status and cannot pass this Aviy base-corpus gate.

The software checks that required fields and review evidence exist. It cannot
determine whether a legal conclusion is correct. A qualified human reviewer
must verify the underlying evidence and applicable jurisdiction(s).

## Remaining gates

Passing the source-level public-domain check does not approve individual
records. Aviy still requires explicit human content review, a separate
independent privacy review, provenance and quality checks, deduplication,
a reviewed manifest, and a separate fingerprint-bound authorization for
tokenizer training or base pretraining.

This change does not grant authorization, train a tokenizer, initialize
model weights, or start pretraining. Aviy Base remains randomly initialized
with no pretrained weights.
