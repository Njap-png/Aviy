# Checkpoint security model

Aviy training checkpoints use the `aviy-checkpoint-v2` envelope. The payload
contains model tensors, optimizer/scaler/scheduler state, validated metadata,
and Python/PyTorch RNG state. It is deserialized only with PyTorch's restricted
`weights_only=True` loader. The checkpoint schema rejects unsupported fields
and values before they can reach restoration code.

## Trust and integrity

Saving and loading require `AVIY_CHECKPOINT_SIGNING_KEY`, a hexadecimal secret
of at least 32 bytes. Deployments must generate it randomly and protect it
outside the repository (for example, using their secret store). There is no
default, embedded, or development fallback key. The envelope contains an HMAC
over the serialized payload. The HMAC is verified before deserialization, so
replacing both a checkpoint and its `.sha256` file does not make a forged
checkpoint trusted.

The optional `.sha256` sidecar detects accidental mismatch only. It is not an
authenticity source. If present and incorrect, loading fails; if missing, the
embedded HMAC remains authoritative. Writes use a temporary file, fsync, and
atomic replacement. The digest sidecar is published after the checkpoint; a
crash before it is written leaves an authenticated checkpoint that can still
be loaded.

## Restore validation

Before mutating state, Aviy validates the checkpoint format, model class and
configuration, exact model tensor names/shapes/dtypes, optimizer type and
parameter layout, RNG state, workflow metadata, and caller-provided expected
metadata. Pretraining and SFT workflows bind their resume checks to dataset and
tokenizer fingerprints and training settings. Restoration snapshots active
state and rolls it back if a component fails while loading.

## Legacy checkpoints and limitations

Unsigned v1 checkpoints are rejected by normal loading. A locally verified v1
checkpoint can be migrated with `migrate_legacy_checkpoint` only when the
operator explicitly sets `trust_legacy_checkpoint=True`. This assertion is a
human trust decision: a legacy SHA-256 sidecar cannot establish who created the
artifact. Migration uses restricted deserialization, checks the legacy digest,
binds the active model and optimizer layout, and writes a newly authenticated
v2 artifact.

HMAC protects against parties that do not possess the configured secret. It
does not protect against a compromised host, leaked signing key, or malicious
checkpoint signed by an authorized key holder. Key rotation requires retaining
the old key for existing checkpoints or explicitly migrating those checkpoints
while the old key is available. The present implementation supports one active
key and does not provide a multi-key rotation registry.
