# Aviy Base Initialization

## Purpose

Aviy Base starts from randomly initialized weights. It does not load
pretrained weights. The initialization artifact records the model
configuration, initialization seed, state dictionary, format identifier,
and SHA-256 integrity information.

## Base model configuration

| Setting | Value |
|---|---:|
| Vocabulary size | 16,384 |
| Context length | 1,024 |
| Model dimension | 512 |
| Transformer layers | 8 |
| Attention heads | 8 |
| Feed-forward dimension | 2,688 |
| Dropout | 0 |
| Embeddings | Tied |
| Initialization | Random |
| Pretrained weights | Disabled |
| Parameter count | 58,204,672 |

The parameter count is the measured count for this configuration, not
a rounded model-size estimate.

## Initialization lifecycle

1. Construct the Aviy Base model from its configuration.
2. Initialize its parameters reproducibly from the requested seed.
3. Save the initialization artifact without overwriting an existing file.
4. Verify the artifact checksum and configuration when loading it.
5. Load the state dictionary strictly into the model.
6. Pass that same model instance into the training engine.
7. Create the optimizer and establish the training random seed.
8. Begin optimizer updates.

The training engine's random-seed reset must not reinitialize model
parameters. A regression test verifies that the loaded parameters are
unchanged when the engine resets the seed, before the first optimizer
update.

## Integrity and governance

- `pretrained_weights` must remain false.
- Initialization artifacts must pass checksum verification.
- Configuration mismatches must be rejected.
- State dictionaries must load strictly.
- Existing initialization artifacts must not be overwritten.
- Training dataset authorization and provenance requirements remain
  separate governance gates; creating an initialization artifact does
  not authorize dataset use or model training.

## Verification

The initialization tests cover reproducibility, save/load round trips,
checksum tampering, configuration mismatches, overwrite protection,
pretrained-weight rejection, and preservation of loaded weights when
training begins.
