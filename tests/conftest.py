"""Explicit local test key for the production checkpoint trust interface."""

from __future__ import annotations

import os
import secrets

# This key exists only in pytest's process. Production code has no default key
# and requires an independently provisioned AVIY_CHECKPOINT_SIGNING_KEY.
os.environ.setdefault(
    "AVIY_CHECKPOINT_SIGNING_KEY",
    secrets.token_hex(32),
)
