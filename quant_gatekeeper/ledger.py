"""Append-only SHA-256 hash-chained Experiment & Negative Space Ledger (global N_trials)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from types import TracebackType
from typing import Literal

from pydantic import BaseModel

from quant_gatekeeper.contracts import HypothesisCardV1, PreregManifestV1, TrialRecordV1

_GENESIS_HASH = "0" * 64
_EntryKind = Literal["HYPOTHESIS", "PREREG", "TRIAL"]
# Portable SQL (TEXT/INTEGER only); a Postgres store swaps the paramstyle and trigger syntax.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger_entries (
    seq INTEGER PRIMARY KEY,
    entry_kind TEXT NOT NULL,
    campaign_id TEXT NOT NULL,
    prereg_sha256 TEXT,
    split_evaluated TEXT,
    disposition TEXT,
    trial_id TEXT UNIQUE,
    recorded_at_utc TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL UNIQUE
);
CREATE TRIGGER IF NOT EXISTS ledger_no_update BEFORE UPDATE ON ledger_entries
BEGIN SELECT RAISE(ABORT, 'experiment ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS ledger_no_delete BEFORE DELETE ON ledger_entries
BEGIN SELECT RAISE(ABORT, 'experiment ledger is append-only'); END;
"""
_COLUMNS = (
    "seq, entry_kind, campaign_id, prereg_sha256, split_evaluated, disposition, trial_id, "
    "recorded_at_utc, payload_json, prev_hash, entry_hash"
)


class LedgerViolationError(ValueError):
    """An append that would break a clinical-trial gatekeeper invariant."""


class HoldoutLockError(LedgerViolationError):
    """A second HOLDOUT_ONE_SHOT evaluation was attempted for the same campaign."""


@dataclass(frozen=True)
class LedgerReceipt:
    """Proof of an append: position in the chain and its hash link."""

    seq: int
    kind: str
    entry_hash: str
    prev_hash: str


def _canonical_json(model: BaseModel) -> str:
    return json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def _chain_hash(prev_hash: str, row_fields: tuple[object, ...]) -> str:
    material = "|".join([prev_hash, *(str(field) for field in row_fields)])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _check_disposition(trial: TrialRecordV1) -> None:
    if trial.disposition == "PROMOTED_TO_PAPER" and not (
        trial.passed_prereg_bar and trial.split_evaluated == "HOLDOUT_ONE_SHOT"
    ):
        raise LedgerViolationError("Only a passing HOLDOUT_ONE_SHOT trial may be PROMOTED_TO_PAPER.")
    if (
        not trial.passed_prereg_bar
        and trial.split_evaluated != "TRAIN"
        and trial.disposition != "KILLED_NEGATIVE_SPACE"
    ):
        raise LedgerViolationError("A failed VALID/HOLDOUT trial must be KILLED_NEGATIVE_SPACE.")


class ExperimentLedger:
    """Global experiment ledger; entries are never updated or deleted, so N_trials only grows."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, isolation_level=None)
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ExperimentLedger:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @contextmanager
    def _write_transaction(self) -> Iterator[None]:
        """Checks + append run atomically (BEGIN IMMEDIATE blocks concurrent writers)."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    def _payloads(
        self,
        kind: _EntryKind,
        campaign_id: str,
        *,
        prereg_sha256: str | None = None,
        split: str | None = None,
    ) -> list[str]:
        rows = self._conn.execute(
            "SELECT payload_json FROM ledger_entries WHERE entry_kind = ? AND campaign_id = ? "
            "AND (? IS NULL OR prereg_sha256 = ?) AND (? IS NULL OR split_evaluated = ?) "
            "ORDER BY seq",
            (kind, campaign_id, prereg_sha256, prereg_sha256, split, split),
        ).fetchall()
        return [str(row[0]) for row in rows]

    def _insert(
        self,
        kind: _EntryKind,
        campaign_id: str,
        model: BaseModel,
        recorded_at: datetime,
        prereg_sha256: str | None = None,
        split: str | None = None,
        disposition: str | None = None,
        trial_id: str | None = None,
    ) -> LedgerReceipt:
        last = self._conn.execute(
            "SELECT seq, entry_hash FROM ledger_entries ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        seq, prev_hash = (int(last[0]) + 1, str(last[1])) if last else (1, _GENESIS_HASH)
        fields = (
            seq,
            kind,
            campaign_id,
            prereg_sha256,
            split,
            disposition,
            trial_id,
            recorded_at.isoformat(),
            _canonical_json(model),
        )
        entry_hash = _chain_hash(prev_hash, fields)
        self._conn.execute(
            f"INSERT INTO ledger_entries ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (*fields, prev_hash, entry_hash),
        )
        return LedgerReceipt(seq=seq, kind=kind, entry_hash=entry_hash, prev_hash=prev_hash)

    def register_hypothesis(self, card: HypothesisCardV1) -> LedgerReceipt:
        """Hypothesis Before Code: one plain-English card per campaign, logged first."""
        with self._write_transaction():
            if self._payloads("HYPOTHESIS", card.campaign_id):
                raise LedgerViolationError(f"{card.campaign_id} already has a registered hypothesis.")
            return self._insert("HYPOTHESIS", card.campaign_id, card, card.created_at_utc)

    def register_prereg(self, manifest: PreregManifestV1, declared_sha256: str) -> LedgerReceipt:
        """Lock a manifest whose recomputed SHA-256 matches the hash declared before testing."""
        actual = manifest.compute_sha256()
        if declared_sha256 != actual:
            raise LedgerViolationError("Declared SHA-256 does not match: manifest edited after hashing.")
        with self._write_transaction():
            cards = self._payloads("HYPOTHESIS", manifest.campaign_id)
            if not cards:
                raise LedgerViolationError("Hypothesis Before Code: register the HypothesisCardV1 first.")
            if manifest.created_at_utc < HypothesisCardV1.model_validate_json(cards[0]).created_at_utc:
                raise LedgerViolationError("A pre-registration cannot predate its hypothesis card.")
            if self._payloads("PREREG", manifest.campaign_id, prereg_sha256=actual):
                raise LedgerViolationError(f"Manifest {actual[:12]} is already registered.")
            return self._insert(
                "PREREG", manifest.campaign_id, manifest, manifest.created_at_utc, actual
            )

    def record_trial(self, trial: TrialRecordV1) -> LedgerReceipt:
        """Append one tested variant (N_trials += 1); a campaign gets exactly one holdout.

        `trial_id` is write-once: re-recording it (e.g. a killed trial as a new candidate) raises.
        """
        _check_disposition(trial)
        with self._write_transaction():
            seen = "SELECT 1 FROM ledger_entries WHERE trial_id = ?"
            if self._conn.execute(seen, (trial.trial_id,)).fetchone():
                raise LedgerViolationError(f"Trial {trial.trial_id} is already in the ledger.")
            manifests = self._payloads("PREREG", trial.campaign_id, prereg_sha256=trial.prereg_sha256)
            if not manifests:
                raise LedgerViolationError("Trial references an unregistered pre-registration manifest.")
            prereg = PreregManifestV1.model_validate_json(manifests[0])
            if trial.recorded_at_utc < prereg.created_at_utc:
                raise LedgerViolationError("A trial cannot predate its pre-registration manifest.")
            holdout = "HOLDOUT_ONE_SHOT"
            if trial.split_evaluated == holdout and self._payloads(
                "TRIAL", trial.campaign_id, split=holdout
            ):
                raise HoldoutLockError(f"{trial.campaign_id} already consumed its one-shot holdout.")
            return self._insert(
                "TRIAL",
                trial.campaign_id,
                trial,
                trial.recorded_at_utc,
                trial.prereg_sha256,
                trial.split_evaluated,
                trial.disposition,
                trial.trial_id,
            )

    def n_trials(self, campaign_id: str | None = None) -> int:
        """Global N_trials (`campaign_id=None`) or the campaign's own count, for DSR/PBO."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM ledger_entries WHERE entry_kind = 'TRIAL' "
            "AND (? IS NULL OR campaign_id = ?)",
            (campaign_id, campaign_id),
        ).fetchone()
        return int(row[0])

    def negative_space(self, campaign_id: str | None = None) -> tuple[TrialRecordV1, ...]:
        """Every KILLED_NEGATIVE_SPACE trial, oldest first (permanent archive)."""
        rows = self._conn.execute(
            "SELECT payload_json FROM ledger_entries WHERE entry_kind = 'TRIAL' "
            "AND disposition = 'KILLED_NEGATIVE_SPACE' AND (? IS NULL OR campaign_id = ?) "
            "ORDER BY seq",
            (campaign_id, campaign_id),
        ).fetchall()
        return tuple(TrialRecordV1.model_validate_json(str(row[0])) for row in rows)

    def verify_chain(self) -> bool:
        """Recompute every link; False if any row was altered, removed or reordered."""
        prev_hash = _GENESIS_HASH
        for row in self._conn.execute(f"SELECT {_COLUMNS} FROM ledger_entries ORDER BY seq"):
            *fields, stored_prev, stored_hash = row
            if stored_prev != prev_hash or _chain_hash(prev_hash, tuple(fields)) != stored_hash:
                return False
            prev_hash = stored_hash
        return True
