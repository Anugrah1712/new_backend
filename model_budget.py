"""Atomic, fail-closed daily LLM token and USD budget reservations.

This module is NOT active until every provider invocation is wrapped.
Pricing must be configured explicitly; no guessed rates are used.
"""
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_UP

class BudgetExceeded(Exception):
    pass

class BudgetConfigurationError(Exception):
    pass

def _nonnegative_decimal(value, name):
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError):
        raise BudgetConfigurationError(f"Invalid {name}")
    if not result.is_finite() or result < 0:
        raise BudgetConfigurationError(f"Invalid {name}")
    return result

def _microusd(tokens, usd_per_million):
    return int((Decimal(tokens) * usd_per_million).to_integral_value(rounding=ROUND_UP))

class ModelBudget:
    def __init__(self, path=None, daily_tokens=None, daily_usd=None):
        self.path = path or os.environ.get("MODEL_BUDGET_DB", "model_budget.sqlite3")
        try:
            self.token_limit = int(daily_tokens if daily_tokens is not None else os.environ["MODEL_DAILY_TOKEN_LIMIT"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BudgetConfigurationError("Missing or invalid MODEL_DAILY_TOKEN_LIMIT") from exc
        self.usd_limit = _nonnegative_decimal(
            daily_usd if daily_usd is not None else os.environ.get("MODEL_DAILY_USD_LIMIT"), "MODEL_DAILY_USD_LIMIT"
        )
        if self.token_limit <= 0 or self.usd_limit <= 0:
            raise BudgetConfigurationError("Budget limits must be positive")
        self.usd_limit_micro = int((self.usd_limit * 1000000).to_integral_value(rounding=ROUND_UP))

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.execute("PRAGMA busy_timeout=10000")
        db.execute("""CREATE TABLE IF NOT EXISTS model_budget_reservations (
          id TEXT PRIMARY KEY, day TEXT NOT NULL, model TEXT NOT NULL,
          reserved_tokens INTEGER NOT NULL, reserved_micro INTEGER NOT NULL,
          actual_tokens INTEGER, actual_micro INTEGER, status TEXT NOT NULL
        )""")
        return db

    def reserve(self, model, input_token_upper_bound, max_output_tokens,
                input_usd_per_million, output_usd_per_million):
        if not model or input_token_upper_bound < 0 or max_output_tokens <= 0:
            raise BudgetConfigurationError("Invalid model or token bounds")
        a = _nonnegative_decimal(input_usd_per_million, "input price")
        b = _nonnegative_decimal(output_usd_per_million, "output price")
        tokens = input_token_upper_bound + max_output_tokens
        micro = _microusd(input_token_upper_bound, a) + _microusd(max_output_tokens, b)
        day = datetime.now(timezone.utc).date().isoformat()
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS model_budget_incidents
              (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, reason TEXT NOT NULL)""")
            if db.execute("SELECT 1 FROM model_budget_incidents LIMIT 1").fetchone():
                raise BudgetExceeded("Model budget locked: unresolved provider overrun")
            used = db.execute("""SELECT COALESCE(SUM(CASE WHEN status='settled' THEN actual_tokens ELSE reserved_tokens END),0),
              COALESCE(SUM(CASE WHEN status='settled' THEN actual_micro ELSE reserved_micro END),0)
              FROM model_budget_reservations WHERE day=? AND status IN ('reserved','settled','uncertain')""", (day,)).fetchone()
            if used[0] + tokens > self.token_limit or used[1] + micro > self.usd_limit_micro:
                raise BudgetExceeded("Daily model token or spending budget exhausted")
            rid = uuid.uuid4().hex
            db.execute("INSERT INTO model_budget_reservations VALUES (?,?,?,?,?,?,?,?)",
                       (rid, day, model, tokens, micro, None, None, "reserved"))
            db.execute("COMMIT")
            return rid
        except BaseException:
            db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def settle(self, reservation_id, input_tokens, output_tokens,
               input_usd_per_million, output_usd_per_million):
        if input_tokens < 0 or output_tokens < 0:
            raise BudgetConfigurationError("Negative provider usage")
        a = _nonnegative_decimal(input_usd_per_million, "input price")
        b = _nonnegative_decimal(output_usd_per_million, "output price")
        actual_tokens = input_tokens + output_tokens
        actual_micro = _microusd(input_tokens, a) + _microusd(output_tokens, b)
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status,reserved_tokens,reserved_micro FROM model_budget_reservations WHERE id=?",
                             (reservation_id,)).fetchone()
            if row is None or row[0] != "reserved":
                raise BudgetConfigurationError("Reservation missing or already settled")
            # A provider overrun is evidence that the pre-call upper bound was wrong.
            # Retain the larger actual charge, and block further admissions until
            # an operator reviews the incident (even after the day changes).
            overrun = actual_tokens > row[1] or actual_micro > row[2]
            db.execute("""UPDATE model_budget_reservations SET actual_tokens=?,actual_micro=?,status='settled'
              WHERE id=?""", (actual_tokens, actual_micro, reservation_id))
            if overrun:
                db.execute("""CREATE TABLE IF NOT EXISTS model_budget_incidents
                  (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, reason TEXT NOT NULL)""")
                db.execute("INSERT INTO model_budget_incidents VALUES (?,?,?)",
                           (reservation_id, datetime.now(timezone.utc).isoformat(),
                            "Provider token/cost usage exceeded reservation"))
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def mark_uncertain(self, reservation_id):
        """Preserve full reservation after provider timeout/unknown billing outcome."""
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE model_budget_reservations SET status='uncertain' WHERE id=? AND status='reserved'",
                       (reservation_id,))
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        finally:
            db.close()
