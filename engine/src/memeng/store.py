# =====================================================================
# Project Positronic — Polytemporal Cognitive Engram Memory Substrate
# Copyright (C) 2026 Shing Wong. All Rights Reserved.
# =====================================================================
# This program is DUAL-LICENSED. You may redistribute and/or modify it 
# under the terms of the GNU Affero General Public License as published by the 
# Free Software Foundation, either version 3 of the License, or (at your 
# option) any later version.
#
# Alternatively, commercial entities, multi-tenant instances, and Managed 
# Service Providers (MSPs) may utilize this program under a separate, 
# proprietary Commercial License Waiver issued directly by the copyright 
# holder, completely exempt from the network-use copyleft restrictions of 
# the AGPLv3 Section 13.
#
# This program is distributed in the hope that it will be useful, but 
# WITHOUT ANY WARRANTY; without even the implied warranty of 
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU 
# Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License 
# along with this program. If not, see <https://gnu.org>.
# =====================================================================

"""Store protocol + SQLite v0 implementation.

Open-world ontology: persons and domains are runtime entities (registered via
API or auto-registered on first encounter), never baked-in constants.
"""
from __future__ import annotations

import json
import sqlite3
import struct
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, ClassVar

from .models import EpisodeRecord, Provenance, Tier

if TYPE_CHECKING:
    from typing import Self

SCHEMA_VERSION = 2
BRAIN_VERSION = 1

_DDL = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
INSERT OR IGNORE INTO meta(k,v) VALUES('schema_version','2');
INSERT OR IGNORE INTO meta(k,v) VALUES('brain_version','1');

CREATE TABLE IF NOT EXISTS lu_kind (
  id INTEGER PRIMARY KEY, name TEXT UNIQUE);
INSERT OR IGNORE INTO lu_kind(name) VALUES
 ('message'),('snapshot'),('day_token'),('week_token'),('period_ref');

CREATE TABLE IF NOT EXISTS lu_rel (
  id INTEGER PRIMARY KEY, name TEXT UNIQUE);
INSERT OR IGNORE INTO lu_rel(name) VALUES
 ('before'),('during'),('after'),('within');

-- ── open-world registries ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS domain (
  id INTEGER PRIMARY KEY,
  name TEXT UNIQUE NOT NULL,
  created_wall TEXT NOT NULL,
  threshold REAL,               -- optional per-domain gate override
  burst_threshold REAL,
  retention_profile TEXT
);

CREATE TABLE IF NOT EXISTS person (
  pid TEXT PRIMARY KEY,
  key_ref TEXT,                          -- external name-key (optional)
  weight REAL NOT NULL DEFAULT 0.5,      -- H18 relationship gain
  miss_costs INTEGER NOT NULL DEFAULT 0, -- ignored-signal harmful outcomes
  honors INTEGER NOT NULL DEFAULT 0,
  first_seen_wall TEXT,
  first_seen_tau REAL,
  last_seen_tau REAL,
  auto_registered INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS stream (
  stream TEXT PRIMARY KEY,
  domain_id INTEGER REFERENCES domain(id),
  tau REAL NOT NULL DEFAULT 0.0,
  mono INTEGER NOT NULL DEFAULT 0,
  -- Unix seconds of the most recent event on this stream. tau only advances
  -- when an event arrives, so without this an idle stream cannot tell that
  -- time passed -- and tau-keyed decay then never fires for a quiet agent.
  last_event_wall REAL
);

-- ── memory ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS episode (
  id TEXT PRIMARY KEY,
  stream TEXT NOT NULL,
  domain_id INTEGER REFERENCES domain(id),
  kind TEXT NOT NULL,
  wall TEXT NOT NULL,
  mono INTEGER NOT NULL,
  tau REAL NOT NULL,
  persons_json TEXT NOT NULL DEFAULT '[]',
  subject_norm TEXT,
  salience REAL NOT NULL,
  tier TEXT NOT NULL DEFAULT 'normal',
  strength REAL NOT NULL,
  provenance TEXT NOT NULL DEFAULT 'witnessed',
  fuzz_lo TEXT, fuzz_hi TEXT,
  precision_src TEXT NOT NULL DEFAULT 'exact',
  is_anchor INTEGER NOT NULL DEFAULT 0,
  features_json TEXT NOT NULL DEFAULT '{}',
  level TEXT NOT NULL DEFAULT 'event',
  body_embed BLOB,                     -- float32[] little-endian
  body_text TEXT
);
CREATE INDEX IF NOT EXISTS ep_tau ON episode(tau);
CREATE INDEX IF NOT EXISTS ep_stream_level ON episode(stream, level);
CREATE INDEX IF NOT EXISTS ep_stream_tau ON episode(stream, tau DESC);

CREATE TABLE IF NOT EXISTS anchor_edge (
  episode_id TEXT REFERENCES episode(id) ON DELETE CASCADE,
  anchor_id TEXT REFERENCES episode(id),
  rel TEXT REFERENCES lu_rel(name),
  qualifier TEXT,
  PRIMARY KEY (episode_id, anchor_id)
);

CREATE TABLE IF NOT EXISTS causal_rule (
  id TEXT PRIMARY KEY,
  domain_id INTEGER REFERENCES domain(id),
  antecedent_key TEXT NOT NULL,
  antecedent_val TEXT NOT NULL,
  outcome_key TEXT NOT NULL,
  outcome_val TEXT NOT NULL,
  support_count INTEGER NOT NULL DEFAULT 0,
  violation_count INTEGER NOT NULL DEFAULT 0,
  confidence REAL NOT NULL DEFAULT 0.5,
  derived_from TEXT NOT NULL DEFAULT '[]',
  last_confirmed_tau REAL
);

CREATE TABLE IF NOT EXISTS schema_stat (
  stream TEXT NOT NULL,
  stat_key TEXT NOT NULL,
  stat_val REAL NOT NULL,
  updates INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (stream, stat_key)
);

CREATE VIRTUAL TABLE IF NOT EXISTS episode_fts USING fts5(
  id UNINDEXED, text_content
);

CREATE TABLE IF NOT EXISTS cooccurrence (
  stream TEXT NOT NULL,
  pair_key TEXT NOT NULL,          -- 'subject_norm=<normalized subject>'
  count INTEGER NOT NULL DEFAULT 0,
  top_assoc TEXT NOT NULL DEFAULT '',   -- most-seen associated feature value
  assoc_count INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (stream, pair_key)
);

CREATE TABLE IF NOT EXISTS image_registry (
  bhash TEXT PRIMARY KEY,          -- sha256 of exact bytes
  phash TEXT,                      -- 64-bit dhash hex
  width INTEGER, height INTEGER,
  nbytes INTEGER,
  first_sender TEXT,
  classification TEXT DEFAULT 'pending',
  seen_count INTEGER NOT NULL DEFAULT 1,
  first_seen_wall TEXT
);

CREATE TABLE IF NOT EXISTS lu_objrel (
  id INTEGER PRIMARY KEY, name TEXT UNIQUE);
INSERT OR IGNORE INTO lu_objrel(name) VALUES
 ('contains'),('part-of'),('brand-of'),('advertises'),('belongs-to'),
 ('references'),('variant-of'),('made-of'),('located-in'),('associated-with'),
 ('created-by'),('preceded-by'),('carried');

-- ── object layer (H19/H20 + characteristic grounding hierarchy) ──────
CREATE TABLE IF NOT EXISTS lu_kind_object (
  id INTEGER PRIMARY KEY, name TEXT UNIQUE);
INSERT OR IGNORE INTO lu_kind_object(name) VALUES
 ('logo'),('signature'),('document'),('product'),('photo'),('scene'),
 ('chart'),('screenshot'),('device'),('place'),('entity'),('other');

CREATE TABLE IF NOT EXISTS lu_charlevel (
  id INTEGER PRIMARY KEY, name TEXT UNIQUE);
INSERT OR IGNORE INTO lu_charlevel(id,name) VALUES
 (1,'physical'),(2,'qualitative'),(3,'abstract');

CREATE TABLE IF NOT EXISTS object (
  id TEXT PRIMARY KEY,
  domain_id INTEGER REFERENCES domain(id),
  kind TEXT REFERENCES lu_kind_object(name),
  canonical_name TEXT,
  visual_phash TEXT,
  text_embed BLOB,
  first_seen_wall TEXT,
  last_seen_wall TEXT,
  first_seen_tau REAL,
  last_seen_tau REAL,
  salience REAL DEFAULT 0.5,
  status TEXT DEFAULT 'forming',    -- forming | stable | dormant
  last_renewal_tau REAL,            -- H-spec: last load-bearing renewal (TTL)
  -- multi-axial classification (borrowed: SUMO split + Wikidata multi-axis)
  class_materiality TEXT,           -- physical | abstract
  class_animacy     TEXT,           -- living | non-living (null if abstract)
  class_origin      TEXT,           -- natural | artifact (null if abstract)
  basic_level_name  TEXT            -- Rosch basic-level label (free text)
);

CREATE TABLE IF NOT EXISTS object_relation (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  subject_id TEXT REFERENCES object(id),
  predicate TEXT REFERENCES lu_objrel(name),
  object_id TEXT REFERENCES object(id),
  confidence REAL DEFAULT 0.5,
  provenance TEXT NOT NULL,          -- vlm-visual | deduced | stated
  evidence_episode TEXT,
  first_seen_wall TEXT,
  UNIQUE(subject_id, predicate, object_id, provenance)
);
CREATE INDEX IF NOT EXISTS objrel_sub ON object_relation(subject_id);
CREATE INDEX IF NOT EXISTS objrel_obj ON object_relation(object_id);
-- The identity hot path. get_or_create_object AND find_object both filter
-- (domain_id, kind, canonical_name), once per record at ingest and once per
-- event at gate time. Without this index every lookup scans the table:
-- measured 0.87ms at 5,000 objects, i.e. linear in objects, i.e. a 5-hour
-- ingest of 331k records that should take minutes. IF NOT EXISTS, so
-- pre-existing databases gain it on next open -- including the brain that
-- taught us it was missing, with no re-ingest.
CREATE INDEX IF NOT EXISTS obj_lookup
    ON object(domain_id, kind, canonical_name);
-- Range-and-key recall filters wall bounds; the tau indexes do not serve it.
CREATE INDEX IF NOT EXISTS ep_wall ON episode(wall);

CREATE TABLE IF NOT EXISTS object_sighting (
  episode_id TEXT,
  object_id TEXT REFERENCES object(id),
  channel TEXT,                     -- visual | textual | doc-hash | audio
  confidence REAL,
  PRIMARY KEY (episode_id, object_id, channel)
);

CREATE TABLE IF NOT EXISTS object_characteristic (
  object_id TEXT REFERENCES object(id),
  level INTEGER REFERENCES lu_charlevel(id),
  dimension TEXT NOT NULL,
  val_scalar REAL,
  val_range_lo REAL, val_range_hi REAL,
  val_ordinal INTEGER,
  val_symbol TEXT,
  val_embed BLOB,
  comparator TEXT DEFAULT 'is-a',
  confidence REAL DEFAULT 0.5,
  provenance TEXT DEFAULT 'vlm-estimated',
  valid_tau REAL,
  PRIMARY KEY (object_id, level, dimension, val_symbol, val_scalar)
);

CREATE TABLE IF NOT EXISTS cooccur_assoc (
  stream TEXT NOT NULL,
  pair_key TEXT NOT NULL,
  assoc_val TEXT NOT NULL,
  n INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (stream, pair_key, assoc_val)
);

CREATE TABLE IF NOT EXISTS residue (
  episode_id TEXT PRIMARY KEY,
  usage_count INTEGER NOT NULL,
  persons_json TEXT NOT NULL,
  anchor_edges INTEGER NOT NULL
);
"""


class SQLiteStore:
    # PRAGMA synchronous values. `full` is the default on purpose: a brain is
    # the primary record and archival profiles promise never to forget, so a
    # crash must not cost recent commits. `normal` trades that for throughput
    # and is only coherent under WAL.
    _SYNC: ClassVar[dict[str, int]] = {"full": 2, "normal": 1}
    _EPISODE_COLUMNS = frozenset({
        "stream", "domain_id", "kind", "wall", "mono", "tau",
        "persons_json", "subject_norm", "salience", "tier", "strength",
        "provenance", "fuzz_lo", "fuzz_hi", "precision_src", "is_anchor",
        "features_json", "level", "body_embed", "body_text",
    })

    def __init__(self, path: str = ":memory:", *,
                 durability: str = "full") -> None:
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self._in_batch = False
        self._rules_cache: dict[int, list[dict]] = {}
        self._person_cache: dict[str, dict | None] = {}
        self._stream_cache: dict[str, dict | None] = {}
        self._set_durability(durability)
        self.conn.executescript(_DDL)
        self._migrate()
        self._commit()

    def _set_durability(self, durability: str) -> None:
        """Set PRAGMA synchronous for this connection.

        synchronous is per-connection and is NOT persisted in the file, unlike
        journal_mode. Tuning it once via a CLI therefore evaporates the moment
        any process opens the store -- which is how a brain silently sits at
        the SQLite default while its operator believes it was tuned. It has to
        be set in code, at open, every time.

        `normal` implies WAL: the pairing is what makes skipping the per-COMMIT
        fsync survivable, so opting in enables WAL rather than refusing.
        """
        if durability not in self._SYNC:
            raise ValueError(
                f"durability must be one of {sorted(self._SYNC)}, "
                f"got {durability!r}")
        if durability == "normal":
            mode = str(self.conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            if mode != "wal":
                self.conn.execute("PRAGMA journal_mode=WAL")
                mode = str(self.conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
                if mode != "wal":
                    raise ValueError(
                        f"durability='normal' needs WAL, this store stayed {mode!r}")
        self.conn.execute(f"PRAGMA synchronous={self._SYNC[durability]}")
        self.durability = durability

    def _migrate(self) -> None:
        """Lightweight additive migrations for pre-existing databases."""
        self.conn.execute(
            "INSERT OR IGNORE INTO meta(k,v) VALUES('brain_version','1')")
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(episode)")}
        ocols = {r[1] for r in self.conn.execute("PRAGMA table_info(object)")}
        dcols = {r[1] for r in self.conn.execute("PRAGMA table_info(domain)")}
        scols = {r[1] for r in self.conn.execute("PRAGMA table_info(stream)")}
        if "retention_profile" not in dcols:
            self.conn.execute(
                "ALTER TABLE domain ADD COLUMN retention_profile TEXT")
        # `last_event_wall` was added to the stream DDL without a migration, so
        # every database created before it lacks the column -- and
        # `set_stream_time` writes it on EVERY event, so ingest into any
        # existing brain died with "no such column: last_event_wall". Found by
        # running `positronic consolidate` against the live brain, not by
        # reading the code: all five live brains were affected.
        if "last_event_wall" not in scols:
            self.conn.execute(
                "ALTER TABLE stream ADD COLUMN last_event_wall REAL")
        for col, decl in (("class_materiality", "TEXT"),
                          ("class_animacy", "TEXT"),
                          ("class_origin", "TEXT"),
                          ("basic_level_name", "TEXT"),
                          ("last_seen_tau", "REAL"),
                          ("last_renewal_tau", "REAL")):
            if col not in ocols:
                self.conn.execute(f"ALTER TABLE object ADD COLUMN {col} {decl}")
        if "body_embed" not in cols:
            self.conn.execute("ALTER TABLE episode ADD COLUMN body_embed BLOB")
            self.conn.execute("ALTER TABLE episode ADD COLUMN body_text TEXT")
        has_fts = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name='episode_fts'").fetchone()
        if not has_fts:
            self.conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS episode_fts USING fts5("
                "id UNINDEXED, text_content)")
        # The message_id dedup probe (ops.ingest._dup_result and any
        # idempotent ingest) is an equality on a JSON path — without this
        # expression index every probe is a full table scan. Measured on a
        # 191k-episode brain: 1.2s to build once, and the CVE re-ingest
        # validation went from write-bound 106.6/s to 3,513.9/s on the
        # probe-only pass.
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS ep_msgid ON episode("
            "json_extract(features_json,'$.message_id'))")
        # Ensure lookup tables include runtime kinds/predicates written by
        # engine.py and ingest.py so PRAGMA foreign_keys=ON stays valid on
        # pre-existing databases too.
        self.conn.execute(
            "INSERT OR IGNORE INTO lu_kind_object(name) VALUES('entity')")
        self.conn.execute(
            "INSERT OR IGNORE INTO lu_objrel(name) VALUES('carried')")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _commit(self) -> None:
        if not self._in_batch:
            self.conn.commit()

    def begin_batch(self) -> None:
        self._in_batch = True
        if not self.conn.in_transaction:
            self.conn.execute("BEGIN")

    def commit_batch(self) -> None:
        self._in_batch = False
        self.conn.commit()

    def rollback_batch(self) -> None:
        self._in_batch = False
        if self.conn.in_transaction:
            self.conn.rollback()

    def invalidate_caches(self) -> None:
        self._rules_cache.clear()
        self._person_cache.clear()
        self._stream_cache.clear()

    # -- registry ----------------------------------------------------------
    def ensure_default_domain(self) -> int:
        r = self.conn.execute(
            "SELECT id FROM domain WHERE name='default'").fetchone()
        if r:
            return int(r["id"])
        cur = self.conn.execute(
            "INSERT INTO domain(name,created_wall) VALUES('default',?)",
            (datetime.now(timezone.utc).isoformat(),))
        self._commit()
        return int(cur.lastrowid)

    def register_domain(self, name: str, threshold: float | None = None,
                        burst_threshold: float | None = None) -> int:
        self.conn.execute(
            "INSERT INTO domain(name,created_wall,threshold,burst_threshold) "
            "VALUES(?,?,?,?) ON CONFLICT(name) DO NOTHING",
            (name, datetime.now(timezone.utc).isoformat(), threshold, burst_threshold))
        self._commit()
        r = self.conn.execute("SELECT id FROM domain WHERE name=?",
                              (name,)).fetchone()
        return int(r["id"])

    def set_domain_retention(self, domain_id: int, profile: str) -> None:
        self.conn.execute(
            "UPDATE domain SET retention_profile=? WHERE id=?",
            (profile, domain_id))
        self._commit()
        self._stream_cache.clear()
        self._domain_cache = getattr(self, "_domain_cache", {})
        self._domain_cache.pop(domain_id, None)

    def get_domain_id(self, name: str):
        r = self.conn.execute("SELECT id FROM domain WHERE name=?",
                              (name,)).fetchone()
        return int(r["id"]) if r else None

    def get_domain(self, domain_id: int) -> dict | None:
        r = self.conn.execute("SELECT * FROM domain WHERE id=?",
                              (domain_id,)).fetchone()
        return dict(r) if r else None

    def attach_stream(self, stream: str, domain_id: int) -> None:
        self.conn.execute(
            "INSERT INTO stream(stream,domain_id) VALUES(?,?) "
            "ON CONFLICT(stream) DO UPDATE SET domain_id=excluded.domain_id",
            (stream, domain_id))
        self._commit()
        self._stream_cache.pop(stream, None)

    def get_stream(self, stream: str) -> dict | None:
        if stream in self._stream_cache:
            return self._stream_cache[stream]
        r = self.conn.execute("SELECT * FROM stream WHERE stream=?",
                              (stream,)).fetchone()
        row = dict(r) if r else None
        self._stream_cache[stream] = row
        return row

    # -- person lifecycle ---------------------------------------------------
    def get_person(self, pid: str) -> dict | None:
        if pid in self._person_cache:
            return self._person_cache[pid]
        r = self.conn.execute("SELECT * FROM person WHERE pid=?",
                              (pid,)).fetchone()
        row = dict(r) if r else None
        self._person_cache[pid] = row
        return row

    def register_person(self, pid: str, *, auto: bool,
                        tau: float, wall: datetime,
                        key_ref: str | None = None) -> dict:
        self.conn.execute(
            "INSERT OR IGNORE INTO person(pid,key_ref,first_seen_wall,"
            "first_seen_tau,last_seen_tau,auto_registered) VALUES(?,?,?,?,?,?)",
            (pid, key_ref, wall.isoformat(), tau, tau, int(auto)))
        self._commit()
        self._person_cache.pop(pid, None)
        return self.get_person(pid)  # type: ignore[return-value]

    def touch_person(self, pid: str, tau: float) -> None:
        self.conn.execute(
            "UPDATE person SET last_seen_tau=? WHERE pid=?", (tau, pid))
        self._commit()
        self._person_cache.pop(pid, None)

    def set_person_weight(self, pid: str, weight: float) -> None:
        self.conn.execute("UPDATE person SET weight=? WHERE pid=?",
                          (weight, pid))
        self._commit()
        self._person_cache.pop(pid, None)

    def honor_persons(self, pids, *, weight: float = 0.01) -> None:
        """Credit `pids` with evidence that they matter.

        `weight` is the per-call increment, scaled by the caller (retrieval
        rank), not a target value. Additive and bounded by 1.0, so repeated
        retrieval saturates rather than running away.

        This is the only writer of `weight` on the ingest path. Decay back
        toward the prior lives in `decay_person_weights`, because a credit
        that never faded would make every once-recalled correspondent
        permanently important.
        """
        bump = float(weight)
        if bump <= 0:
            return
        init_weight = min(1.0, 0.5 + bump)
        touched = False
        for pid in pids or ():
            self.conn.execute(
                "INSERT INTO person(pid,weight) VALUES(?, ?) "
                "ON CONFLICT(pid) DO UPDATE SET weight="
                "MIN(1.0, weight + ?)", (pid, init_weight, bump))
            self._person_cache.pop(pid, None)
            touched = True
        if touched:
            self._commit()

    def decay_person_weights(self, *, rate: float = 0.01) -> int:
        """Regression toward the 0.5 prior, for people with no new evidence.

        Memory that is never recalled again should stop asserting that it
        matters. Returns the number of people moved off the prior.
        """
        cur = self.conn.execute(
            "UPDATE person SET weight = 0.5 + (weight - 0.5) * ? "
            "WHERE weight <> 0.5", (max(0.0, min(1.0, 1.0 - rate)),))
        moved = cur.rowcount or 0
        if moved:
            self._commit()
            self._person_cache.clear()
        return moved

    def bump_miss_cost(self, pid: str) -> None:
        self.conn.execute(
            "UPDATE person SET miss_costs=miss_costs+1, "
            "weight=MIN(1.0, weight+0.05) WHERE pid=?", (pid,))
        self._commit()
        self._person_cache.pop(pid, None)

    # -- tau / mono ---------------------------------------------------------
    def stream_time(self, stream: str) -> tuple[float, int]:
        r = self.conn.execute("SELECT tau,mono FROM stream WHERE stream=?",
                              (stream,)).fetchone()
        return (float(r["tau"]), int(r["mono"])) if r else (0.0, 0)

    def set_stream_time(self, stream: str, tau: float, mono: int,
                         wall: float | None = None) -> None:
        self.conn.execute(
            "UPDATE stream SET tau=?, mono=?, "
            "last_event_wall=COALESCE(?, last_event_wall) WHERE stream=?",
            (tau, mono, wall, stream))
        self._commit()
        cached = self._stream_cache.get(stream)
        if cached is not None:
            cached["tau"] = tau
            cached["mono"] = mono
            if wall is not None:
                cached["last_event_wall"] = wall

    def iter_stream_times(self):
        """(stream, tau) for every stream. Used by idle accrual."""
        for r in self.conn.execute("SELECT stream, tau FROM stream"):
            yield r["stream"], float(r["tau"])

    def stream_last_event_wall(self, stream: str) -> float | None:
        r = self.conn.execute(
            "SELECT last_event_wall FROM stream WHERE stream=?",
            (stream,)).fetchone()
        if not r or r["last_event_wall"] is None:
            return None
        return float(r["last_event_wall"])

    def idle_seconds(self, stream: str, wall_now: float) -> float:
        """Seconds of silence on this stream, measured to `wall_now`.

        Clamped at zero: a wall_now earlier than the last event (replaying
        history, backdating) must not credit time that has not happened.
        """
        last = self.stream_last_event_wall(stream)
        if last is None:
            return 0.0
        return max(0.0, float(wall_now) - last)

    # -- episodes ------------------------------------------------------------
    def insert_episode(self, rec: EpisodeRecord, domain_id: int) -> None:
        self.conn.execute(
            """INSERT INTO episode(id,stream,domain_id,kind,wall,mono,tau,
               persons_json,subject_norm,salience,tier,strength,provenance,
               fuzz_lo,fuzz_hi,precision_src,is_anchor,features_json,level)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (str(rec.id), rec.stream, domain_id, rec.kind, rec.wall.isoformat(),
             rec.mono, rec.tau, json.dumps(rec.persons), rec.subject_norm,
             rec.salience, rec.tier.value, rec.strength, rec.provenance.value,
             rec.fuzz_lo.isoformat() if rec.fuzz_lo else None,
             rec.fuzz_hi.isoformat() if rec.fuzz_hi else None,
             rec.precision_src, int(rec.is_anchor),
             json.dumps(rec.features), "event"))
        self._commit()

    def update_episode(self, episode_id: str, **cols: object) -> None:
        if not cols:
            return
        bad = sorted(set(cols) - self._EPISODE_COLUMNS)
        if bad:
            raise ValueError(f"unknown episode column(s): {bad}")
        sets = ", ".join(f"{k}=?" for k in cols)
        self.conn.execute(f"UPDATE episode SET {sets} WHERE id=?",
                          (*cols.values(), episode_id))
        self._commit()

    def count_episodes(self) -> int:
        r = self.conn.execute(
            "SELECT COUNT(*) c FROM episode WHERE level='event'").fetchone()
        return int(r["c"])

    def get_episode(self, episode_id: str | uuid.UUID) -> EpisodeRecord | None:
        r = self.conn.execute("SELECT * FROM episode WHERE id=?",
                              (str(episode_id),)).fetchone()
        if not r:
            return None
        return EpisodeRecord(
            id=uuid.UUID(r["id"]), stream=r["stream"],
            domain_id=r["domain_id"], kind=r["kind"],
            wall=datetime.fromisoformat(r["wall"]), mono=r["mono"],
            tau=r["tau"], persons=json.loads(r["persons_json"]),
            subject_norm=r["subject_norm"], salience=r["salience"],
            tier=Tier(r["tier"]), strength=r["strength"],
            provenance=Provenance(r["provenance"]),
            fuzz_lo=_dt(r["fuzz_lo"]), fuzz_hi=_dt(r["fuzz_hi"]),
            precision_src=r["precision_src"], is_anchor=bool(r["is_anchor"]),
            features=json.loads(r["features_json"]))


    def iter_episodes(self, level: str = "event", *,
                      ordered: bool = False) -> list[EpisodeRecord]:
        """Episodes at `level`, optionally in tau order.

        `ordered=True` matters for any pass where one episode must be judged
        against an EARLIER one -- dedup keeps the original and demotes the
        copy, so which of a pair survives is decided by order. Table order
        is insertion order in practice, which is not tau order once
        backdated or replayed input arrives, and picking the wrong survivor
        is silently wrong rather than loudly wrong.
        """
        sql = "SELECT * FROM episode WHERE level=?"
        if ordered:
            sql += " ORDER BY tau, wall"
        rows = self.conn.execute(sql, (level,)).fetchall()
        out = []
        for r in rows:
            out.append(EpisodeRecord(
                id=uuid.UUID(r["id"]), stream=r["stream"],
                domain_id=r["domain_id"], kind=r["kind"],
                wall=datetime.fromisoformat(r["wall"]), mono=r["mono"],
                tau=r["tau"], persons=json.loads(r["persons_json"]),
                subject_norm=r["subject_norm"], salience=r["salience"],
                tier=Tier(r["tier"]), strength=r["strength"],
                provenance=Provenance(r["provenance"]),
                fuzz_lo=_dt(r["fuzz_lo"]), fuzz_hi=_dt(r["fuzz_hi"]),
                precision_src=r["precision_src"],
                is_anchor=bool(r["is_anchor"]),
                features=json.loads(r["features_json"])))
        return out

    # -- rules ---------------------------------------------------------------
    def upsert_rule(self, domain_id: int, key: str, val: str,
                    outcome_key: str, outcome_val: str,
                    rule_id: str | None = None) -> str:
        rid = rule_id or uuid.uuid4().hex[:12]
        self.conn.execute(
            "INSERT OR IGNORE INTO causal_rule(id,domain_id,antecedent_key,"
            "antecedent_val,outcome_key,outcome_val) VALUES(?,?,?,?,?,?)",
            (rid, domain_id, key, val, outcome_key, outcome_val))
        self._commit()
        self._rules_cache.pop(domain_id, None)
        return rid

    def active_rules(self, domain_id: int) -> list[dict]:
        cached = self._rules_cache.get(domain_id)
        if cached is not None:
            return cached
        rows = self.conn.execute(
            "SELECT * FROM causal_rule WHERE domain_id=?",
            (domain_id,)).fetchall()
        out = [dict(r) for r in rows]
        self._rules_cache[domain_id] = out
        return out

    def grade_rule(self, rule_id: str, *, matched: bool) -> dict:
        col = ("support_count", "violation_count")[not matched]
        # Add-one (Laplace) smoothing, evaluated against the POST-update row.
        # Two defects fixed:
        #  * SQLite evaluates every SET expression against the pre-update row,
        #    so the old confidence lagged one event behind the counts. The
        #    numerator therefore carries the increment itself: +2 when a
        #    support is added (it lands in the numerator as well), +1 when a
        #    violation is (it lands only in the denominator).
        #  * Unsmoothed, a rule with no evidence scored confidence 0.0 -- an
        #    unproven belief reading as maximally distrusted, which the gate
        #    now acts on. With add-one, no evidence is 0.5 (matching the
        #    column default) and 200 violations with no support decay to
        #    1/203 rather than 0.
        num = "support_count+2.0" if matched else "support_count+1.0"
        self.conn.execute(
            f"UPDATE causal_rule SET {col}={col}+1, "
            f"confidence=CAST({num} AS REAL)/"
            "(support_count+violation_count+3.0) WHERE id=?", (rule_id,))
        self._commit()
        r = self.conn.execute("SELECT * FROM causal_rule WHERE id=?",
                              (rule_id,)).fetchone()
        if not r:
            raise KeyError(f"unknown rule_id: {rule_id}")
        self._rules_cache.pop(int(r["domain_id"]), None)
        return dict(r)

    # -- misc ------------------------------------------------------------------
    def bump_schema_stat(self, stream: str, key: str, val: float = 1.0) -> None:
        self.conn.execute(
            "INSERT INTO schema_stat(stream,stat_key,stat_val,updates) "
            "VALUES(?,?,?,1) ON CONFLICT(stream,stat_key) DO UPDATE SET "
            "stat_val=stat_val+excluded.stat_val, updates=updates+1",
            (stream, key, val))
        self._commit()

    def set_embedding(self, episode_id: str, vec: list[float]) -> None:
        self.conn.execute(
            "UPDATE episode SET body_embed=? WHERE id=?",
            (struct.pack(f"<{len(vec)}f", *vec), episode_id))
        self._commit()

    def embedding_ids(self, stream: str | None = None) -> set[str]:
        """IDs of episodes carrying a stored embedding (no BLOB decode)."""
        if stream is not None:
            rows = self.conn.execute(
                "SELECT id FROM episode WHERE body_embed IS NOT NULL "
                "AND stream=?", (stream,)).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT id FROM episode WHERE body_embed IS NOT NULL"
            ).fetchall()
        return {str(r[0]) for r in rows}

    def iter_embeddings(self, ids: list[str] | set[str] | None = None
                        ) -> list[tuple[str, list[float]]]:
        out = []
        if ids is not None:
            id_list = list(ids)
            if not id_list:
                return []
            # Chunk to stay well under SQLite's parameter limit.
            for i in range(0, len(id_list), 500):
                chunk = id_list[i:i + 500]
                q = ("SELECT id, body_embed FROM episode "
                     "WHERE body_embed IS NOT NULL AND id IN "
                     f"({','.join('?' * len(chunk))})")
                for r in self.conn.execute(q, tuple(chunk)):
                    n = len(r["body_embed"]) // 4
                    vec = list(struct.unpack(f"<{n}f", r["body_embed"]))
                    out.append((r["id"], vec))
            return out
        for r in self.conn.execute(
                "SELECT id, body_embed FROM episode "
                "WHERE body_embed IS NOT NULL"):
            n = len(r["body_embed"]) // 4
            vec = list(struct.unpack(f"<{n}f", r["body_embed"]))
            out.append((r["id"], vec))
        return out

    def fts_upsert(self, episode_id: str, text: str) -> None:
        self.conn.execute("DELETE FROM episode_fts WHERE id=?", (episode_id,))
        self.conn.execute(
            "INSERT INTO episode_fts(id,text_content) VALUES(?,?)",
            (episode_id, text))
        self._commit()

    def delete_episode(self, episode_id: str) -> bool:
        """Delete one episode + its FTS row + sightings + edges + residue.

        Returns True when a row existed. (Prune never deletes — it only
        re-levels — so this is the single delete path.)
        """
        cur = self.conn.execute("DELETE FROM episode WHERE id=?",
                                (episode_id,))
        self.conn.execute("DELETE FROM episode_fts WHERE id=?",
                          (episode_id,))
        self.conn.execute(
            "DELETE FROM object_sighting WHERE episode_id=?", (episode_id,))
        self.conn.execute(
            "DELETE FROM anchor_edge WHERE episode_id=? OR anchor_id=?",
            (episode_id, episode_id))
        self.conn.execute(
            "DELETE FROM residue WHERE episode_id=?", (episode_id,))
        self._commit()
        return cur.rowcount > 0

    def recent_candidates(self, k: int = 24,
                          stream: str | None = None) -> list[str]:
        """Recent non-empty live episodes for the recency channel (indexed)."""
        q = ("SELECT id FROM episode WHERE level='event' "
             "AND COALESCE(subject_norm,'') != '' "
             "AND json_extract(features_json,'$.superseded_by') IS NULL ")
        args: list = []
        if stream:
            q += "AND stream=? "
            args.append(stream)
        q += "ORDER BY tau DESC LIMIT ?"
        rows = self.conn.execute(q, (*args, k)).fetchall()
        return [r[0] for r in rows]

    def stream_neighbors(self, episode_id: str, window: int) -> list[str]:
        """τ-adjacent live episodes (same stream) around an episode, ±window.

        Per-message chunking splits a fact from its context; this reunites the
        premise and answer messages by returning the closest `window` episodes
        before and after in the stream's τ order.
        """
        row = self.conn.execute(
            "SELECT stream, tau FROM episode WHERE id=?",
            (episode_id,)).fetchone()
        if not row:
            return []
        stream, tau = row["stream"], row["tau"]
        live = ("AND level='event' "
                "AND json_extract(features_json,'$.superseded_by') IS NULL ")
        before = self.conn.execute(
            f"SELECT id FROM episode WHERE stream=? AND tau < ? {live}"
            "ORDER BY tau DESC LIMIT ?", (stream, tau, window)).fetchall()
        after = self.conn.execute(
            f"SELECT id FROM episode WHERE stream=? AND tau > ? {live}"
            "ORDER BY tau ASC LIMIT ?", (stream, tau, window)).fetchall()
        ids = [r[0] for r in reversed(before)] + [episode_id] + \
              [r[0] for r in after]
        return ids

    def fts_search(self, query: str, k: int = 8,
                   kind: str | None = None,
                   stream: str | None = None) -> list[str]:
        # Superseded episodes (features_json.superseded_by set by dedup
        # reconciliation) are archival history, not retrievable content:
        # they must never spend a pool slot on a dead copy.
        conds = ["episode_fts MATCH ?",
                 "json_extract(e.features_json,'$.superseded_by') IS NULL"]
        args: list = [query]
        if kind:
            conds.append("e.kind = ?")
            args.append(kind)
        if stream:
            conds.append("e.stream = ?")
            args.append(stream)
        sql = ("SELECT f.id FROM episode_fts f "
               "JOIN episode e ON e.id = f.id "
               f"WHERE {' AND '.join(conds)} "
               "ORDER BY rank LIMIT ?")
        args.append(k)
        try:
            rows = self.conn.execute(sql, tuple(args)).fetchall()
        except sqlite3.Error:
            return []
        return [r["id"] for r in rows]

    def superseded_ids(self, ids: list[str]) -> set[str]:
        """Which of these episodes are marked superseded (dedup reconcile)."""
        if not ids:
            return set()
        marks = self.conn.execute(
            "SELECT id FROM episode WHERE id IN "
            f"({','.join('?' * len(ids))}) "
            "AND json_extract(features_json,'$.superseded_by') IS NOT NULL",
            tuple(ids)).fetchall()
        return {r[0] for r in marks}

    def bump_cooccurrence(self, stream: str, pair_key: str,
                          assoc_val: str) -> tuple[int, str, int]:
        """Count pair occurrences and per-association votes.
        Returns (total_pair_count, best_assoc_val, best_assoc_n)."""
        self.conn.execute(
            "INSERT INTO cooccurrence(stream,pair_key,count,top_assoc,"
            "assoc_count) VALUES(?,?,1,'',0) "
            "ON CONFLICT(stream,pair_key) DO UPDATE SET count=count+1",
            (stream, pair_key))
        self.conn.execute(
            "INSERT INTO cooccur_assoc(stream,pair_key,assoc_val,n) "
            "VALUES(?,?,?,1) ON CONFLICT(stream,pair_key,assoc_val) "
            "DO UPDATE SET n=n+1", (stream, pair_key, assoc_val))
        r = self.conn.execute(
            "SELECT count FROM cooccurrence WHERE stream=? AND pair_key=?",
            (stream, pair_key)).fetchone()
        best = self.conn.execute(
            "SELECT assoc_val, n FROM cooccur_assoc WHERE stream=? AND "
            "pair_key=? ORDER BY n DESC LIMIT 1",
            (stream, pair_key)).fetchone()
        self._commit()
        return (int(r["count"]),
                best["assoc_val"] if best else "",
                int(best["n"]) if best else 0)

    def iter_cooccurrences(self, stream: str, min_count: int):
        rows = self.conn.execute(
            "SELECT pair_key, count FROM cooccurrence "
            "WHERE stream=? AND count>=? ORDER BY count DESC",
            (stream, min_count)).fetchall()
        return [dict(r) for r in rows]

    # -- object layer --------------------------------------------------------
    def upsert_object(self, *, domain_id: int, kind: str,
                      canonical_name: str | None, visual_phash: str | None,
                      wall: datetime, tau: float,
                      class_materiality: str | None = None,
                      class_animacy: str | None = None,
                      class_origin: str | None = None,
                      basic_level_name: str | None = None) -> str:
        oid = uuid.uuid4().hex[:12]
        self.conn.execute(
            "INSERT INTO object(id,domain_id,kind,canonical_name,"
            "visual_phash,first_seen_wall,last_seen_wall,first_seen_tau,"
            "salience,status,class_materiality,class_animacy,class_origin,"
            "basic_level_name) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (oid, domain_id, kind, canonical_name, visual_phash,
             wall.isoformat(), wall.isoformat(), tau, 0.5, "forming",
             class_materiality, class_animacy, class_origin,
             basic_level_name))
        self._commit()
        return oid

    def add_object_characteristic(self, object_id: str, level: int,
                                  dimension: str, *,
                                  val_scalar: float | None = None,
                                  val_symbol: str | None = None,
                                  confidence: float = 0.5,
                                  provenance: str = "vlm-estimated",
                                  valid_tau: float | None = None) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO object_characteristic(object_id,level,"
            "dimension,val_scalar,val_symbol,confidence,provenance,valid_tau)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (object_id, level, dimension, val_scalar, val_symbol,
             confidence, provenance, valid_tau))
        self._commit()

    def get_object_full(self, object_id: str) -> dict | None:
        o = self.conn.execute("SELECT * FROM object WHERE id=?",
                              (object_id,)).fetchone()
        if not o:
            return None
        chars = [dict(r) for r in self.conn.execute(
            "SELECT * FROM object_characteristic WHERE object_id=?",
            (object_id,)).fetchall()]
        return {"object": dict(o), "characteristics": chars}

    def get_or_create_object(self, *, domain_id: int, kind: str,
                             canonical_name: str | None, wall: datetime,
                             tau: float, phash: str | None = None) -> str:
        """Dedupe by (kind, canonical_name) so relations converge on one node."""
        row = self.conn.execute(
            "SELECT id FROM object WHERE domain_id=? AND kind=? AND "
            "canonical_name IS ?", (domain_id, kind,
                                    canonical_name)).fetchone()
        if row:
            return str(row["id"])
        oid = uuid.uuid4().hex[:12]
        self.conn.execute(
            "INSERT INTO object(id,domain_id,kind,canonical_name,"
            "visual_phash,first_seen_wall,last_seen_wall,first_seen_tau,"
            "salience,status) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (oid, domain_id, kind, canonical_name, phash,
             wall.isoformat(), wall.isoformat(), tau, 0.5, "forming"))
        self._commit()
        return oid

    def add_object_relation(self, *, subject_id: str, predicate: str,
                            object_id: str, provenance: str,
                            confidence: float = 0.5,
                            evidence_episode: str | None = None) -> int | None:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO object_relation(subject_id,predicate,"
            "object_id,confidence,provenance,evidence_episode,"
            "first_seen_wall) VALUES(?,?,?,?,?,?,?)",
            (subject_id, predicate, object_id, confidence, provenance,
             evidence_episode, datetime.now(timezone.utc).isoformat()))
        self._commit()
        return cur.lastrowid if cur.rowcount else None

    def object_graph(self, root_id: str, depth: int = 2) -> dict:
        """Neighborhood walk: nodes + typed edges up to depth."""
        nodes, edges = {}, []
        frontier = [root_id]
        seen_edges = set()
        for _ in range(depth):
            nxt = []
            for nid in frontier:
                if nid in nodes:
                    continue
                r = self.conn.execute("SELECT * FROM object WHERE id=?",
                                      (nid,)).fetchone()
                if r:
                    nodes[str(r["id"])] = dict(r)
                rows = self.conn.execute(
                    "SELECT * FROM object_relation WHERE subject_id=? "
                    "OR object_id=?", (nid, nid)).fetchall()
                for rel in rows:
                    key = (rel["subject_id"], rel["predicate"],
                           rel["object_id"])
                    if key not in seen_edges:
                        seen_edges.add(key)
                        edges.append(dict(rel))
                    other = (rel["object_id"]
                             if rel["subject_id"] == nid
                             else rel["subject_id"])
                    if other not in nodes:
                        nxt.append(other)
            frontier = nxt
        return {"nodes": list(nodes.values()), "edges": edges}

    def link_sighting(self, episode_id: str, object_id: str,
                      channel: str, confidence: float = 0.9) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO object_sighting(episode_id,object_id,"
            "channel,confidence) VALUES(?,?,?,?)",
            (episode_id, object_id, channel, confidence))
        self._commit()

    def find_object(self, *, domain_id: int, kind: str,
                      canonical_name: str | None) -> dict | None:
        r = self.conn.execute(
            "SELECT * FROM object WHERE domain_id=? AND kind=? AND "
            "canonical_name IS ?", (domain_id, kind, canonical_name)).fetchone()
        return dict(r) if r else None

    def bump_object_salience(self, object_id: str, amount: float = 0.05,
                             cap: float = 1.0) -> None:
        """Credit an object with evidence that it matters: an episode encoded
        through it. Additive and capped, the same shape as honor_persons, so
        repeated encoding saturates rather than running away."""
        if amount <= 0:
            return
        self.conn.execute(
            "UPDATE object SET salience=MIN(?, salience + ?) WHERE id=?",
            (cap, amount, object_id))
        self._commit()

    def object_ids_for_refs(self, *, domain_id: int,
                            refs) -> list[str]:
        """Resolve stored `kind:canonical` refs to object ids in one query.

        Retrieval-time lookup for honor/fusion paths. One round trip, not one
        per episode -- the prune work showed what per-episode queries cost.
        """
        refs = list(refs or ())
        if not refs:
            return []
        kinds, canons = [], []
        for r in refs:
            k, _, c = r.partition(":")
            kinds.append(k)
            canons.append(c)
        rows = self.conn.execute(
            "SELECT id, kind, canonical_name FROM object "
            "WHERE domain_id=? AND kind IN ({k}) AND canonical_name IN ({c})"
            .format(k=",".join("?" * len(kinds)),
                    c=",".join("?" * len(canons))),
            (domain_id, *kinds, *canons)).fetchall()
        want = set(refs)
        return [str(r["id"]) for r in rows
                if f"{r['kind']}:{r['canonical_name']}" in want]

    def episodes_for_objects(self, *, domain_id: int, refs,
                                 limit: int = 100,
                                 since: str | None = None,
                                 until: str | None = None,
                                 newest_first: bool = True) -> list[str]:
        """Episode ids seen through the named objects.

        The object-identity retrieval channel: a cue naming a message gets
        every episode of that message's life, with zero text overlap required.
        This is the query the whole message axis exists to answer.

        `since`/`until` are ISO wall bounds ("Tuesday afternoon" is a range,
        not a ranking). Newest-first is the default because recall serves the
        recent past; ingestion-time walks pass newest_first=False for
        chronological replay.
        """
        oids = self.object_ids_for_refs(domain_id=domain_id, refs=refs)
        if not oids:
            return []
        q = ("SELECT DISTINCT g.episode_id FROM object_sighting g "
             "JOIN episode e ON e.id = g.episode_id "
             "WHERE g.object_id IN ({o})".format(o=",".join("?" * len(oids))))
        args: list = list(oids)
        if since is not None:
            q += " AND e.wall >= ?"
            args.append(since)
        if until is not None:
            q += " AND e.wall <= ?"
            args.append(until)
        q += " ORDER BY e.wall DESC LIMIT ?" if newest_first else \
            " ORDER BY e.wall ASC LIMIT ?"
        args.append(limit)
        rows = self.conn.execute(q, args).fetchall()
        return [str(r[0]) for r in rows]

    def episodes_in_range(self, *, stream: str | None = None,
                            domain_id: int | None = None,
                            since: str | None = None,
                            until: str | None = None,
                            limit: int = 1000) -> list[str]:
        """Episode ids in a wall-clock window, oldest first.

        Range-and-key first, similarity second: four of the six log motives
        open with a time window, and a window is a bound, not a ranking.
        Oldest-first because a window is read as a narrative, and a narrative
        starts at the beginning.
        """
        q = "SELECT id FROM episode WHERE level='event'"
        args: list = []
        if stream is not None:
            q += " AND stream=?"
            args.append(stream)
        if domain_id is not None:
            q += " AND domain_id=?"
            args.append(domain_id)
        if since is not None:
            q += " AND wall >= ?"
            args.append(since)
        if until is not None:
            q += " AND wall <= ?"
            args.append(until)
        q += " ORDER BY wall ASC LIMIT ?"
        args.append(limit)
        return [str(r[0]) for r in self.conn.execute(q, args).fetchall()]

    def all_object_domains(self) -> list[int]:
        rows = self.conn.execute(
            "SELECT DISTINCT domain_id FROM object").fetchall()
        return [int(r[0]) for r in rows]

    def carried_counterparts(self, object_id: str) -> dict:
        """Both ends of the handoff, for the "what happened" answer.

        Returns {"carried_by": [...], "carried": [...]} as object rows: for a
        message, the sessions that handled it; for a session, the messages it
        handled. The predicate is fixed because it is the only relation the
        store writes so far; when a second predicate exists this grows a
        parameter instead of a second method.
        """
        by = self.conn.execute(
            "SELECT o.* FROM object_relation r JOIN object o "
            "ON o.id = r.subject_id "
            "WHERE r.object_id=? AND r.predicate='carried'",
            (object_id,)).fetchall()
        mine = self.conn.execute(
            "SELECT o.* FROM object_relation r JOIN object o "
            "ON o.id = r.object_id "
            "WHERE r.subject_id=? AND r.predicate='carried'",
            (object_id,)).fetchall()
        return {"carried_by": [dict(r) for r in by],
                "carried": [dict(r) for r in mine]}

    def honor_objects(self, object_ids, *, weight: float = 0.01) -> None:
        """Retrieval credit for objects, mirroring honor_persons."""
        bump = float(weight)
        if bump <= 0:
            return
        for oid in object_ids or ():
            self.conn.execute(
                "UPDATE object SET salience=MIN(1.0, salience + ?) "
                "WHERE id=?", (bump, oid))
        self._commit()

    def decay_object_salience(self, *, rate: float = 0.01) -> int:
        """Regression toward the 0.5 prior, mirroring decay_person_weights.

        Runs on the prune pass. A credit that never faded would make every
        once-busy session permanently important, which is the same failure
        the person decay exists to prevent.
        """
        cur = self.conn.execute(
            "UPDATE object SET salience = 0.5 + (salience - 0.5) * ? "
            "WHERE salience <> 0.5", (max(0.0, min(1.0, 1.0 - rate)),))
        moved = cur.rowcount or 0
        if moved:
            self._commit()
        return moved

    def touch_object(self, object_id: str, tau: float,
                     wall: datetime) -> None:
        self.conn.execute(
            "UPDATE object SET last_seen_tau=?, last_seen_wall=? WHERE id=?",
            (tau, wall.isoformat(), object_id))
        self._commit()

    # -- image recognition registry ---------------------------------------
    def get_image_by_bhash(self, bhash: str) -> dict | None:
        r = self.conn.execute("SELECT * FROM image_registry WHERE bhash=?",
                              (bhash,)).fetchone()
        return dict(r) if r else None

    def iter_image_phashes(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT bhash, phash, classification, seen_count "
            "FROM image_registry WHERE phash IS NOT NULL")]

    def set_image_classification(self, bhash: str, classification: str) -> None:
        self.conn.execute(
            "UPDATE image_registry SET classification=? WHERE bhash=?",
            (classification, bhash))
        self._commit()

    def get_object(self, object_id: str) -> dict | None:
        r = self.conn.execute("SELECT * FROM object WHERE id=?",
                              (object_id,)).fetchone()
        return dict(r) if r else None

    def set_object_status(self, object_id: str, status: str) -> None:
        self.conn.execute("UPDATE object SET status=? WHERE id=?",
                          (status, object_id))
        self._commit()

    def bump_image_seen(self, bhash: str) -> None:
        self.conn.execute(
            "UPDATE image_registry SET seen_count=seen_count+1 WHERE bhash=?",
            (bhash,))
        self._commit()

    def register_image(self, *, bhash: str, phash: str | None,
                       width: int | None, height: int | None,
                       nbytes: int, sender_pid: str | None,
                       classification: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO image_registry(bhash,phash,width,height,"
            "nbytes,first_sender,classification,seen_count,first_seen_wall) "
            "VALUES(?,?,?,?,?,?,?,?,datetime('now'))",
            (bhash, phash, width, height, nbytes, sender_pid,
             classification, 1))
        self._commit()

    def write_residue(self, episode_id: str, usage_count: int,
                      persons: list[str], anchor_edges: int) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO residue(episode_id,usage_count,"
            "persons_json,anchor_edges) VALUES(?,?,?,?)",
            (episode_id, usage_count, json.dumps(persons), anchor_edges))
        self._commit()


def _dt(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None
