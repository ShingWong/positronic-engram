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

"""Regression tests for bugs found in the positronic-engram code review."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from memeng.engine import MemoryEngine
from memeng.fuzzy import FlatVectorIndex
from memeng.grouping import assign
from memeng.ingest import ingest_records
from memeng.models import EpisodeRecord, Event, Provenance, Tier
from memeng.store import SQLiteStore
from memeng.telemetry import Telemetry
from memeng.vision import hamming


def _mk(path=":memory:", **cfg):
    s = SQLiteStore(path)
    base = {"entity_extraction": False}
    base.update(cfg)
    e = MemoryEngine(s, base)
    e.init_database()
    e.register_domain("d", retention_profile="balanced")
    e.attach_stream("d:s", "d")
    return e, s


def test_prune_commits_batch_when_no_objects_exist(tmp_path):
    db = str(tmp_path / "no_objs.db")
    e, s = _mk(db)
    e.register_domain("st", retention_profile="short_term")
    e.attach_stream("st:s", "st")
    e.new_event(Event(stream="st:s", kind="message",
                      features={"subject_norm": "ephemeral alpha",
                                "body_text": "ephemeral alpha"}))
    rep = e.prune(tau_now=100.0)
    assert rep.expired == 1
    assert s._in_batch is False
    assert s.conn.in_transaction is False
    s.close()

    # Reopen from disk to prove the demotion was actually committed.
    with SQLiteStore(db) as s2:
        lv = s2.conn.execute("SELECT level FROM episode").fetchone()["level"]
        assert lv == "week_token"


def test_prune_rolls_back_batch_on_error():
    e, s = _mk()
    orig = e._dedup_pass

    def boom(*a, **k):
        raise RuntimeError("boom")

    e._dedup_pass = boom
    try:
        with pytest.raises(RuntimeError, match="boom"):
            e.prune()
    finally:
        e._dedup_pass = orig
    assert s._in_batch is False
    assert s.conn.in_transaction is False


def test_ingest_without_classifier_sets_zero_arousal():
    e, s = _mk()
    schema = {
        "software": "x", "identity_key": ["ident", "pid"],
        "time_field": "stamp",
        "record_layers": {"payload": [{"path": "message", "role": "content"}]},
        "classes": [],
    }
    recs = [
        {"ident": "svc", "pid": "1", "stamp": "2026-01-01T00:00:00",
         "message": "alpha routine line"},
        {"ident": "svc", "pid": "2", "stamp": "2026-01-01T00:00:01",
         "message": "beta routine line"},
    ]
    rep = ingest_records(e, schema, recs, stream="d:s")
    assert any("arousal is 0.0" in n for n in rep.notes)
    rows = s.conn.execute("SELECT tier, features_json FROM episode").fetchall()
    assert rows
    for r in rows:
        f = json.loads(r["features_json"])
        assert f["arousal"] == 0.0
        assert r["tier"] == "normal"


def test_ingest_missing_identity_fields_does_not_create_colon_object():
    e, s = _mk()
    schema = {
        "software": "x", "identity_key": ["ident", "pid"],
        "time_field": "stamp",
        "record_layers": {"payload": [{"path": "message", "role": "content"}]},
        "classes": [],
    }
    ingest_records(
        e, schema,
        [{"stamp": "2026-01-01T00:00:00", "message": "unidentified event"}],
        stream="d:s")
    objs = s.conn.execute("SELECT canonical_name FROM object").fetchall()
    assert all(r["canonical_name"] != ":" for r in objs)


def test_ingest_duplicate_dict_reference_does_not_collide():
    e, _s = _mk()
    schema = {
        "software": "x", "identity_key": ["ident", "pid"],
        "time_field": "stamp",
        "record_layers": {"payload": [{"path": "message", "role": "content"}]},
        "classes": [],
    }
    shared = {"ident": "svc", "pid": "9", "stamp": "2026-01-01T00:00:00",
              "message": "reused dict payload"}
    rep = ingest_records(e, schema, [shared, shared], stream="d:s")
    assert rep.records_seen == 2
    assert rep.groups == 1


def test_honor_persons_commits_and_starts_above_prior(tmp_path):
    db = str(tmp_path / "honor.db")
    with SQLiteStore(db) as s:
        s.honor_persons(["p_new"], weight=0.02)
        assert s.conn.in_transaction is False
        assert s.get_person("p_new")["weight"] == pytest.approx(0.52)

    with SQLiteStore(db) as s2:
        assert s2.get_person("p_new")["weight"] == pytest.approx(0.52)


def test_flat_vector_index_cosine_and_candidate_filtering():
    idx = FlatVectorIndex()
    idx.add("huge_angle", [100.0, 100.0])  # cosine with [1,0] is ~0.707
    idx.add("exact_unit", [1.0, 0.0])      # cosine with [1,0] is 1.0
    hits = idx.search([1.0, 0.0], k=2)
    assert hits[0][0] == "exact_unit"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert hits[1][0] == "huge_angle"
    assert hits[1][1] == pytest.approx(0.7071, abs=1e-3)

    # Candidate filtering must happen BEFORE top-k truncation.
    cand = idx.search([1.0, 0.0], k=1, candidates={"huge_angle"})
    assert len(cand) == 1 and cand[0][0] == "huge_angle"


def test_dedup_pass_interleaved_five_year_gap_does_not_false_merge():
    e, s = _mk()
    did = s.get_domain_id("d")
    for i, (yr, sec, txt) in enumerate([
        (1990, 0, "initial revision commit"),
        (1995, 0, "unrelated hotfix deployed"),
        (1995, 10, "initial revision commit"),
    ]):
        s.insert_episode(EpisodeRecord(
            id=uuid.uuid4(), stream="d:s", kind="message",
            wall=datetime(yr, 1, 1, 0, 0, sec, tzinfo=timezone.utc),
            mono=i, tau=float(i), persons=["p_dev"], subject_norm=txt,
            salience=0.5, tier=Tier.NORMAL, strength=1e5,
            provenance=Provenance.WITNESSED, fuzz_lo=None, fuzz_hi=None,
            precision_src="exact", is_anchor=False,
            features={"subject_norm": txt, "body_text": txt}), did)
    assert e._dedup_pass() == 0


def test_dedup_pass_respects_span_on_near_duplicates():
    e, s = _mk(dedup_span_seconds=60)
    did = s.get_domain_id("d")
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i, (delta, txt) in enumerate([
        (0, "alpha bravo charlie delta echo one"),
        (3600, "alpha bravo charlie delta echo two"),
    ]):
        s.insert_episode(EpisodeRecord(
            id=uuid.uuid4(), stream="d:s", kind="message",
            wall=t0 + timedelta(seconds=delta), mono=i, tau=float(i),
            persons=["p_dev"], subject_norm=txt, salience=0.5,
            tier=Tier.NORMAL, strength=1e5, provenance=Provenance.WITNESSED,
            fuzz_lo=None, fuzz_hi=None, precision_src="exact", is_anchor=False,
            features={"subject_norm": txt, "body_text": txt}), did)
    assert e._dedup_pass() == 0


def test_dedup_pass_respects_per_episode_archival_profile():
    e, s = _mk()
    did = e.register_domain("st", retention_profile="short_term")
    e.attach_stream("st:s", "st")
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(2):
        s.insert_episode(EpisodeRecord(
            id=uuid.uuid4(), stream="st:s", kind="message",
            wall=t0 + timedelta(seconds=i), mono=i, tau=float(i),
            persons=["p"], subject_norm="same archival line", salience=0.5,
            tier=Tier.NORMAL, strength=1e6, provenance=Provenance.WITNESSED,
            fuzz_lo=None, fuzz_hi=None, precision_src="exact", is_anchor=False,
            features={"subject_norm": "same archival line",
                      "body_text": "same archival line",
                      "retention_profile": "archival"}), did)
    rep = e.prune(tau_now=100.0)
    assert rep.deduped == 0
    assert s.count_episodes() == 2


def test_prune_does_not_double_count_deduped_episodes():
    e, s = _mk()
    did = e.register_domain("st", retention_profile="short_term")
    e.attach_stream("st:s", "st")
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(2):
        s.insert_episode(EpisodeRecord(
            id=uuid.uuid4(), stream="st:s", kind="message",
            wall=t0 + timedelta(seconds=i), mono=i, tau=0.0,
            persons=[], subject_norm="duplicate aged episode", salience=0.5,
            tier=Tier.NORMAL, strength=6.0, provenance=Provenance.WITNESSED,
            fuzz_lo=None, fuzz_hi=None, precision_src="exact", is_anchor=False,
            features={"subject_norm": "duplicate aged episode",
                      "body_text": "duplicate aged episode"}), did)
    rep = e.prune(tau_now=100.0)
    assert rep.scanned == 2
    assert rep.deduped == 1
    assert rep.expired == 1


def test_prune_domain_scopes_object_decay():
    e, s = _mk()
    d1 = e.register_domain("d1", retention_profile="short_term")
    d2 = e.register_domain("d2", retention_profile="short_term")
    e.attach_stream("s1", "d1")
    e.attach_stream("s2", "d2")
    wall = datetime(2026, 1, 1, tzinfo=timezone.utc)
    o1 = s.get_or_create_object(domain_id=d1, kind="entity",
                                canonical_name="obj1", wall=wall, tau=0.0)
    o2 = s.get_or_create_object(domain_id=d2, kind="entity",
                                canonical_name="obj2", wall=wall, tau=0.0)
    e.prune(tau_now=500.0, domain="d1")
    assert s.get_object(o1)["status"] == "forgotten"
    assert s.get_object(o2)["status"] == "forming"


def test_prune_boundary_is_per_domain():
    e, s = _mk()
    d_hot = e.register_domain("hot", retention_profile="balanced")
    d_quiet = e.register_domain("quiet", retention_profile="balanced")
    e.attach_stream("hot:s", "hot")
    e.attach_stream("quiet:s", "quiet")
    wall = datetime(2026, 1, 1, tzinfo=timezone.utc)
    s.get_or_create_object(domain_id=d_hot, kind="entity",
                           canonical_name="hot_thing", wall=wall, tau=0.0)
    q_obj = s.get_or_create_object(domain_id=d_quiet, kind="entity",
                                   canonical_name="quiet_thing",
                                   wall=wall, tau=0.0)
    s.conn.execute("UPDATE stream SET tau=20000.0 WHERE stream='hot:s'")
    s.conn.execute("UPDATE stream SET tau=10.0 WHERE stream='quiet:s'")
    s._commit()

    # First prune advances hot's boundary to 20000 and quiet's to 10.
    e.prune()

    # Now add a consolidation mentioning quiet_thing at tau=500 and age quiet.
    s.insert_episode(EpisodeRecord(
        id=uuid.uuid4(), stream="quiet:s", kind="consolidation", wall=wall,
        mono=2, tau=500.0, persons=[], subject_norm="quiet_thing summary",
        salience=0.8, tier=Tier.NORMAL, strength=120.0,
        provenance=Provenance.WITNESSED, fuzz_lo=None, fuzz_hi=None,
        precision_src="exact", is_anchor=False,
        features={"subject_norm": "quiet_thing summary",
                  "body_text": "quiet_thing is still active"}), d_quiet)
    s.conn.execute("UPDATE stream SET tau=2000.0 WHERE stream='quiet:s'")
    s._commit()
    rep = e.prune(domain="quiet")
    assert rep.objects_renewed >= 1
    assert s.get_object(q_obj)["status"] != "forgotten"


def test_activate_filters_fts_and_vectors_by_stream():
    e, s = _mk()
    e.attach_stream("s_a", "d")
    e.attach_stream("s_b", "d")
    ra = e.new_event(Event(stream="s_a", kind="message",
                           features={"subject_norm": "zebra alpha",
                                     "body_text": "zebra alpha",
                                     "arousal": 0.95}))
    rb = e.new_event(Event(stream="s_b", kind="message",
                           features={"subject_norm": "zebra beta",
                                     "body_text": "zebra beta",
                                     "arousal": 0.95}))
    s.set_embedding(str(ra.episode_id), [1.0, 0.0])
    s.set_embedding(str(rb.episode_id), [1.0, 0.0])

    fts_hits = e.activate({"text": "zebra", "stream": "s_a"})
    assert fts_hits and all(h["stream"] == "s_a" for h in fts_hits)

    vec_hits = e.activate({"embedding": [1.0, 0.0], "stream": "s_a"})
    assert vec_hits and all(h["stream"] == "s_a" for h in vec_hits)


def test_activate_handles_fts5_punctuation_with_and_precision():
    e, _s = _mk()
    target = e.new_event(Event(
        stream="d:s", kind="message",
        features={"subject_norm": "deployed persona-bot-v2",
                  "body_text": "deployed persona-bot-v2 on web2",
                  "arousal": 0.95}))
    noise = e.new_event(Event(
        stream="d:s", kind="message",
        features={"subject_norm": "generic bot chatter",
                  "body_text": "generic bot chatter only",
                  "arousal": 0.95}))
    hits = e.activate({"text": "persona-bot-v2"}, k=8)
    ids = [h["episode_id"] for h in hits]
    assert str(target.episode_id) in ids
    assert str(noise.episode_id) not in ids


def test_activate_does_not_reload_unchanged_embeddings():
    e, s = _mk()
    r = e.new_event(Event(stream="d:s", kind="message",
                          features={"subject_norm": "vector item",
                                    "body_text": "vector item",
                                    "arousal": 0.95}))
    s.set_embedding(str(r.episode_id), [1.0, 0.0])
    # First call syncs the newly added external embedding.
    assert e.activate({"embedding": [1.0, 0.0]}, k=4)
    assert e.vec_index._dirty is False

    calls = 0
    orig = s.iter_embeddings

    def spy(*a, **k):
        nonlocal calls
        calls += 1
        return orig(*a, **k)

    s.iter_embeddings = spy
    try:
        hits = e.activate({"embedding": [1.0, 0.0]}, k=4)
        assert hits
        assert calls == 0
        assert e.vec_index._dirty is False
    finally:
        s.iter_embeddings = orig


def test_activate_superseded_only_relevance_falls_back_to_recency():
    e, s = _mk()
    live = e.new_event(Event(
        stream="d:s", kind="message",
        features={"subject_norm": "other fresh event",
                  "body_text": "other fresh event", "arousal": 0.95}))
    dead = e.new_event(Event(
        stream="d:s", kind="message",
        features={"subject_norm": "unique superseded token",
                  "body_text": "unique superseded token", "arousal": 0.95}))
    s.set_embedding(str(dead.episode_id), [1.0, 0.0])
    s.conn.execute(
        "UPDATE episode SET features_json=json_set(features_json,"
        "'$.superseded_by',?) WHERE id=?",
        (str(live.episode_id), str(dead.episode_id)))
    s._commit()

    hits = e.activate({"embedding": [1.0, 0.0]}, k=4)
    assert hits and all(h["fallback"] for h in hits)
    assert all(h["episode_id"] != str(dead.episode_id) for h in hits)


def test_store_foreign_keys_on_accepts_entity_and_carried():
    s = SQLiteStore(":memory:")
    s.conn.execute("PRAGMA foreign_keys=ON")
    e = MemoryEngine(s, {"entity_extraction": True})
    e.init_database()
    e.register_domain("d", retention_profile="balanced")
    e.attach_stream("d:s", "d")
    e.new_event(Event(
        stream="d:s", kind="message",
        features={"subject_norm": "deploy", "body_text": "shipped to web2",
                  "arousal": 0.95}))
    did = s.get_domain_id("d")
    w = datetime.now(timezone.utc)
    o1 = s.get_or_create_object(domain_id=did, kind="entity",
                                canonical_name="s1", wall=w, tau=1.0)
    o2 = s.get_or_create_object(domain_id=did, kind="entity",
                                canonical_name="m1", wall=w, tau=1.0)
    rel = s.add_object_relation(subject_id=o1, predicate="carried",
                                object_id=o2, provenance="schema")
    assert rel is not None


def test_store_hardening_invariants():
    with SQLiteStore(":memory:") as s:
        e = MemoryEngine(s, {"entity_extraction": False})
        e.init_database()
        did = e.register_domain("d", retention_profile="balanced")
        e.attach_stream("d:s", "d")
        r = e.new_event(Event(stream="d:s", kind="message",
                              features={"subject_norm": "alpha",
                                        "body_text": "alpha",
                                        "arousal": 0.95}))
        eid = str(r.episode_id)
        rec = s.get_episode(eid)
        assert rec is not None and rec.domain_id == did

        # fts_upsert replaces rather than duplicating rows.
        s.fts_upsert(eid, "alpha updated")
        s.fts_upsert(eid, "alpha updated twice")
        cnt = s.conn.execute(
            "SELECT COUNT(*) FROM episode_fts WHERE id=?", (eid,)).fetchone()[0]
        assert cnt == 1

        # update_episode rejects invalid columns and ignores empty calls.
        s.update_episode(eid)
        with pytest.raises(ValueError, match="unknown episode column"):
            s.update_episode(eid, not_a_col="x")

        # grade_rule raises KeyError for unknown rule_id.
        with pytest.raises(KeyError):
            s.grade_rule("nonexistent-rule", matched=True)

        # delete_episode removes residue and anchor_edge even without FK cascade.
        s.write_residue(eid, 1, ["p1"], 0)
        s.conn.execute(
            "INSERT INTO anchor_edge(episode_id,anchor_id,rel) VALUES(?,?,?)",
            (eid, eid, "before"))
        s._commit()
        assert s.delete_episode(eid) is True
        assert s.conn.execute(
            "SELECT COUNT(*) FROM residue WHERE episode_id=?",
            (eid,)).fetchone()[0] == 0
        assert s.conn.execute(
            "SELECT COUNT(*) FROM anchor_edge WHERE episode_id=?",
            (eid,)).fetchone()[0] == 0


def test_new_event_does_not_mutate_caller_features():
    e, _s = _mk()
    feats = {"subject_norm": "deploy", "body_text": "deploy web2",
             "arousal": 0.95}
    ev = Event(stream="d:s", kind="message",
               objects=[("session", "s:1")], profile="long_term",
               features=feats)
    e.new_event(ev)
    assert "object_refs" not in feats
    assert "retention_profile" not in feats


def test_grouping_span_cap_and_out_of_order_timestamps():
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    # Crossing max_span_seconds splits immediately on the crossing record.
    recs = [
        {"s": "s:1", "m": [], "w": base},
        {"s": "s:1", "m": [], "w": base + timedelta(seconds=50)},
        {"s": "s:1", "m": [], "w": base + timedelta(seconds=120)},
    ]
    gs = assign(recs, session_of=lambda r: r["s"], messages_of=lambda r: r["m"],
                wall_of=lambda r: r["w"], gap_seconds=200, max_span_seconds=100)
    assert len(gs) == 2
    assert gs[0].members == [0, 1] and gs[1].members == [2]

    # Slightly out-of-order records must not produce negative span_seconds.
    ooo = [
        {"s": "s:2", "m": [], "w": base + timedelta(seconds=30)},
        {"s": "s:2", "m": [], "w": base + timedelta(seconds=10)},
    ]
    gs2 = assign(ooo, session_of=lambda r: r["s"], messages_of=lambda r: r["m"],
                 wall_of=lambda r: r["w"])
    assert len(gs2) == 1
    assert gs2[0].span_seconds == 20.0


def test_telemetry_bounds_stage_samples():
    tel = Telemetry(max_samples=10)
    for _ in range(50):
        with tel.stage("work"):
            pass
    assert len(tel.stages["work"]) == 10
    assert tel.report()["stages"]["work"]["n"] == 10


def test_vision_hamming_handles_invalid_hex():
    assert hamming("zzzzzzzzzzzzzzzz", "0" * 16) == 64
    assert hamming("0" * 16, "000000000000000f") == 4
