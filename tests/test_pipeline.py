import asyncio
import json

import pandas as pd
import pytest

from edc.checks import load_spec, run_checks
from edc.coding import QUERY, Dictionary, llm_code, load_verbatims, parse_items, score
from edc.forms import build, edc_date, iso_date
from edc.plant import plant
from edc.queries import apply_corrections, metrics, simulate
from edc.recon import reconcile
from edc.sdtm import conformance, map_ae, map_dm, map_vs, round_trip


@pytest.fixture(scope="module")
def original():
    return build()


@pytest.fixture(scope="module")
def planted(original):
    return plant(original)


def test_dates_round_trip():
    for iso in ("2014-01-02", "2014-01", "2003"):
        assert iso_date(edc_date(iso)) == iso
    assert edc_date("2014-01") == "UN-JAN-2014" and edc_date("2003") == "UN-UNK-2003"
    assert iso_date("31-FEB-2013") == "" and iso_date("15-JNU-2013") == "" and iso_date("29-FEB-2012") == "2012-02-29"


def test_forms_have_the_pilot_volumes(original):
    assert len(original["DM"]) == 306 and len(original["AE"]) == 1191
    assert original["DM"].SITEID.nunique() == 17
    for name, df in original.items():
        assert "RECID" not in df or df.RECID.is_unique, name


def test_planting_is_deterministic_and_recorded(original, planted):
    f, key = planted
    _, key2 = plant(original)
    assert key.equals(key2)
    assert len(key) == 100 and key.id.is_unique
    edits = key[
        ~key.kind.isin(["duplicate_ae", "sae_missing_in_edc", "sae_missing_in_safety_db", "lab_unknown_subject"])
    ]
    assert (edits.original != edits.planted).all()


def test_every_planted_error_is_caught_by_its_check(planted):
    f, key = planted
    q = pd.concat([run_checks(f), reconcile(f)], ignore_index=True)
    caught = key.apply(lambda r: ((q.check == r.expect_check) & (q.recid == r.recid)).any(), axis=1)
    assert caught.all(), key[~caught][["kind", "recid"]].to_string()


def test_query_ids_are_stable_and_fixed_errors_close(original, planted):
    f, key = planted
    q1 = pd.concat([run_checks(f), reconcile(f)], ignore_index=True)
    assert q1.query_id.is_unique
    assert set(run_checks(f).query_id) <= set(q1.query_id)  # same data, same ids
    edc_keys = key[~key.form.isin(["LAB", "SAFETY"])]
    f2 = apply_corrections(f, key, set(edc_keys.recid))
    q2 = run_checks(f2)
    planted_q = q1.merge(edc_keys, left_on=["check", "recid"], right_on=["expect_check", "recid"])
    assert not planted_q.query_id.isin(set(q2.query_id)).any()
    assert set(q2.query_id) <= set(run_checks(original).query_id) | set(q1.query_id)


def test_original_data_findings_are_real(original):
    q0 = run_checks(original)
    counts = q0.check.value_counts().to_dict()
    assert counts.get("AE04", 0) >= 30  # hospitalised but marked not serious: a known pilot inconsistency
    assert "VS01" not in counts and "DT00" not in counts


def test_lifecycle_metrics(planted):
    f, key = planted
    q = pd.concat([run_checks(f), reconcile(f)], ignore_index=True)
    log = simulate(q, f, key)
    m = metrics(log)
    assert m["queries"] == len(log) and m["closed"] + m["open_or_answered"] == m["queries"]
    assert set(log.status) <= {"open", "answered", "closed"}
    assert (log[log.planted & (log.status == "closed")].resolution == "data corrected").all()


def test_sdtm_round_trip_reproduces_the_pilot(original):
    rt = round_trip(original)
    assert rt["DM"]["values_differing"] == 0 and rt["VS"]["values_differing"] == 0
    assert rt["AE"]["values_differing"] <= 1  # one study day in the published pilot is itself inconsistent
    assert all(v["only_in_mapped"] == 0 and v["only_in_reference"] == 0 for v in rt.values())
    assert len(conformance(map_dm(original), map_ae(original), map_vs(original))) == 0


def test_conformance_catches_uncleaned_errors(planted):
    f, _ = planted
    issues = conformance(map_dm(f), map_ae(f), map_vs(f))
    assert (issues.rule == "SD1202 start date after end date").sum() >= 5


def test_autoencoder_and_fuzzy():
    d = Dictionary()
    assert d.autoencode("headache").pt == "HEADACHE"
    assert d.autoencode("Itching").pt == "PRURITUS"  # an LLT maps to its PT
    assert d.autoencode("throwing up").pt == ""
    assert d.fuzzy("CAN'T FALL ASLEEP").pt == "FALL"  # the classic fuzzy-match miscoding


def test_llm_coder_validates_terms():
    class Fake:
        async def chat(self, messages, json_mode=False):
            assert "<verbatims>" in messages[1]["content"]
            return (
                json.dumps(
                    {
                        "items": [
                            {"i": 1, "term": "VOMITING"},
                            {"i": 2, "term": "QUERY"},
                            {"i": 3, "term": "MADE UP TERM"},
                        ]
                    }
                ),
                0.001,
                500,
            )

    d = Dictionary()
    coded, usage = asyncio.run(llm_code(["headache", "THROWING UP", "NAUSEA AND VOMITING", "WEIRD"], d, Fake()))
    by = {c.verbatim: c for c in coded}
    assert by["headache"].method == "autoencoder"
    assert by["THROWING UP"].pt == "VOMITING" and by["NAUSEA AND VOMITING"].pt == QUERY
    assert by["WEIRD"].pt == "" and "not in the dictionary" in by["WEIRD"].note
    assert usage["calls"] == 1


def test_parse_items_and_score():
    assert parse_items('x {"items":[{"i":1,"term":"A"}]} y') == {1: {"i": 1, "term": "A"}}
    assert parse_items("nonsense") is None
    rows = load_verbatims()
    assert len(rows) > 100 and {r["split"] for r in rows} == {"dev", "test"}
    d = Dictionary()
    s = score(rows, [d.autoencode(r["verbatim"]) for r in rows])
    assert s["correct"] + s["miscoded"] + s["to_coder"] == len(rows)


def test_spec_is_well_formed():
    spec = load_spec()
    assert len({c.id for c in spec}) == len(spec)
    for c in spec:
        assert c.severity in {"high", "medium", "low"} and "Please" in c.query
