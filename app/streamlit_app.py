"""Clinical data review dashboard for the CDISC pilot study (CDISCPILOT01): the view a clinical data manager works
from before database lock. Reads the outputs of scripts/build.py and scripts/code_ae.py; no API key needed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES, DATA = ROOT / "results", ROOT / "data" / "edc"
REPO = "https://github.com/Tanzil-Ali-Rizvi/edc-data-review"

st.set_page_config(page_title="EDC data review: CDISC pilot study", page_icon="🩺", layout="wide")


@st.cache_data
def load():
    s = json.loads((RES / "summary.json").read_text())
    log = pd.read_csv(RES / "query_log.csv", dtype={"site": str})
    q2 = pd.read_csv(RES / "discrepancies_transfer_2.csv", dtype={"site": str})
    q0 = pd.read_csv(RES / "discrepancies_original.csv", dtype={"site": str})
    dm = pd.read_csv(DATA / "original" / "DM.csv", dtype={"SITEID": str})
    ds = pd.read_csv(DATA / "original" / "DS.csv", dtype={"SITEID": str})
    key = pd.read_csv(DATA / "planted_errors.csv", dtype=str)
    safety = pd.read_csv(DATA / "transfer_1" / "SAFETY.csv")
    conf = pd.read_csv(RES / "sdtm_conformance_transfer_2.csv")
    coding = json.loads((RES / "coding.json").read_text()) if (RES / "coding.json").exists() else None
    spec = yaml.safe_load((ROOT / "checks" / "edit_checks.yaml").read_text())["checks"]
    return s, log, q2, q0, dm, ds, key, safety, conf, coding, spec


s, log, q2, q0, dm, ds, key, safety, conf, coding, spec = load()
lock = s["lock_readiness"]

st.title("🩺 EDC data review: CDISC pilot study (CDISCPILOT01)")
st.write(
    "A 26-week trial of xanomeline patches in Alzheimer's disease, 306 subjects at 17 sites, rebuilt as an EDC export "
    "from the public CDISC pilot data, with 100 known data errors planted. Programmed edit checks raise queries, "
    "safety and lab data are reconciled, adverse events are coded to MedDRA with an LLM-assisted coder, and the "
    f"cleaned data is mapped to SDTM. [Code, method and results]({REPO})"
)
st.caption(
    f"Status as of the data cut, {lock['data_cut']}. Query timelines are simulated (the pilot has no query history); "
    "the discrepancies themselves are real outputs of the checks."
)

c = st.columns(6)
c[0].metric("Subjects", len(dm), f"{dm.RANDDAT.notna().sum()} randomised", delta_color="off")
c[1].metric(
    "Open queries",
    lock["open_queries"] + lock["answered_awaiting_review"],
    f"{lock['open_high_severity']} high severity",
    delta_color="off",
)
c[2].metric("Queries raised", s["queries"]["queries"])
c[3].metric("Median days to close", f"{s['queries']['median_days_to_close']:.0f}")
c[4].metric("Planted errors caught", f"{s['checks']['caught']} / {s['checks']['planted']}")
c[5].metric("Ready to lock", "Yes" if lock["ready_to_lock"] else "No")

tabs = st.tabs(["Queries", "Edit checks", "Reconciliation", "Medical coding", "SDTM", "Lock readiness", "Study"])

with tabs[0]:
    a, b = st.columns([1, 1])
    by_site = log.assign(state=log.status.map({"closed": "closed", "answered": "answered", "open": "open"}))
    by_site = by_site.groupby(["site", "state"]).size().reset_index(name="queries")
    a.subheader("Queries by site")
    a.altair_chart(alt.Chart(by_site).mark_bar().encode(
        x=alt.X("site:N", title="Site"), y=alt.Y("queries:Q", title="Queries"),
        color=alt.Color("state:N", scale=alt.Scale(domain=["closed", "answered", "open"],
                                                   range=["#9aa5b1", "#e0a43a", "#c2362b"])),
        tooltip=["site", "state", "queries"]), width="stretch")  # fmt: skip
    site_t = log[log.status == "closed"].groupby("site").days_open.median().reset_index(name="median days to close")
    b.subheader("Median days to close, by site")
    b.altair_chart(alt.Chart(site_t).mark_bar(color="#3355aa").encode(
        x=alt.X("site:N", title="Site"), y=alt.Y("median days to close:Q"), tooltip=["site", "median days to close"]),
        width="stretch")  # fmt: skip
    st.subheader("Query listing")
    f1, f2, f3 = st.columns(3)
    site = f1.selectbox("Site", ["All"] + sorted(log.site.unique()))
    status = f2.selectbox("Status", ["Open or answered", "All", "Closed"])
    check = f3.selectbox("Check", ["All"] + sorted(log.check.unique()))
    v = log.copy()
    if site != "All":
        v = v[v.site == site]
    if status == "Open or answered":
        v = v[v.status != "closed"]
    elif status == "Closed":
        v = v[v.status == "closed"]
    if check != "All":
        v = v[v.check == check]
    st.dataframe(v[["query_id", "site", "subject", "form", "field", "check", "severity", "status", "opened",
                    "days_open", "query_text", "resolution"]], hide_index=True, width="stretch")  # fmt: skip

with tabs[1]:
    st.write(
        f"{len(spec)} programmed checks from the Data Validation Specification ([`checks/edit_checks.yaml`]"
        f"({REPO}/blob/main/checks/edit_checks.yaml)), each a DuckDB SQL query, plus 7 reconciliation checks. "
        "**Planted** errors have an answer key; **original data** counts are what the same checks find in the "
        "published pilot data, real inconsistencies that a data manager would query."
    )
    per = pd.DataFrame(s["checks"]["per_check"])
    per["caught"] = per.apply(lambda r: f"{r.caught}/{r.planted}" if r.planted else "-", axis=1)
    st.dataframe(per[["check", "name", "caught", "fired_on_original_data", "fired_on_transfer_1"]].rename(
        columns={"caught": "planted errors caught", "fired_on_original_data": "found in original data",
                 "fired_on_transfer_1": "queries on transfer 1"}), hide_index=True, width="stretch")  # fmt: skip
    pick = st.selectbox("Show a check's SQL", [f"{x['id']} · {x['name']}" for x in spec])
    chk = next(x for x in spec if pick.startswith(x["id"]))
    st.code(chk["sql"], language="sql")
    st.caption(f"Query text: {chk['query']}")
    st.subheader("Found in the original pilot data")
    st.dataframe(
        q0[["check", "check_name", "subject", "recid", "value", "query_text"]], hide_index=True, width="stretch"
    )

with tabs[2]:
    st.subheader("SAE reconciliation: EDC vs safety database")
    sr = log[log.check.str.startswith("SR")]
    st.dataframe(
        sr[["check", "check_name", "subject", "recid", "query_text", "status"]], hide_index=True, width="stretch"
    )
    st.caption("Safety database export (simulated on top of the pilot's 3 SAEs):")
    st.dataframe(safety, hide_index=True, width="stretch")
    st.subheader("Central lab reconciliation: vendor transfer vs EDC visits")
    lr = log[log.check.str.startswith("LR")]
    st.dataframe(
        lr[["check", "check_name", "subject", "recid", "query_text", "status"]], hide_index=True, width="stretch"
    )

with tabs[3]:
    if not coding:
        st.info("Coding results not generated yet.")
    else:
        st.write(
            f"{coding['verbatims']} adverse-event verbatims written the way sites type them, each labelled with the "
            "MedDRA preferred term a coder would choose (or QUERY: two events in one entry, or too vague). "
            "**Miscoded** is the costly outcome: a wrong term that flows into the safety tables unnoticed."
        )
        rows = [{"coder": n, "split": sp, "verbatims": r["n"], "correct": f"{r['accuracy']:.0%}",
                 "miscoded": r["miscoded"], "left for the coder": r["to_coder"]}
                for n, by in coding["coders"].items() for sp, r in by.items()]  # fmt: skip
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        items = pd.DataFrame([{"verbatim": i["verbatim"], "kind": i["kind"], "label": i["pt"], "split": i["split"],
                               **{n: i[n]["pt"] or "(to coder)" for n in coding["coders"]}} for i in coding["items"]])  # fmt: skip
        st.dataframe(items, hide_index=True, width="stretch")

with tabs[4]:
    st.subheader("Round trip: original EDC export → SDTM, compared with the published pilot SDTM")
    rt = s["sdtm"]["round_trip_original"]
    st.dataframe(pd.DataFrame([{"domain": d, "records": v["records"], "values compared": v["values_compared"],
                                "values differing": v["values_differing"], "which": v["differing_by_variable"]}
                               for d, v in rt.items()]), hide_index=True, width="stretch")  # fmt: skip
    st.caption(
        "The one differing value is in the published pilot itself: an AE dated on the first dose day carries study day 366."
    )
    st.subheader("If transfer 1 had been mapped without cleaning")
    rt1 = s["sdtm"]["round_trip_transfer_1_uncleaned"]
    st.dataframe(pd.DataFrame([{"domain": d, "values differing from the true data": v["values_differing"],
                                "extra records": v["only_in_mapped"], "which": v["differing_by_variable"]}
                               for d, v in rt1.items()]), hide_index=True, width="stretch")  # fmt: skip
    st.subheader("Conformance issues after cleaning (transfer 2)")
    st.dataframe(conf, hide_index=True, width="stretch")

with tabs[5]:
    items = [
        ("All queries closed", lock["open_queries"] + lock["answered_awaiting_review"] == 0,
         f"{lock['open_queries']} open, {lock['answered_awaiting_review']} answered awaiting review"),
        ("SAE reconciliation complete", lock["unreconciled_sae_discrepancies"] == 0,
         f"{lock['unreconciled_sae_discrepancies']} discrepancies"),
        ("Central lab reconciled", lock["lab_reconciliation_discrepancies"] == 0,
         f"{lock['lab_reconciliation_discrepancies']} discrepancies"),
        ("SDTM conformance clean", lock["sdtm_conformance_issues_transfer_2"] == 0,
         f"{lock['sdtm_conformance_issues_transfer_2']} issues"),
    ]  # fmt: skip
    for name, ok, detail in items:
        st.markdown(f"{'✅' if ok else '❌'} **{name}**: {detail}")
    st.write("Open queries by age:", s["queries"]["aging"])

with tabs[6]:
    a, b = st.columns(2)
    a.subheader("Subjects by site")
    a.bar_chart(dm.groupby("SITEID").size().rename("subjects"))
    b.subheader("End of study")
    b.bar_chart(ds.DSDECOD.value_counts().rename("subjects"))
    st.subheader("Planted errors (the answer key)")
    st.dataframe(key, hide_index=True, width="stretch")
