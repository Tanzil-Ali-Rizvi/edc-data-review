"""Runs the Data Validation Specification (checks/edit_checks.yaml) on an EDC export.

The export is loaded into DuckDB, one table per CRF, with every date field also parsed (<FIELD>_ISO, <FIELD>_DT,
<FIELD>_BAD). Each check's SQL returns discrepancies; each discrepancy gets a stable query id (check + record + field),
so the same problem keeps the same query across data transfers and a fixed problem can be closed automatically.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from .forms import iso_date

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "checks" / "edit_checks.yaml"
CUT_DATE = date(2015, 3, 31)  # the data cut: the last data transfer before database lock
EDC_FORMS = ("DM", "SV", "VS", "AE", "CM", "MH", "EX", "DS")

# Scheduled visits: planned study day (baseline = day 1) and an assumed ±7-day window. The pilot protocol's exact
# windows are not part of the public data.
WINDOWS = {"WEEK 2": 14, "WEEK 4": 28, "WEEK 6": 42, "WEEK 8": 56, "WEEK 12": 84, "WEEK 16": 112, "WEEK 20": 140,
           "WEEK 24": 168, "WEEK 26": 182}  # fmt: skip


@dataclass
class Check:
    id: str
    name: str
    form: str
    type: str
    severity: str
    query: str
    sql: str


def load_spec(path: Path | str = SPEC) -> list[Check]:
    return [Check(**c) for c in yaml.safe_load(Path(path).read_text())["checks"]]


def connect(forms: dict[str, pd.DataFrame], cut: date = CUT_DATE) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    dates = []
    for name in EDC_FORMS:
        df = forms[name].copy()
        for col in [c for c in df.columns if c.endswith("DAT")]:
            raw = df[col].fillna("").astype(str)
            iso = raw.map(iso_date)
            df[col] = raw
            df[col + "_ISO"] = iso
            df[col + "_DT"] = pd.to_datetime(iso.where(iso.str.len() == 10), errors="coerce").dt.date
            df[col + "_BAD"] = raw.ne("") & iso.eq("")
            dates.append(pd.DataFrame({"subject": df.SUBJECT, "recid": df.RECID, "field": col, "value": raw,
                                       "dt": df[col + "_DT"], "bad": df[col + "_BAD"]}))  # fmt: skip
        con.register(f"_{name}", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM _{name}")
    con.register("_dates", pd.concat(dates, ignore_index=True))
    con.execute("CREATE TABLE all_dates AS SELECT * FROM _dates")
    con.execute("CREATE VIEW invalid_dates AS SELECT * FROM all_dates WHERE bad")
    con.register("_win", pd.DataFrame({"VISIT": list(WINDOWS), "planned_day": list(WINDOWS.values()),
                                       "window": [7] * len(WINDOWS)}))  # fmt: skip
    con.execute("CREATE TABLE visit_windows AS SELECT * FROM _win")
    con.execute(f"CREATE MACRO cut_date() AS DATE '{cut.isoformat()}'")
    return con


def query_id(check: str, recid: str, field: str) -> str:
    return "Q" + hashlib.sha1(f"{check}|{recid}|{field}".encode()).hexdigest()[:8].upper()


def run_checks(forms: dict[str, pd.DataFrame], spec: list[Check] | None = None, cut: date = CUT_DATE) -> pd.DataFrame:
    spec = spec or load_spec()
    con = connect(forms, cut)
    rows = []
    for c in spec:
        try:
            out = con.execute(c.sql).fetchdf()
        except duckdb.Error as e:
            raise RuntimeError(f"check {c.id} failed: {e}") from e
        out.columns = ["subject", "recid", "field", "value", "detail"][: len(out.columns)]
        for r in out.itertuples(index=False):
            detail = getattr(r, "detail", "") or ""
            form = r.recid.split("-")[0]
            rows.append({
                "query_id": query_id(c.id, r.recid, r.field),
                "check": c.id,
                "check_name": c.name,
                "severity": c.severity,
                "check_type": c.type,
                "site": str(r.subject)[:3],
                "subject": r.subject,
                "form": form,
                "recid": r.recid,
                "field": r.field,
                "value": "" if r.value is None else str(r.value),
                "query_text": c.query.format(field=r.field, value=r.value, detail=detail),
            })  # fmt: skip
    cols = ["query_id", "check", "check_name", "severity", "check_type", "site", "subject", "form", "recid", "field",
            "value", "query_text"]  # fmt: skip
    df = pd.DataFrame(rows, columns=cols)
    # DuckDB returns rows in no fixed order: sort so every run produces identical output
    return df.drop_duplicates("query_id").sort_values(["check", "recid", "field"]).reset_index(drop=True)
