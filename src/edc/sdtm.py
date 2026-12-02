"""Maps the cleaned EDC data to CDISC SDTM (DM, AE, VS) and checks the result.

Two checks:
  round trip:   mapping the *original* EDC export must reproduce the pilot's published SDTM, variable by variable,
                which shows the mapping is right; mapping the planted export shows exactly which errors would have
                reached the submission datasets if nobody had cleaned them.
  conformance:  a subset of the rules FDA validation tools (Pinnacle 21) apply to SDTM: required variables present,
                --SEQ unique, ISO 8601 dates, controlled terminology, start before end, --DY never 0, every subject
                in DM.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .forms import iso_date, sdtm

STUDY = "CDISCPILOT01"
CT = {  # controlled terminology used by the pilot (CDISC CT subsets)
    "AESEV": {"MILD", "MODERATE", "SEVERE"},
    "AESER": {"Y", "N"},
    "AEOUT": {
        "RECOVERED/RESOLVED",
        "NOT RECOVERED/NOT RESOLVED",
        "RECOVERING/RESOLVING",
        "FATAL",
        "RECOVERED/RESOLVED WITH SEQUELAE",
        "UNKNOWN",
    },  # fmt: skip
    "AEREL": {"NONE", "REMOTE", "POSSIBLE", "PROBABLE", "RELATED", "NOT RELATED"},
    "SEX": {"M", "F", "U", "UNDIFFERENTIATED"},
    "VSTESTCD": {"SYSBP", "DIABP", "PULSE", "TEMP", "WEIGHT", "HEIGHT"},
}
ISO = re.compile(r"^\d{4}(-\d{2}(-\d{2}(T\d{2}:\d{2}(:\d{2})?)?)?)?$")
TO_STD = {"F": (lambda x: (x - 32) * 5 / 9, "C"), "LB": (lambda x: x * 0.4536, "kg"),
          "IN": (lambda x: x * 2.54, "cm")}  # fmt: skip


def usubjid(subject: str) -> str:
    return "01-" + subject


def study_day(dtc: pd.Series, ref: pd.Series) -> pd.Series:
    """SDTM --DY: days from the reference start date, with no day 0 (day 1 is the first dose day)."""
    d = pd.to_datetime(dtc.where(dtc.str.len() == 10), errors="coerce")
    r = pd.to_datetime(ref, errors="coerce")
    diff = (d - r).dt.days
    return diff.where(diff < 0, diff + 1).astype("Int64")


def map_dm(forms: dict[str, pd.DataFrame]) -> pd.DataFrame:
    dm, ex, ds = forms["DM"], forms["EX"], forms["DS"]
    exd = ex.assign(st=ex.EXSTDAT.map(iso_date), en=ex.EXENDAT.map(iso_date))
    first = exd[exd.st.str.len() == 10].groupby("SUBJECT").st.min()
    last = exd[exd.en.str.len() == 10].groupby("SUBJECT").en.max()
    out = pd.DataFrame({
        "STUDYID": STUDY, "DOMAIN": "DM", "USUBJID": dm.SUBJECT.map(usubjid), "SUBJID": dm.SUBJECT.str[4:],
        "RFSTDTC": dm.SUBJECT.map(dm.set_index("SUBJECT").RANDDAT.map(iso_date)),
        "RFXSTDTC": dm.SUBJECT.map(first), "RFXENDTC": dm.SUBJECT.map(last),
        "DTHDTC": dm.SUBJECT.map(ds.set_index("SUBJECT").DTHDAT.map(iso_date)),
        "SITEID": dm.SITEID, "AGE": dm.AGE, "AGEU": "YEARS", "SEX": dm.SEX, "RACE": dm.RACE, "ETHNIC": dm.ETHNIC,
    })  # fmt: skip
    out["DTHFL"] = np.where(out.DTHDTC.fillna("").ne(""), "Y", "")
    return out.replace({"": np.nan})


def map_ae(forms: dict[str, pd.DataFrame], coding: pd.DataFrame | None = None) -> pd.DataFrame:
    """coding: verbatim -> (AEDECOD, AEBODSYS); by default the pilot's own coding of each verbatim."""
    ae = forms["AE"].sort_values(["SUBJECT", "AELINE"]).copy()
    if coding is None:
        src = sdtm("ae")
        coding = src.drop_duplicates("AETERM").set_index("AETERM")[["AEDECOD", "AEBODSYS"]]
    dm = map_dm(forms).set_index("USUBJID")
    out = pd.DataFrame({
        "STUDYID": STUDY, "DOMAIN": "AE", "USUBJID": ae.SUBJECT.map(usubjid).values,
        "AESPID": ae.AELINE.astype(str).values, "AETERM": ae.AETERM.values,
        "AEDECOD": ae.AETERM.map(coding.AEDECOD).values, "AEBODSYS": ae.AETERM.map(coding.AEBODSYS).values,
        "AESEV": ae.AESEV.values, "AESER": ae.AESER.values, "AEREL": ae.AEREL.values, "AEOUT": ae.AEOUT.values,
        "AESDTH": ae.AESDTH.values, "AESHOSP": ae.AESHOSP.values, "AESLIFE": ae.AESLIFE.values,
        "AESTDTC": ae.AESTDAT.map(iso_date).values, "AEENDTC": ae.AEENDAT.map(iso_date).values,
    })  # fmt: skip
    out["AESEQ"] = out.groupby("USUBJID").cumcount() + 1
    ref = out.USUBJID.map(dm.RFXSTDTC).fillna("")
    out["AESTDY"] = study_day(out.AESTDTC, ref)
    out["AEENDY"] = study_day(out.AEENDTC, ref)
    return out.replace({"": np.nan})


def map_vs(forms: dict[str, pd.DataFrame]) -> pd.DataFrame:
    vs = forms["VS"]
    units = {"SYSBP": "mmHg", "DIABP": "mmHg", "PULSE": "BEATS/MIN"}
    rows = []
    for test in ("SYSBP", "DIABP", "PULSE", "TEMP", "WEIGHT", "HEIGHT"):
        sub = vs[vs[test].notna()]
        u = sub[test + "U"] if test + "U" in sub else pd.Series(units[test], index=sub.index)
        val = pd.to_numeric(sub[test], errors="coerce")
        std = val.copy()
        stdu = u.copy()
        for raw, (fn, su) in TO_STD.items():
            m = u == raw
            std[m] = fn(val[m])
            stdu[m] = su
        rows.append(pd.DataFrame({
            "STUDYID": STUDY, "DOMAIN": "VS", "USUBJID": sub.SUBJECT.map(usubjid), "VSTESTCD": test,
            "VSORRES": val, "VSORRESU": u, "VSSTRESN": std.round(2), "VSSTRESU": stdu, "VISITNUM": sub.VISITNUM,
            "VISIT": sub.VISIT, "VSDTC": sub.VSDAT.map(iso_date), "VSTPT": sub.VSTPT.replace({"": np.nan}),
        }))  # fmt: skip
    out = pd.concat(rows).sort_values(["USUBJID", "VSTESTCD", "VISITNUM", "VSTPT"], na_position="first")
    out["VSSEQ"] = out.groupby("USUBJID").cumcount() + 1
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- round trip


def _cmp(mine: pd.DataFrame, ref: pd.DataFrame, keys: list[str], cols: list[str]) -> dict:
    a = mine[keys + cols].copy()
    b = ref[keys + cols].copy()
    for df in (a, b):
        for c in keys + cols:
            df[c] = df[c].map(
                lambda v: "" if pd.isna(v) else (f"{float(v):g}" if isinstance(v, (int, float, np.number)) else str(v))
            )
        df["_n"] = df.groupby(keys).cumcount()
    m = a.merge(b, on=keys + ["_n"], how="outer", suffixes=("", "_ref"), indicator=True)
    both = m[m._merge == "both"]
    diffs = {c: int((both[c] != both[c + "_ref"]).sum()) for c in cols}
    return {"records": len(a), "reference_records": len(b), "matched": len(both),
            "only_in_mapped": int((m._merge == "left_only").sum()), "only_in_reference": int((m._merge == "right_only").sum()),
            "values_compared": len(both) * len(cols), "values_differing": sum(diffs.values()),
            "differing_by_variable": {k: v for k, v in diffs.items() if v}}  # fmt: skip


def round_trip(forms: dict[str, pd.DataFrame]) -> dict:
    ref_ae, ref_dm, ref_vs = sdtm("ae"), sdtm("dm"), sdtm("vs")
    ae, dm, vs = map_ae(forms), map_dm(forms), map_vs(forms)
    ref_ae = ref_ae.sort_values(["USUBJID", "AESEQ"]).assign(
        AESPID=lambda d: (d.groupby("USUBJID").cumcount() + 1).astype(str)
    )
    ref_vs = ref_vs[ref_vs.VSORRES.notna()].copy()
    return {
        "DM": _cmp(dm, ref_dm, ["USUBJID"], ["SITEID", "AGE", "SEX", "RACE", "ETHNIC", "RFXSTDTC", "RFXENDTC", "DTHDTC"]),
        "AE": _cmp(ae, ref_ae, ["USUBJID", "AESPID"], ["AETERM", "AEDECOD", "AEBODSYS", "AESEV", "AESER", "AEREL",
                                                       "AEOUT", "AESTDTC", "AEENDTC", "AESTDY", "AEENDY"]),
        "VS": _cmp(vs, ref_vs, ["USUBJID", "VSTESTCD", "VISITNUM", "VSDTC", "VSTPT"], ["VSORRES", "VSORRESU", "VSSTRESN"]),
    }  # fmt: skip


# ---------------------------------------------------------------- conformance


def conformance(dm: pd.DataFrame, ae: pd.DataFrame, vs: pd.DataFrame) -> pd.DataFrame:
    issues = []

    def add(rule, domain, df, msg):
        for r in df.itertuples():
            issues.append({"rule": rule, "domain": domain, "usubjid": getattr(r, "USUBJID", ""), "message": msg(r)})

    for name, df, req in (("DM", dm, ["STUDYID", "DOMAIN", "USUBJID", "SUBJID", "SITEID", "SEX"]),
                          ("AE", ae, ["STUDYID", "DOMAIN", "USUBJID", "AESEQ", "AETERM", "AEDECOD"]),
                          ("VS", vs, ["STUDYID", "DOMAIN", "USUBJID", "VSSEQ", "VSTESTCD"])):  # fmt: skip
        for c in req:
            add("SD0002 required variable is null", name, df[df[c].isna() | (df[c].astype(str) == "")],
                lambda r, c=c: f"{c} is null")  # fmt: skip
    for name, df, seq in (("AE", ae, "AESEQ"), ("VS", vs, "VSSEQ")):
        add("SD0005 --SEQ not unique within subject", name, df[df.duplicated(["USUBJID", seq], keep=False)],
            lambda r: "duplicate sequence number")  # fmt: skip
    for name, df, cols in (
        ("AE", ae, ["AESTDTC", "AEENDTC"]),
        ("VS", vs, ["VSDTC"]),
        ("DM", dm, ["RFXSTDTC", "RFXENDTC"]),
    ):
        for c in cols:
            bad = df[df[c].notna() & ~df[c].astype(str).str.match(ISO)]
            add("SD0003 --DTC not ISO 8601", name, bad, lambda r, c=c: f"{c} = {getattr(r, c)}")
    for c in ("AESEV", "AESER", "AEOUT", "AEREL"):
        add("CT2002 value not in controlled terminology", "AE", ae[ae[c].notna() & ~ae[c].isin(CT[c])],
            lambda r, c=c: f"{c} = {getattr(r, c)}")  # fmt: skip
    add("CT2002 value not in controlled terminology", "DM", dm[~dm.SEX.isin(CT["SEX"])], lambda r: f"SEX = {r.SEX}")
    s, e = ae.AESTDTC.fillna(""), ae.AEENDTC.fillna("")
    full = (s.str.len() == 10) & (e.str.len() == 10)
    add("SD1202 start date after end date", "AE", ae[full & (s > e)], lambda r: f"{r.AESTDTC} > {r.AEENDTC}")
    add("SD1086 --DY is 0", "AE", ae[(ae.AESTDY == 0) | (ae.AEENDY == 0)], lambda r: "study day 0")
    add("SD0083 subject not in DM", "AE", ae[~ae.USUBJID.isin(dm.USUBJID)], lambda r: "USUBJID not in DM")
    add("SD0083 subject not in DM", "VS", vs[~vs.USUBJID.isin(dm.USUBJID)], lambda r: "USUBJID not in DM")
    return pd.DataFrame(issues, columns=["rule", "domain", "usubjid", "message"])
