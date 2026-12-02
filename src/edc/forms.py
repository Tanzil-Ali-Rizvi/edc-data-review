"""Turns the CDISC pilot study's SDTM datasets back into what an EDC system exports: one table per case report form
(CRF), with dates as the site typed them (DD-MON-YYYY, UN for unknown parts), record ids, and data that belongs
outside the EDC (central lab results, the safety database) as separate vendor transfers.

The study is CDISCPILOT01, the CDISC SDTM/ADaM pilot: a 26-week trial of xanomeline patches in mild-to-moderate
Alzheimer's disease, 306 subjects at 17 sites. Source: github.com/pharmaverse/pharmaversesdtm (Apache 2.0), from
github.com/cdisc-org/sdtm-adam-pilot-project.

Reverse-engineering choices are written next to each form. Field names follow CDASH where one exists.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "source"
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def sdtm(name: str) -> pd.DataFrame:
    return pd.read_csv(SOURCE / f"{name}.csv.gz", low_memory=False)


def edc_date(iso: object) -> str:
    """ISO 8601 (possibly partial) -> the DD-MON-YYYY string an EDC export shows; unknown parts are UN / UNK."""
    if not isinstance(iso, str) or not iso.strip():
        return ""
    p = iso.strip()[:10].split("-")
    y = p[0]
    m = MONTHS[int(p[1]) - 1] if len(p) > 1 and p[1] else "UNK"
    d = p[2] if len(p) > 2 and p[2] else "UN"
    return f"{d}-{m}-{y}"


def iso_date(edc: object) -> str:
    """DD-MON-YYYY (with UN/UNK) -> ISO 8601, partial where the site left parts unknown. '' if unparseable."""
    if not isinstance(edc, str) or not edc.strip():
        return ""
    try:
        d, m, y = edc.strip().upper().split("-")
        if not (len(y) == 4 and y.isdigit()):
            return ""
        if m == "UNK":
            return y
        mm = f"{MONTHS.index(m) + 1:02d}"
        if d == "UN":
            return f"{y}-{mm}"
        out = f"{y}-{mm}-{int(d):02d}"
        date.fromisoformat(out)  # rejects 31-FEB and the like
        return out
    except (ValueError, IndexError):
        return ""


def subject(usubjid: str) -> str:
    """01-701-1015 -> 701-1015 (site-subject, as sites write it)."""
    return usubjid.split("-", 1)[1]


def build() -> dict[str, pd.DataFrame]:
    dm, sv, ae, cm, ex, ds, vs, lb = (sdtm(n) for n in ("dm", "sv", "ae", "cm", "ex", "ds", "vs", "lb"))
    forms: dict[str, pd.DataFrame] = {}

    # Visit dates. One row per visit the subject attended.
    v = sv[["USUBJID", "VISITNUM", "VISIT", "SVSTDTC"]].copy()
    v["SUBJECT"] = v.USUBJID.map(subject)
    v["SITEID"] = v.SUBJECT.str[:3]
    v["VISDAT"] = v.SVSTDTC.map(edc_date)
    v["RECID"] = "SV-" + v.SUBJECT + "-" + v.VISITNUM.map(lambda x: f"{x:g}")
    forms["SV"] = v[["SITEID", "SUBJECT", "RECID", "VISITNUM", "VISIT", "VISDAT"]].sort_values(["SUBJECT", "VISITNUM"])

    # Demographics. The pilot has no informed-consent date (RFICDTC is empty), so consent is taken as the first
    # screening visit, the earliest date a subject can have been consented by. Randomisation comes from DS.
    first = sv[sv.VISIT == "SCREENING 1"].set_index("USUBJID").SVSTDTC
    rand = ds[ds.DSDECOD == "RANDOMIZED"].set_index("USUBJID").DSSTDTC
    d = dm.copy()
    d["SUBJECT"] = d.USUBJID.map(subject)
    d["SITEID"] = d.SUBJECT.str[:3]
    d["ICDAT"] = d.USUBJID.map(first).map(edc_date)
    d["RANDDAT"] = d.USUBJID.map(rand).map(edc_date)
    d["RECID"] = "DM-" + d.SUBJECT
    forms["DM"] = d[["SITEID", "SUBJECT", "RECID", "ICDAT", "AGE", "SEX", "RACE", "ETHNIC", "RANDDAT"]].sort_values(
        "SUBJECT"
    )

    # Vital signs: one CRF row per visit and time point (lying, standing 1 and 3 minutes); temperature, weight and
    # height are recorded once per visit.
    vv = vs.copy()
    vv["SUBJECT"] = vv.USUBJID.map(subject)
    vv["VSTPT"] = vv.VSTPT.fillna("")
    keys = ["SUBJECT", "VISITNUM", "VISIT", "VSDTC", "VSTPT"]
    w = vv.pivot_table(index=keys, columns="VSTESTCD", values="VSORRES", aggfunc="first").reset_index()
    u = vv.pivot_table(index=keys, columns="VSTESTCD", values="VSORRESU", aggfunc="first").reset_index()
    w.columns.name = u.columns.name = None
    w = w.merge(u[keys + ["TEMP", "WEIGHT", "HEIGHT"]].rename(columns={"TEMP": "TEMPU", "WEIGHT": "WEIGHTU",
                                                                        "HEIGHT": "HEIGHTU"}), on=keys, how="left")  # fmt: skip
    for c in ("TEMPU", "WEIGHTU", "HEIGHTU"):
        w[c] = w[c].fillna("")
    w["SITEID"] = w.SUBJECT.str[:3]
    w["VSDAT"] = w.VSDTC.map(edc_date)
    w = w.sort_values(["SUBJECT", "VISITNUM", "VSTPT"]).reset_index(drop=True)
    w["RECID"] = "VS-" + w.SUBJECT + "-" + (w.groupby("SUBJECT").cumcount() + 1).astype(str).str.zfill(3)
    cols = ["SITEID", "SUBJECT", "RECID", "VISITNUM", "VISIT", "VSDAT", "VSTPT", "SYSBP", "DIABP", "PULSE",
            "TEMP", "TEMPU", "WEIGHT", "WEIGHTU", "HEIGHT", "HEIGHTU"]  # fmt: skip
    forms["VS"] = w[cols]

    # Adverse events log. AEONGO is a CRF tick box; in SDTM it shows only as a missing end date.
    a = ae.sort_values(["USUBJID", "AESEQ"]).copy()
    a["SUBJECT"] = a.USUBJID.map(subject)
    a["SITEID"] = a.SUBJECT.str[:3]
    a["AELINE"] = a.groupby("SUBJECT").cumcount() + 1
    a["RECID"] = "AE-" + a.SUBJECT + "-" + a.AELINE.astype(str).str.zfill(3)
    a["AESTDAT"] = a.AESTDTC.map(edc_date)
    a["AEENDAT"] = a.AEENDTC.map(edc_date)
    a["AEONGO"] = a.AEENDTC.isna().map({True: "Y", False: "N"})
    for c in ("AESDTH", "AESLIFE", "AESHOSP", "AESDISAB", "AESCONG", "AESMIE"):
        src = "AESOD" if c == "AESMIE" else c
        a[c] = a[src].fillna("N") if src in a else "N"
    a["AEACN"] = a.AEACN.fillna("")
    cols = ["SITEID", "SUBJECT", "RECID", "AELINE", "AETERM", "AESTDAT", "AEENDAT", "AEONGO", "AESEV", "AESER",
            "AESDTH", "AESLIFE", "AESHOSP", "AESDISAB", "AESCONG", "AESMIE", "AEREL", "AEACN", "AEOUT"]  # fmt: skip
    forms["AE"] = a[cols]

    # Concomitant medications log. SDTM repeats each medication at every visit; the CRF log has it once.
    c = (
        cm.drop_duplicates(["USUBJID", "CMTRT", "CMSTDTC", "CMENDTC", "CMDOSE"])
        .sort_values(["USUBJID", "CMSEQ"])
        .copy()
    )
    c["SUBJECT"] = c.USUBJID.map(subject)
    c["SITEID"] = c.SUBJECT.str[:3]
    c["CMLINE"] = c.groupby("SUBJECT").cumcount() + 1
    c["RECID"] = "CM-" + c.SUBJECT + "-" + c.CMLINE.astype(str).str.zfill(3)
    c["CMSTDAT"] = c.CMSTDTC.map(edc_date)
    c["CMENDAT"] = c.CMENDTC.map(edc_date)
    c["CMONGO"] = (c.CMENRTPT == "ONGOING").map({True: "Y", False: "N"})
    c["CMINDC"] = c.CMINDC.fillna("")
    cols = ["SITEID", "SUBJECT", "RECID", "CMLINE", "CMTRT", "CMINDC", "CMDOSE", "CMDOSU", "CMDOSFRQ", "CMROUTE",
            "CMSTDAT", "CMENDAT", "CMONGO"]  # fmt: skip
    forms["CM"] = c[cols]

    # Study drug: patch application periods.
    e = ex.sort_values(["USUBJID", "EXSEQ"]).copy()
    e["SUBJECT"] = e.USUBJID.map(subject)
    e["SITEID"] = e.SUBJECT.str[:3]
    e["RECID"] = "EX-" + e.SUBJECT + "-" + (e.groupby("SUBJECT").cumcount() + 1).astype(str).str.zfill(3)
    e["EXSTDAT"] = e.EXSTDTC.map(edc_date)
    e["EXENDAT"] = e.EXENDTC.map(edc_date)
    forms["EX"] = e[["SITEID", "SUBJECT", "RECID", "VISIT", "EXTRT", "EXDOSE", "EXDOSU", "EXSTDAT", "EXENDAT"]]

    # End of study (disposition), with the death date from DM.
    s = ds[ds.DSCAT == "DISPOSITION EVENT"].copy()
    s["SUBJECT"] = s.USUBJID.map(subject)
    s["SITEID"] = s.SUBJECT.str[:3]
    s["DSSTDAT"] = s.DSSTDTC.map(edc_date)
    s["DTHDAT"] = s.USUBJID.map(dm.set_index("USUBJID").DTHDTC).map(edc_date)
    s["RECID"] = "DS-" + s.SUBJECT
    forms["DS"] = s[["SITEID", "SUBJECT", "RECID", "DSDECOD", "DSTERM", "DSSTDAT", "DTHDAT"]].sort_values("SUBJECT")

    # Medical history (conditions present before the study).
    mh = sdtm("mh")
    m = mh.copy()
    m["SUBJECT"] = m.USUBJID.map(subject)
    m["SITEID"] = m.SUBJECT.str[:3]
    m["RECID"] = "MH-" + m.SUBJECT + "-" + (m.groupby("SUBJECT").cumcount() + 1).astype(str).str.zfill(3)
    m["MHSTDAT"] = m.MHSTDTC.map(edc_date)
    forms["MH"] = m[["SITEID", "SUBJECT", "RECID", "MHTERM", "MHCAT", "MHSTDAT"]]

    # Central laboratory transfer (not entered in the EDC; reconciled against EDC visit dates).
    lab = lb.copy()
    lab["SUBJECT"] = lab.USUBJID.map(subject)
    lab["SITEID"] = lab.SUBJECT.str[:3]
    lab["COLLDAT"] = lab.LBDTC.str[:10]
    forms["LAB"] = lab[["SITEID", "SUBJECT", "VISIT", "COLLDAT", "LBCAT", "LBTESTCD", "LBTEST", "LBORRES",
                        "LBORRESU", "LBORNRLO", "LBORNRHI", "LBNRIND"]]  # fmt: skip
    return forms


def dictionary() -> pd.DataFrame:
    """The MedDRA terms the pilot's own adverse events were coded to (LLT -> PT -> SOC), as the coding target.
    MedDRA itself is licensed; only terms already published in the pilot data are used."""
    ae = sdtm("ae")
    cols = ["AELLT", "AELLTCD", "AEDECOD", "AEPTCD", "AEHLT", "AEHLGT", "AEBODSYS", "AESOC"]
    d = ae[cols].drop_duplicates().rename(columns={"AELLT": "LLT", "AELLTCD": "LLT_CODE", "AEDECOD": "PT",
                                                   "AEPTCD": "PT_CODE", "AEHLT": "HLT", "AEHLGT": "HLGT",
                                                   "AEBODSYS": "SOC", "AESOC": "SOC_FULL"})  # fmt: skip
    return d.sort_values(["SOC", "PT", "LLT"]).reset_index(drop=True)
