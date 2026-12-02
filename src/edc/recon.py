"""Reconciliations between the EDC and the systems outside it, producing discrepancies in the same shape as edit
checks (so they flow into the same query workflow).

SAE reconciliation (SR01-SR04): every serious AE in the EDC should match a case in the safety database on subject
and event, with the same onset date and outcome, and every safety case should exist in the EDC.

Central lab reconciliation (LR01-LR03): every sample in the lab vendor's transfer should belong to a subject and visit
in the EDC, collected on the visit date.
"""

from __future__ import annotations

import pandas as pd

from .checks import query_id
from .forms import iso_date

SR = {
    "SR01": ("Serious AE missing from the safety database", "high"),
    "SR02": ("SAE onset date differs between EDC and safety database", "high"),
    "SR03": ("SAE outcome differs between EDC and safety database", "high"),
    "SR04": ("Safety case with no matching AE in the EDC", "high"),
    "LR01": ("Lab collection date differs from the visit date", "medium"),
    "LR02": ("Lab samples for a subject not in the EDC", "high"),
    "LR03": ("Lab samples for a visit not in the EDC", "medium"),
}


def _row(check: str, subject: str, recid: str, field: str, value: str, text: str, form: str) -> dict:
    name, sev = SR[check]
    return {"query_id": query_id(check, recid, field), "check": check, "check_name": name, "severity": sev,
            "check_type": "reconciliation", "site": str(subject)[:3], "subject": subject, "form": form, "recid": recid,
            "field": field, "value": value, "query_text": text}  # fmt: skip


def sae_recon(ae: pd.DataFrame, safety: pd.DataFrame) -> list[dict]:
    out = []
    edc = ae[ae.AESER.eq("Y")].copy()
    edc["key"] = edc.SUBJECT + "|" + edc.AETERM.str.upper().str.strip()
    sdb = safety.copy()
    sdb["key"] = sdb.SUBJECT + "|" + sdb.EVENT.str.upper().str.strip()
    matched = set()
    for r in edc.itertuples():
        hit = sdb[sdb.key == r.key]
        if hit.empty:
            out.append(_row("SR01", r.SUBJECT, r.RECID, "AESER", "Y",
                            f"Serious AE '{r.AETERM}' (onset {r.AESTDAT}) has no case in the safety database. Please "
                            "confirm an SAE report was submitted, or verify the seriousness.", "AE"))  # fmt: skip
            continue
        c = hit.iloc[0]
        matched.add(c.CASEID)
        onset = iso_date(r.AESTDAT)
        if onset and onset != c.ONSET:
            out.append(_row("SR02", r.SUBJECT, r.RECID, "AESTDAT", r.AESTDAT,
                            f"SAE '{r.AETERM}': onset {onset} in the EDC, {c.ONSET} in safety case {c.CASEID}. "
                            "Please verify the onset date.", "AE"))  # fmt: skip
        if r.AEOUT != c.OUTCOME:
            out.append(_row("SR03", r.SUBJECT, r.RECID, "AEOUT", r.AEOUT,
                            f"SAE '{r.AETERM}': outcome '{r.AEOUT}' in the EDC, '{c.OUTCOME}' in safety case "
                            f"{c.CASEID}. Please verify the outcome.", "AE"))  # fmt: skip
    for c in sdb[~sdb.CASEID.isin(matched)].itertuples():
        out.append(_row("SR04", c.SUBJECT, c.CASEID, "EVENT", c.EVENT,
                        f"Safety case {c.CASEID} ('{c.EVENT}', onset {c.ONSET}) has no matching serious AE in the "
                        "EDC. Please enter the AE or confirm it is not serious.", "AE"))  # fmt: skip
    return out


def lab_recon(lab: pd.DataFrame, sv: pd.DataFrame) -> list[dict]:
    out = []
    samples = lab.drop_duplicates(["SUBJECT", "VISIT", "COLLDAT"])[["SUBJECT", "VISIT", "COLLDAT"]]
    visits = sv.copy()
    visits["VISDAT_ISO"] = visits.VISDAT.map(iso_date)
    known = set(visits.SUBJECT)
    vd = visits.set_index(["SUBJECT", "VISIT"]).VISDAT_ISO.to_dict()
    for s in samples.itertuples():
        recid = f"LAB-{s.SUBJECT}-{s.VISIT}"
        if s.SUBJECT not in known:
            out.append(_row("LR02", s.SUBJECT, recid, "SUBJECT", s.SUBJECT,
                            f"The central lab sent results for subject {s.SUBJECT} ({s.VISIT}, collected {s.COLLDAT}), "
                            "who is not in the EDC. Please confirm the subject number on the requisition.", "LAB"))  # fmt: skip
            continue
        if (s.SUBJECT, s.VISIT) not in vd:
            if s.VISIT.startswith(("UNSCHEDULED", "AE FOLLOW", "RETRIEVAL")):
                continue
            out.append(_row("LR03", s.SUBJECT, recid, "VISIT", s.VISIT,
                            f"The central lab has samples for {s.VISIT} (collected {s.COLLDAT}) but the visit is not "
                            "in the EDC. Please enter the visit or confirm the visit label.", "LAB"))  # fmt: skip
            continue
        v = vd[(s.SUBJECT, s.VISIT)]
        if s.VISIT.startswith("SCREENING"):
            continue  # screening labs may be drawn on any day of the screening period
        if v and isinstance(s.COLLDAT, str) and len(s.COLLDAT) == 10 and len(v) == 10:
            gap = abs((pd.Timestamp(s.COLLDAT) - pd.Timestamp(v)).days)
            if gap > 1:
                out.append(_row("LR01", s.SUBJECT, recid, "COLLDAT", s.COLLDAT,
                                f"{s.VISIT}: lab samples collected {s.COLLDAT}, visit date in the EDC {v} ({gap} days "
                                "apart). Please verify the visit date.", "LAB"))  # fmt: skip
    return out


def reconcile(forms: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = sae_recon(forms["AE"], forms["SAFETY"]) + lab_recon(forms["LAB"], forms["SV"])
    return pd.DataFrame(rows).drop_duplicates("query_id").reset_index(drop=True) if rows else pd.DataFrame()
