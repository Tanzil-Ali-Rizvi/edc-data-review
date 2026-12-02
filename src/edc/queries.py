"""Query management: the life of each query, from the check run that opened it to the site's answer and the data
manager's closure, and the metrics a study team watches (open queries, aging, time to resolution by site).

The discrepancies are real outputs of the checks. The timeline around them is SIMULATED, because the CDISC pilot
contains no query history: each site gets its own typical response time, sites answer queries on planted errors by
correcting the data, and answer queries on the original data by correcting it or confirming it as correct. The
corrections are then applied and the checks re-run on the next transfer, which closes the fixed queries automatically,
exactly as an EDC does.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .checks import CUT_DATE
from .forms import iso_date

SEED = 7
# The programmed checks went live on this date, as a pre-lock cleaning sweep: data entered earlier is checked on the
# first run, newer data on the weekly run after it is entered. (A common real situation: checks programmed late.)
GO_LIVE = date(2015, 2, 16)


def record_dates(forms: dict[str, pd.DataFrame]) -> dict[str, date]:
    """The date each record was collected (its visit or start date), to time when its query could open."""
    out: dict[str, date] = {}
    for form, col in (("SV", "VISDAT"), ("VS", "VSDAT"), ("AE", "AESTDAT"), ("CM", "CMSTDAT"), ("EX", "EXSTDAT"),
                      ("DS", "DSSTDAT"), ("DM", "ICDAT")):  # fmt: skip
        df = forms[form]
        for rec, d in zip(df.RECID, df[col], strict=True):
            iso = iso_date(d)
            if len(iso) >= 7 and iso[:4] < "2016":
                out[rec] = date.fromisoformat(iso if len(iso) == 10 else iso + "-15")
    return out


def simulate(queries: pd.DataFrame, forms: dict[str, pd.DataFrame], planted: pd.DataFrame, cut: date = CUT_DATE,
             seed: int = SEED) -> pd.DataFrame:  # fmt: skip
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    dates = record_dates(forms)
    sites = sorted(queries.site.unique())
    # a site's median days to answer a query: most sites answer within one to two weeks, a few are slow
    median = {s: float(nrng.choice([4, 6, 8, 10, 12, 18, 30])) for s in sites}
    planted_recs = set(zip(planted.expect_check, planted.recid, strict=True))
    planted_any = set(planted.recid)
    rows = []
    fallback = date(2014, 6, 1)
    last: dict[str, date] = {}
    for r, d in dates.items():
        subj = "-".join(r.split("-")[1:3])
        if d <= cut and d > last.get(subj, date.min):
            last[subj] = d
    for q in queries.itertuples():
        base = dates.get(q.recid)
        if base is None or base > cut:
            base = last.get(q.subject, fallback)
        entry = base + timedelta(days=rng.randint(2, 12))  # site enters the data
        entry = max(entry, GO_LIVE - timedelta(days=1))
        opened = entry + timedelta(days=(7 - entry.weekday()) % 7 or 7)  # next weekly check run (Monday)
        answer_days = max(1, int(nrng.lognormal(np.log(median[q.site]), 0.6)))
        answered = opened + timedelta(days=answer_days)
        requery = rng.random() < 0.08  # the first answer did not resolve it
        if requery:
            answered += timedelta(days=max(1, int(nrng.lognormal(np.log(median[q.site]), 0.6))))
        closed = answered + timedelta(days=rng.randint(1, 5))  # data manager reviews the answer
        is_planted = (q.check, q.recid) in planted_recs or q.recid in planted_any
        resolution = "data corrected" if is_planted or rng.random() < 0.3 else "confirmed as correct"
        status = "closed" if closed <= cut else "answered" if answered <= cut else "open"
        rows.append({**q._asdict(), "planted": is_planted, "opened": opened, "answered": answered if answered <= cut else None,
                     "closed": closed if status == "closed" else None, "status": status,
                     "resolution": resolution if status == "closed" else "", "requeried": requery,
                     "days_open": ((closed if status == "closed" else cut) - opened).days})  # fmt: skip
    out = pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")
    return out[out.opened <= cut].reset_index(drop=True)


def apply_corrections(
    forms: dict[str, pd.DataFrame], planted: pd.DataFrame, corrected: set[str]
) -> dict[str, pd.DataFrame]:
    """Reverts the planted errors whose queries were closed as 'data corrected' (the site's fix), for the next transfer."""
    f = {k: v.copy() for k, v in forms.items()}
    for p in planted[planted.recid.isin(corrected)].itertuples():
        if p.form == "AE" and p.kind == "duplicate_ae":
            f["AE"] = f["AE"][p.recid != f["AE"].RECID]
        elif p.form == "LAB":
            continue  # vendor transfers are corrected by the vendor, outside this simulation
        elif p.form == "SAFETY":
            continue
        else:
            df = f[p.form]
            m = p.recid == df.RECID
            orig: object = p.original
            if pd.api.types.is_numeric_dtype(df[p.field]) or p.field in ("SYSBP", "DIABP", "TEMP", "WEIGHT", "AGE"):
                orig = float(p.original) if p.original else np.nan
            df.loc[m, p.field] = orig
            if p.kind == "bp_swapped":
                df.loc[m, "DIABP"] = float(p.planted)  # the planted systolic was the true diastolic
    return f


def metrics(q: pd.DataFrame, cut: date = CUT_DATE) -> dict:
    closed = q[q.status == "closed"]
    open_ = q[q.status != "closed"]
    age = (pd.Timestamp(cut) - pd.to_datetime(open_.opened)).dt.days
    by_site = (
        q.groupby("site")
        .agg(queries=("query_id", "size"), open=("status", lambda s: (s != "closed").sum()))
        .reset_index()
    )
    by_site["median_days_to_close"] = by_site.site.map(closed.groupby("site").days_open.median())
    return {
        "queries": len(q),
        "closed": len(closed),
        "open_or_answered": len(open_),
        "median_days_to_close": float(closed.days_open.median()) if len(closed) else None,
        "p90_days_to_close": float(closed.days_open.quantile(0.9)) if len(closed) else None,
        "requery_rate": float(q.requeried.mean()) if len(q) else 0.0,
        "resolved_by_correction": int((closed.resolution == "data corrected").sum()),
        "confirmed_as_correct": int((closed.resolution == "confirmed as correct").sum()),
        "aging": {
            "0-14 days": int((age <= 14).sum()),
            "15-30 days": int(((age > 14) & (age <= 30)).sum()),
            "31-60 days": int(((age > 30) & (age <= 60)).sum()),
            "over 60 days": int((age > 60).sum()),
        },
        "by_site": by_site.to_dict(orient="records"),
    }
