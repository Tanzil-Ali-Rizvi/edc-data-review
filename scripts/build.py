"""The whole data-cleaning cycle, end to end, with no API keys:

1. EDC export: the pilot's SDTM turned back into CRF tables (data/edc/original), then errors planted (transfer 1)
2. edit checks + SAE and lab reconciliation on transfer 1 -> discrepancies -> queries
3. score the checks against the planted-error key, and list what they found in the original data
4. query lifecycle (simulated site responses) and the metrics a study team tracks
5. the sites' corrections applied -> transfer 2 -> checks re-run (fixed queries close themselves)
6. SDTM: map the original export and check it reproduces the published pilot SDTM; map transfer 2 and run
   conformance rules; show which planted errors would have reached the submission if left uncleaned
7. database-lock readiness at the data cut

  python scripts/build.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edc.checks import CUT_DATE, load_spec, run_checks  # noqa: E402
from edc.forms import build  # noqa: E402
from edc.plant import plant  # noqa: E402
from edc.queries import GO_LIVE, apply_corrections, metrics, simulate  # noqa: E402
from edc.recon import SR, lab_recon, reconcile  # noqa: E402
from edc.sdtm import conformance, map_ae, map_dm, map_vs, round_trip  # noqa: E402

DATA = ROOT / "data" / "edc"
OUT = ROOT / "results"


def write_forms(forms: dict[str, pd.DataFrame], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in forms.items():
        if name == "LAB":  # mtime 0 so the file is byte-identical on every build
            df.to_csv(folder / "LAB.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        else:
            df.to_csv(folder / f"{name}.csv", index=False)


def discrepancies(forms: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = [run_checks(forms)]
    if "SAFETY" in forms:
        parts.append(reconcile(forms))
    return pd.concat(parts, ignore_index=True)


def evaluate(q1: pd.DataFrame, q0: pd.DataFrame, key: pd.DataFrame) -> dict:
    """Per check: planted errors it should catch and did; how often it fired on the original (unplanted) data."""
    key = key.copy()
    key["caught"] = key.apply(lambda r: bool(((q1.check == r.expect_check) & (q1.recid == r.recid)).any()), axis=1)
    key["caught_by_any_check"] = key.recid.isin(set(q1.recid))
    names = {c.id: c.name for c in load_spec()} | {k: v[0] for k, v in SR.items()}
    per = []
    for cid in sorted(set(names) | set(key.expect_check)):
        k = key[key.expect_check == cid]
        per.append({"check": cid, "name": names.get(cid, ""), "planted": len(k), "caught": int(k.caught.sum()),
                    "fired_on_original_data": int((q0.check == cid).sum()), "fired_on_transfer_1": int((q1.check == cid).sum())})  # fmt: skip
    return {"planted": len(key), "caught": int(key.caught.sum()), "caught_by_any_check": int(key.caught_by_any_check.sum()),
            "per_check": per, "missed": key[~key.caught].to_dict(orient="records")}  # fmt: skip


def main() -> None:
    OUT.mkdir(exist_ok=True)
    original = build()
    write_forms(original, DATA / "original")
    t1, key = plant(original)
    write_forms(t1, DATA / "transfer_1")
    key.to_csv(DATA / "planted_errors.csv", index=False)

    # the original pilot data (it has no safety database, so no SAE reconciliation)
    q0 = pd.concat([run_checks(original), pd.DataFrame(lab_recon(original["LAB"], original["SV"]))], ignore_index=True)
    q1 = discrepancies(t1)
    q0.to_csv(OUT / "discrepancies_original.csv", index=False)
    q1.to_csv(OUT / "discrepancies_transfer_1.csv", index=False)
    ev = evaluate(q1, q0, key)

    log = simulate(q1, t1, key)
    log.to_csv(OUT / "query_log.csv", index=False)
    m = metrics(log)

    fixed = set(log[(log.status == "closed") & (log.resolution == "data corrected") & log.planted].recid)
    t2 = apply_corrections(t1, key, fixed)
    write_forms({k: v for k, v in t2.items() if k != "LAB"}, DATA / "transfer_2")
    q2 = discrepancies(t2)
    q2.to_csv(OUT / "discrepancies_transfer_2.csv", index=False)
    planted_q = q1.merge(key[["expect_check", "recid"]], left_on=["check", "recid"], right_on=["expect_check", "recid"])
    fixed_q = planted_q[planted_q.recid.isin(fixed) & ~planted_q.check.str.match(r"^(SR|LR)")]
    transfers = {
        "transfer_1_discrepancies": len(q1),
        "transfer_2_discrepancies": len(q2),
        "closed_automatically": len(set(q1.query_id) - set(q2.query_id)),
        "planted_queries_corrected_by_sites": len(fixed_q),
        "of_which_still_firing": int(fixed_q.query_id.isin(set(q2.query_id)).sum()),
        "new_in_transfer_2": len(set(q2.query_id) - set(q1.query_id)),
    }

    rt = round_trip(original)
    dm2, ae2, vs2 = map_dm(t2), map_ae(t2), map_vs(t2)
    conf_orig = conformance(map_dm(original), map_ae(original), map_vs(original))
    conf_t1 = conformance(map_dm(t1), map_ae(t1), map_vs(t1))
    conf_t2 = conformance(dm2, ae2, vs2)
    conf_t2.to_csv(OUT / "sdtm_conformance_transfer_2.csv", index=False)
    rt_t1 = round_trip(t1)

    open_q = log[log.status != "closed"]
    lock = {
        "data_cut": str(CUT_DATE),
        "checks_live_since": str(GO_LIVE),
        "open_queries": int((open_q.status == "open").sum()),
        "answered_awaiting_review": int((open_q.status == "answered").sum()),
        "open_high_severity": int((open_q.severity == "high").sum()),
        "unreconciled_sae_discrepancies": int(q2.check.str.startswith("SR").sum()),
        "lab_reconciliation_discrepancies": int(q2.check.str.startswith("LR").sum()),
        "sdtm_conformance_issues_transfer_2": len(conf_t2),
        "ready_to_lock": bool(len(open_q) == 0 and not q2.check.str.startswith("SR").any()),
    }
    summary = {"checks": ev, "queries": m, "transfers": transfers, "lock_readiness": lock,
               "sdtm": {"round_trip_original": rt, "round_trip_transfer_1_uncleaned": rt_t1,
                        "conformance": {"original": len(conf_orig), "transfer_1_uncleaned": len(conf_t1),
                                        "transfer_2_after_cleaning": len(conf_t2)},
                        "conformance_rules_transfer_1": conf_t1.groupby("rule").size().to_dict()}}  # fmt: skip
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "checks"}, indent=1, default=str)[:4000])
    print(
        f"checks: {ev['caught']}/{ev['planted']} planted errors caught by the expected check "
        f"({ev['caught_by_any_check']} by some check)"
    )


if __name__ == "__main__":
    main()
