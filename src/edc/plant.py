"""Plants known data errors into the EDC export, so every edit check can be measured against an answer key.

Each planted error is the kind of mistake that reaches real EDC databases: a transposed blood pressure, a weight typed
in kilograms on a pounds field, a visit dated before consent, a serious adverse event with no seriousness criterion,
a medication whose indication is an event never reported, a lab sample whose date doesn't match the visit. The key
(data/edc/planted_errors.csv) records the record, field, original and planted values and which check should catch
it. Planting is seeded, so the same errors are planted on every build.

The original pilot data also contains real inconsistencies; those are reported separately as "found in the original
data", never counted as planted catches.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

import pandas as pd

from .forms import MONTHS, edc_date, iso_date

SEED = 20261202


@dataclass
class Planted:
    id: str
    kind: str
    form: str
    recid: str
    subject: str
    field: str
    original: str
    planted: str
    expect_check: str
    note: str = ""


def _shift(edc: str, days: int) -> str:
    iso = iso_date(edc)
    if len(iso) != 10:
        return edc
    return edc_date((pd.Timestamp(iso) + pd.Timedelta(days=days)).strftime("%Y-%m-%d"))


class Planter:
    def __init__(self, forms: dict[str, pd.DataFrame], seed: int = SEED):
        self.f = {k: v.copy().reset_index(drop=True) for k, v in forms.items()}
        self.rng = random.Random(seed)
        self.key: list[Planted] = []
        self.used: set[tuple[str, str]] = set()  # (form, recid) already edited: one planted error per record

    # ---------------------------------------------------------------- helpers
    def pick(self, form: str, mask: pd.Series, n: int) -> list[int]:
        df = self.f[form]
        idx = [i for i in df.index[mask] if (form, str(df.at[i, "RECID"])) not in self.used]
        chosen = self.rng.sample(idx, min(n, len(idx)))
        for i in chosen:
            self.used.add((form, str(df.at[i, "RECID"])))
        return chosen

    def set(self, form: str, i: int, field: str, value, kind: str, check: str, note: str = "") -> None:
        df = self.f[form]
        orig = df.at[i, field]
        if field in df and pd.api.types.is_numeric_dtype(df[field]) and isinstance(value, str):
            df[field] = df[field].astype(object)
        df.at[i, field] = value
        rec = str(df.at[i, "RECID"])
        self.key.append(Planted(f"P{len(self.key) + 1:03d}", kind, form, rec, str(df.at[i, "SUBJECT"]), field,
                                "" if pd.isna(orig) else str(orig), str(value), check, note))  # fmt: skip

    # ---------------------------------------------------------------- the error catalogue
    def plant_all(self) -> None:
        vs, ae, cm = self.f["VS"], self.f["AE"], self.f["CM"]
        lying = vs.VSTPT.str.startswith("AFTER LYING") & vs.SYSBP.notna()
        for i in self.pick("VS", lying, 6):  # a digit added or dropped
            v = int(vs.at[i, "SYSBP"])
            self.set("VS", i, "SYSBP", float(v * 10 if self.rng.random() < 0.5 else v // 10), "bp_typo", "VS01")
        for i in self.pick("VS", lying & (vs.SYSBP - vs.DIABP > 25), 6):  # systolic and diastolic swapped
            s, d = vs.at[i, "SYSBP"], vs.at[i, "DIABP"]
            self.set("VS", i, "SYSBP", d, "bp_swapped", "VS03", f"diastolic now {s}")
            vs.at[i, "DIABP"] = s
        for i in self.pick("VS", vs.TEMPU.eq("F") & vs.TEMP.notna(), 5):  # Celsius value on a Fahrenheit field
            c = round((vs.at[i, "TEMP"] - 32) * 5 / 9, 1)
            self.set("VS", i, "TEMP", c, "temp_wrong_unit", "VS05")
        later = vs.WEIGHTU.eq("LB") & vs.WEIGHT.notna() & ~vs.VISIT.str.startswith("SCREENING")
        for i in self.pick("VS", later, 5):  # kilograms on a pounds field
            self.set("VS", i, "WEIGHT", round(vs.at[i, "WEIGHT"] / 2.2046, 1), "weight_wrong_unit", "VS06")
        for i in self.pick("VS", vs.VSDAT.ne("") & vs.VISIT.str.startswith("WEEK"), 4):  # year typo into the future
            d = vs.at[i, "VSDAT"]
            self.set("VS", i, "VSDAT", d[:-4] + "2041", "future_date", "DT01")

        sv = self.f["SV"]
        base = sv.VISIT.isin(["SCREENING 2", "BASELINE"])
        for i in self.pick("SV", base, 4):  # visit dated a month before consent
            d = sv.at[i, "VISDAT"]
            m = MONTHS.index(d[3:6])
            new = d[:3] + MONTHS[(m - 1) % 12] + "-" + (str(int(d[-4:]) - 1) if m == 0 else d[-4:])
            self.set("SV", i, "VISDAT", new, "visit_before_consent", "DT02")
        for i in self.pick("SV", sv.VISIT.eq("WEEK 8"), 4):  # week 8 dated before week 6 (day and month typo)
            self.set("SV", i, "VISDAT", _shift(sv.at[i, "VISDAT"], -30), "visits_out_of_order", "DT03")

        ended = ae.AEENDAT.ne("") & ae.AESTDAT.str.len().eq(11) & ~ae.AESTDAT.str.startswith("UN")
        for i in self.pick("AE", ended & ae.AEENDAT.ne(ae.AESTDAT), 6):  # end date before start date
            self.set(
                "AE", i, "AEENDAT", _shift(ae.at[i, "AESTDAT"], -self.rng.randint(3, 40)), "ae_end_before_start", "AE01"
            )
        for i in self.pick("AE", ended, 5):
            self.set("AE", i, "AEONGO", "Y", "ae_ongoing_with_end_date", "AE02")
        nonser = ae.AESER.eq("N")
        no_crit = ae[["AESDTH", "AESLIFE", "AESHOSP", "AESDISAB", "AESCONG", "AESMIE"]].ne("Y").all(axis=1)
        for i in self.pick("AE", nonser & no_crit & ae.AESEV.eq("SEVERE"), 5):
            self.set("AE", i, "AESER", "Y", "serious_without_criterion", "AE03")
        for i in self.pick("AE", nonser & ae.AESEV.ne("MILD"), 5):
            self.set("AE", i, "AESHOSP", "Y", "criterion_but_not_serious", "AE04")
        for field in ("AESEV", "AEREL", "AEOUT"):
            for i in self.pick("AE", ae[field].ne(""), 2):
                self.set("AE", i, field, "", "required_field_missing", "AE05")
        alive_subj = set(self.f["DS"].loc[self.f["DS"].DTHDAT.eq(""), "SUBJECT"])
        for i in self.pick("AE", ae.SUBJECT.isin(alive_subj) & ae.AEOUT.eq("RECOVERED/RESOLVED"), 3):
            self.set("AE", i, "AEOUT", "FATAL", "fatal_outcome_no_death", "AE06")
        for i in self.pick("AE", ae.AESTDAT.str.len().eq(11) & ~ae.AESTDAT.str.startswith("UN"), 4):  # impossible date
            d = ae.at[i, "AESTDAT"]
            self.set("AE", i, "AESTDAT", ("31-FEB-" if self.rng.random() < 0.5 else d[:3] + "JNU-") + d[-4:],
                     "invalid_date", "DT00")  # fmt: skip
        for i in self.pick("AE", ended & ae.AESER.eq("N"), 4):  # the same event entered twice
            dup = ae.loc[[i]].copy()
            n = int(ae.loc[dup.SUBJECT.iloc[0] == ae.SUBJECT, "AELINE"].max()) + 1
            dup["AELINE"] = n
            dup["RECID"] = f"AE-{dup.SUBJECT.iloc[0]}-{n:03d}"
            self.f["AE"] = ae = pd.concat([ae, dup], ignore_index=True)
            self.key.append(Planted(f"P{len(self.key) + 1:03d}", "duplicate_ae", "AE", dup.RECID.iloc[0],
                                    dup.SUBJECT.iloc[0], "AETERM", "", dup.AETERM.iloc[0], "AE08",
                                    f"copy of {ae.at[i, 'RECID']}"))  # fmt: skip
            self.used.add(("AE", dup.RECID.iloc[0]))

        cm_dated = cm.CMSTDAT.str.len().eq(11) & ~cm.CMSTDAT.str.startswith("UN") & cm.CMENDAT.ne("")
        for i in self.pick("CM", cm_dated, 5):
            self.set(
                "CM", i, "CMENDAT", _shift(cm.at[i, "CMSTDAT"], -self.rng.randint(5, 60)), "cm_end_before_start", "CM01"
            )
        ae_terms = {s: set(g.AETERM) for s, g in ae.groupby("SUBJECT")}
        for i in self.pick("CM", cm.CMINDC.eq(""), 5):
            term = self.rng.choice([t for t in ("HEADACHE", "NAUSEA", "RASH", "INSOMNIA", "BACK PAIN")
                                    if t not in ae_terms.get(cm.at[i, "SUBJECT"], set())])  # fmt: skip
            self.set("CM", i, "CMINDC", term, "cm_indication_not_reported_as_ae", "CM02")

        ex, ds = self.f["EX"], self.f["DS"]
        early = set(ds.loc[ds.DSDECOD.ne("COMPLETED") & ds.DSSTDAT.ne(""), "SUBJECT"])
        last = ex[ex.SUBJECT.isin(early)].groupby("SUBJECT").tail(1)
        for i in self.pick("EX", ex.index.isin(last.index) & ex.EXENDAT.ne(""), 4):
            end = ds.set_index("SUBJECT").at[ex.at[i, "SUBJECT"], "DSSTDAT"]
            self.set("EX", i, "EXENDAT", _shift(end, 30), "dosing_after_discontinuation", "EX01")

        dm = self.f["DM"]
        for i in self.pick("DM", dm.AGE.between(55, 85), 3):
            self.set("DM", i, "AGE", self.rng.choice([45, 47, 104]), "age_outside_inclusion", "DM01")

    def plant_lab(self) -> None:
        """Errors in the central lab transfer, found by reconciling it against EDC visit dates."""
        lab, sv = self.f["LAB"], self.f["SV"]
        visits = lab.drop_duplicates(["SUBJECT", "VISIT"])
        visits = visits[visits.VISIT.str.startswith("WEEK")]
        for _, r in visits.sample(4, random_state=self.rng.randint(0, 10**6)).iterrows():
            m = (lab.SUBJECT == r.SUBJECT) & (lab.VISIT == r.VISIT)
            new = (pd.Timestamp(r.COLLDAT) + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
            lab.loc[m, "COLLDAT"] = new
            self.key.append(Planted(f"P{len(self.key) + 1:03d}", "lab_date_mismatch", "LAB", f"LAB-{r.SUBJECT}-{r.VISIT}",
                                    r.SUBJECT, "COLLDAT", r.COLLDAT, new, "LR01"))  # fmt: skip
        for _, r in visits.sample(3, random_state=self.rng.randint(0, 10**6)).iterrows():
            m = (lab.SUBJECT == r.SUBJECT) & (lab.VISIT == r.VISIT)
            bad = r.SUBJECT[:4] + r.SUBJECT[4:][::-1]  # transposed subject number
            if bad in set(sv.SUBJECT):
                continue
            lab.loc[m, "SUBJECT"] = bad
            self.key.append(Planted(f"P{len(self.key) + 1:03d}", "lab_unknown_subject", "LAB", f"LAB-{bad}-{r.VISIT}",
                                    bad, "SUBJECT", r.SUBJECT, bad, "LR02"))  # fmt: skip


def safety_database(ae_true: pd.DataFrame, planter: Planter) -> pd.DataFrame:
    """The pharmacovigilance (safety) database export: one case per serious adverse event, as the safety team entered
    it from the site's SAE report. Built from the pilot's own SAEs plus seriousness added to some severe events (the
    pilot has only 3 SAEs), with known discrepancies planted for SAE reconciliation."""
    rng = planter.rng
    ae = ae_true.copy()
    severe = ae[ae.AESER.eq("N") & ae.AESEV.eq("SEVERE") & ae.AESTDAT.str.len().eq(11)]
    severe = severe[[("AE", r) not in planter.used for r in severe.RECID]]
    extra = severe.sample(9, random_state=rng.randint(0, 10**6))
    for i in extra.index:  # these become SAEs in both systems (simulated)
        planter.f["AE"].loc[ae.at[i, "RECID"] == planter.f["AE"].RECID, ["AESER", "AESHOSP"]] = ["Y", "Y"]
        ae.loc[i, ["AESER", "AESHOSP"]] = ["Y", "Y"]
        planter.used.add(("AE", ae.at[i, "RECID"]))
    sae = ae[ae.AESER.eq("Y")].copy()
    cases = pd.DataFrame(
        {
            "CASEID": [f"SFT-2014-{n:04d}" for n in range(101, 101 + len(sae))],
            "SUBJECT": sae.SUBJECT.values,
            "EVENT": sae.AETERM.values,
            "ONSET": sae.AESTDAT.map(iso_date).values,
            "SERIOUS_CRITERIA": [
                "DEATH" if r.AESDTH == "Y" else "LIFE-THREATENING" if r.AESLIFE == "Y" else "HOSPITALIZATION"
                for r in sae.itertuples()
            ],  # fmt: skip
            "OUTCOME": sae.AEOUT.values,
            "EDC_RECID": sae.RECID.values,
        }
    )
    picks = rng.sample(range(len(cases)), 4)

    def note(kind, recid, field, orig, new, check):
        planter.key.append(Planted(f"P{len(planter.key) + 1:03d}", kind, "SAFETY", recid,
                                   cases.loc[recid == cases.EDC_RECID, "SUBJECT"].iloc[0] if recid in set(cases.EDC_RECID) else "",
                                   field, orig, new, check))  # fmt: skip

    i = picks[0]  # onset date differs by a week
    new = (pd.Timestamp(cases.at[i, "ONSET"]) + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    note("sae_onset_mismatch", cases.at[i, "EDC_RECID"], "ONSET", cases.at[i, "ONSET"], new, "SR02")
    cases.at[i, "ONSET"] = new
    i = picks[1]  # outcome differs
    old = cases.at[i, "OUTCOME"]
    new = "RECOVERED/RESOLVED" if old != "RECOVERED/RESOLVED" else "NOT RECOVERED/NOT RESOLVED"
    note("sae_outcome_mismatch", cases.at[i, "EDC_RECID"], "OUTCOME", old, new, "SR03")
    cases.at[i, "OUTCOME"] = new
    i = picks[2]  # case missing from the safety database
    note("sae_missing_in_safety_db", cases.at[i, "EDC_RECID"], "CASEID", cases.at[i, "CASEID"], "", "SR01")
    cases = cases.drop(index=i)
    # a case the safety team has but the EDC never received (the site reported it by phone, not in the CRF)
    j = picks[3]
    ghost = cases.loc[[j]].copy() if j in cases.index else cases.iloc[[0]].copy()
    ghost["CASEID"] = "SFT-2014-0999"
    ghost["EVENT"] = "FALL"
    ghost["ONSET"] = (pd.Timestamp(ghost.ONSET.iloc[0]) + pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    ghost["EDC_RECID"] = ""
    planter.key.append(Planted(f"P{len(planter.key) + 1:03d}", "sae_missing_in_edc", "SAFETY", "SFT-2014-0999",
                               ghost.SUBJECT.iloc[0], "EVENT", "", "FALL", "SR04"))  # fmt: skip
    cases = pd.concat([cases, ghost], ignore_index=True)
    return cases.drop(columns=["EDC_RECID"]).reset_index(drop=True)


def plant(forms: dict[str, pd.DataFrame], seed: int = SEED) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    p = Planter(forms, seed)
    p.plant_all()
    p.plant_lab()
    truth_ae = forms["AE"]
    p.f["SAFETY"] = safety_database(truth_ae, p)
    return p.f, pd.DataFrame([asdict(k) for k in p.key])
