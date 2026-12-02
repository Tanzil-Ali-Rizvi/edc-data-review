# EDC data review: clinical data management on the CDISC pilot study

[![CI](https://github.com/Tanzil-Ali-Rizvi/edc-data-review/actions/workflows/ci.yml/badge.svg)](https://github.com/Tanzil-Ali-Rizvi/edc-data-review/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![SQL](https://img.shields.io/badge/edit%20checks-DuckDB%20SQL-yellow)
![CDISC](https://img.shields.io/badge/CDISC-CDASH%20%7C%20SDTM-0a6ebd)
![License](https://img.shields.io/badge/license-MIT-green)

**The data-cleaning work of a clinical data manager, end to end, on a real trial's data:** programmed edit checks
from a written Data Validation Specification, query management with aging and site metrics, SAE reconciliation
against the safety database, central-lab reconciliation, MedDRA coding of adverse events with an LLM-assisted coder,
SDTM mapping with conformance checks, and a database-lock readiness view.

The study is **CDISCPILOT01**, the public CDISC SDTM/ADaM pilot: a 26-week, placebo-controlled trial of xanomeline
transdermal patches in mild-to-moderate Alzheimer's disease, **306 subjects at 17 US sites**. I turned its SDTM
datasets back into what an EDC system exports (one table per case report form, dates as sites type them), then
**planted 100 known data errors** so every check can be measured against an answer key.

**[Open the data review dashboard →](https://tanzil-edc-review.streamlit.app)**

> This is a portfolio project built on public data, not work for a sponsor or CRO. Where something had to be
> simulated (query response times, the safety database, the error catalogue) it is said so below.

| | Result |
|---|---|
| Planted data errors caught by the check written for them | **100 / 100** across 30 checks |
| Real inconsistencies the same checks find in the **published** pilot data | **518**, e.g. 33 AEs ticked "hospitalised" (one a *sudden death*) but marked not serious |
| AE verbatims coded correctly, held-out set (107) | **96%** LLM-assisted vs **37%** fuzzy matching, which silently miscoded 35 |
| SDTM mapping of the EDC export vs the published pilot SDTM | **104,453 of 104,454 values identical**; the one difference is an error in the pilot itself |
| Queries raised on the first data transfer | 643; median **12 days** to close; 4 slow sites hold 56 of the 59 still open |
| Planted errors that would have reached the SDTM submission datasets if left uncleaned | 98 wrong values in DM, AE and VS plus 4 duplicate AEs; conformance rules alone flag only 6 of them |

## What a data manager would see

![Dashboard](docs/dashboard.png)

## The workflow

```mermaid
flowchart LR
    S[CDISC pilot SDTM] --> E[EDC export<br/>9 CRF tables, CDASH-style]
    E --> P[100 planted errors<br/>+ answer key]
    P --> C[Edit checks<br/>23 SQL checks from the DVS]
    P --> R[Reconciliation<br/>SAE vs safety DB, lab vendor vs EDC]
    C --> Q[Queries<br/>open → answered → closed]
    R --> Q
    Q --> T2[Transfer 2<br/>site corrections; fixed queries auto-close]
    T2 --> M[AE coding<br/>autoencoder + LLM, MedDRA]
    T2 --> D[SDTM DM / AE / VS<br/>+ conformance rules]
    D --> L[Database-lock readiness]
    M --> L
```

### 1. The EDC export ([`src/edc/forms.py`](src/edc/forms.py))
Demographics, visit dates, vital signs (one row per visit and position: lying, standing 1 and 3 minutes), the AE log,
concomitant medications, medical history, study drug and end of study, with CDASH-style field names, record ids and
dates as sites enter them (`05-MAR-2013`, `UN-JAN-2014` for an unknown day). The central lab results and the safety
database are separate vendor transfers, as in a real study.

### 2. The Data Validation Specification ([`checks/edit_checks.yaml`](checks/edit_checks.yaml))
Each check has an id, severity, type (univariate, within-form, cross-form, cross-visit), the query text sent to the
site and its logic as **DuckDB SQL**. Query texts follow the no-leading-query rule: they say what is inconsistent and
ask the site to verify, never suggest the answer. Examples:

```sql
-- VS06: weight change over 10% from screening (catches kilograms typed into a pounds field)
WITH kg AS (SELECT *, CASE WHEN WEIGHTU = 'LB' THEN WEIGHT / 2.2046 ELSE WEIGHT END AS w FROM VS WHERE WEIGHT IS NOT NULL),
     s  AS (SELECT SUBJECT, first(w ORDER BY VISITNUM) AS w0 FROM kg GROUP BY SUBJECT)
SELECT k.SUBJECT, k.RECID, 'WEIGHT', ... FROM kg k JOIN s USING (SUBJECT) WHERE abs(k.w - s.w0) / s.w0 > 0.10
```

| Area | Checks |
|---|---|
| Dates | invalid date, after the data cut, visit before informed consent, visits out of order, visit outside the protocol window |
| Vital signs (unit-aware) | systolic / diastolic / pulse ranges, diastolic not below systolic, temperature range for its unit, weight change from screening |
| Adverse events | end before start, ongoing vs end date, serious without a criterion, criterion without serious, required fields, fatal outcome with no death recorded, AE before consent, duplicates |
| Medications, dosing, eligibility | medication end before start, indication never reported as an AE, dosing after end of study, age outside inclusion |
| Reconciliation ([`recon.py`](src/edc/recon.py)) | SAE missing from the safety database, onset or outcome mismatch, safety case with no EDC AE; lab samples for unknown subjects or visits, or on a different date from the visit |

### 3. Planted errors and what the checks found ([`plant.py`](src/edc/plant.py), [`planted_errors.csv`](data/edc/planted_errors.csv))
25 kinds of error, the ones that really reach EDC databases: a blood pressure with an extra digit, systolic and
diastolic swapped, a temperature in Celsius on a Fahrenheit field, kilograms on a pounds field, a visit a month
before consent, an AE ending before it started, a serious AE with no seriousness criterion, a fatal outcome for a
living subject, the same AE entered twice, `31-FEB-2013`, a medication given for an event never reported, dosing
after withdrawal, a lab sample under a transposed subject number, an SAE the safety team never received.

Every one was caught by the check written for it (100/100). That shows the checks are implemented correctly, not that
they would catch every real error: they were written knowing the catalogue. **The more telling result is what they
found in the original, published pilot data**, real inconsistencies a data manager would query:

| Check | Found in the published pilot data |
|---|---|
| AE08 Possible duplicate AE (same term, dates and severity) | 230 |
| DT04 Visit outside the protocol window (±7 days, assumed) | 179 |
| AE04 Seriousness criterion ticked on a non-serious AE | 33, including a *sudden death* marked not serious |
| DT03 Visits out of chronological order | 22 |
| LR01 Lab collection date differs from the visit date | 17 |
| VS06 Weight change over 10% from screening | 13 |
| DT02 Visit before informed consent | 12 |
| AE07 AE starts before informed consent | 8 |
| AE05 Required AE field missing | 4 |

One planned check was dropped: "discontinued for an AE but no AE led to withdrawal" would fire on all 92 such
subjects, because the pilot never collected *action taken with study drug*. That is a CRF design gap, not 92 queries.

### 4. Query management ([`queries.py`](src/edc/queries.py))
Each discrepancy gets a stable query id (check + record + field), so the same problem keeps the same query across
transfers, and a fixed problem closes itself when the checks re-run. **The timelines are simulated**, because the
pilot has no query history: the checks go live as a pre-lock sweep on 16 Feb 2015, each site has its own typical
response time, sites fix planted errors and either fix or confirm findings in the original data, and 8% of answers
need a re-query.

| | |
|---|---|
| Queries raised (transfer 1) | 643 (high severity: 124) |
| Closed by the data cut (31 Mar 2015) | 584: 271 data corrected, 313 confirmed as correct |
| Median / 90th percentile days to close | 12 / 30 |
| Open or awaiting review | 59, of which 56 at sites 701, 704, 713 and 714 (median 26–31 days to close vs 6–20 elsewhere) |
| Transfer 2 (corrections applied, checks re-run) | 109 queries closed automatically; every corrected planted error stopped firing; 4 new duplicates surfaced once a planted date was fixed |

### 5. MedDRA coding of adverse events ([`coding.py`](src/edc/coding.py))
Sites type what the patient said: "throwing up", "SOB", "can't fall asleep", "nausea and vomiting". I wrote 143
verbatims the way sites do (misspellings, abbreviations, lay terms, extra detail, two events in one entry, vague
complaints), each labelled with the preferred term a coder would choose from the pilot's dictionary, or **QUERY**
when a coder would ask the site instead (two events in one entry, too vague). Every 4th was used while writing the
prompt; the other 107 are held out.

| Coder | Held-out (107): correct | Miscoded, silently wrong | Left for a human coder |
|---|---|---|---|
| Autoencoder (exact match to an LLT or PT) | 17% | 0 | 89 |
| Fuzzy string matching (a common shortcut) | 37% | **35** | 32 |
| **Autoencoder + LLM** (qwen3.8-27b, picks only from the dictionary or answers QUERY) | **96%** | 4 | 0 |

Fuzzy matching is dangerous because it is confidently wrong: `CAN'T FALL ASLEEP` → FALL, `HTN` → CHEST TIGHTNESS,
`HEART ATTACK` → CARDIAC FAILURE CONGESTIVE, `NAUSEA AND VOMITING` → NAUSEA (one event silently dropped). The LLM
coder may only return a term that exists in the dictionary (anything else goes to a human), and it sent all 9
two-events-in-one and vague-but-uncodable entries back as queries. Of its 5 disagreements with my labels, 3 are
verbatims that match an LLT in the pilot's dictionary exactly ("stomach upset", "temperature elevation", "lower
extremities weakness of") where I had labelled a different PT, so a coding reviewer would likely accept them; the
other 2 are defensible queries ("side pain", "restless and agitated"). The scores above count them all as wrong.
MedDRA is licensed, so only the terms the pilot itself was coded to are used. Results: [`results/coding.md`](results/coding.md).

### 6. SDTM ([`sdtm.py`](src/edc/sdtm.py))
The cleaned forms are mapped to SDTM DM, AE and VS (ISO 8601 dates, study days with no day 0, `--SEQ`, original and
standard units). Two checks keep the mapping honest:

- **Round trip.** Mapping the original EDC export reproduces the published pilot SDTM: **104,453 of 104,454 values
  identical** across DM, AE and VS. The single difference is in the pilot itself: an AE dated on the first dose day
  carries study day 366.
- **Conformance.** A subset of the rules FDA validation tools (Pinnacle 21) apply: required variables, unique
  `--SEQ`, ISO 8601 dates, controlled terminology, start before end, no study day 0, every subject in DM. The
  original data: 0 issues. The uncleaned transfer: 6 issues (AEs ending before they start), while the other wrong values
  among 98 in DM, AE and VS pass every conformance rule (which is why edit checks exist). After cleaning: 0 issues.

### 7. Database-lock readiness
At the data cut the database is **not ready to lock**: 59 queries open or awaiting review (13 high severity), 4 SAE
reconciliation discrepancies with the safety team, 25 lab-date discrepancies with the central lab. SDTM conformance
is clean.

## Run it

```bash
pip install -r requirements-dev.txt
python scripts/build.py                      # the whole cycle, no API keys: data/edc/ and results/
GROQ_API_KEY=... python scripts/code_ae.py   # the coding comparison (without a key: autoencoder and fuzzy only)
pytest -q                                    # 13 tests
streamlit run app/streamlit_app.py
```

CI runs the tests and rebuilds everything from the source data, failing if any output differs from what is committed
(the build is deterministic, down to the order of rows).

```
src/edc/        forms.py (SDTM -> EDC export), plant.py (error catalogue), checks.py (DVS engine), recon.py,
                queries.py (lifecycle + metrics), coding.py, sdtm.py
checks/         edit_checks.yaml: the Data Validation Specification
coding/         verbatims.yaml: the coding test set
data/source/    the pilot SDTM (pharmaversesdtm, Apache 2.0)        data/edc/   the EDC exports and the error key
results/        discrepancies, query log, summary, coding results    app/        the dashboard
```

## Limitations

- **Reverse-engineered EDC data.** The pilot was published as SDTM, not as EDC exports. The CRF layout is my
  reconstruction; the informed-consent date (absent from the pilot) is taken as the first screening visit, which is
  why some "AE before consent" and "visit before consent" findings may be artefacts of that choice.
- **Simulated parts.** Query response times, the safety database (built on the pilot's 3 real SAEs plus 9 severe AEs
  made serious in both systems), and the error catalogue are simulated and labelled as such.
- **Visit windows** are assumed at ±7 days; the pilot protocol's windows are not in the public data.
- **The coding test set is mine**: 143 verbatims labelled by one person against the pilot's dictionary, with no
  second coder. The held-out score is from a single run.
- Python and SQL here; SAS, which many sponsors still use for this work, is not shown.

Data: CDISC SDTM/ADaM pilot project via [pharmaversesdtm](https://github.com/pharmaverse/pharmaversesdtm) (Apache 2.0).

## License

MIT
