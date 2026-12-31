---
name: training-rules-checker
description: Check Matt's weekly lifting plan (or a past week of his Strong log) against his own training rules, and keep those rules up to date from his feedback. Use when Matt asks to build, change, validate or review a workout plan or routine, asks whether a week or a year of training "passes", sends new Strong data, or gives feedback that should become a rule.
---

# Training rules checker

Matt's programming rules live in code in `scripts/`, so a plan is checked the same way every time.
Every rule names where it came from:
- **DOC**: his "Workout" Google Doc (programming notes).
- **MATT**: something he told Claude directly.
- **NOTES**: his own Strong app notes.

Severity: **FAIL** breaks a rule he set and must be fixed. **WARN** goes against a doc guideline or a soft preference; he weighs it. **INFO** is a number to look at.

## Files (all in `scripts/`)
- `rules.py`: every rule as a constant, with its source. Change rules here.
- `exercises.py`: exercise library: muscles (primary, secondary), movement family, patterns, compound or not, gyms, dislikes. Covers every lifting exercise in his Strong export (2020-2026) plus the 2027 plan names.
- `check_plan.py`: checks one week. `python3 -I check_plan.py plan_2027.json`
- `log_to_plan.py`: turns one week of the Strong export into a plan file. `python3 -I log_to_plan.py strong_workouts.csv 2026-03-09 2026-03-15 out.json --tennis Sat`
- `run_year.py`: checks every Mon-Sun week in a date range and totals fails by rule. `python3 -I run_year.py strong_workouts.csv 2025-01-01 2025-12-31`
- `test_rules.py`: regression tests. `python3 -I test_rules.py` must print ALL PASS.
- `plan_2027.json`: snapshot of the "2027" tab of his Workout Checklist sheet. `test_*.json` are fixtures.
- `feedback_log.md`: dated log of his feedback and the rule change each one caused.

The Strong export itself (`strong_workouts.csv`) is personal data and is not stored in this repo; pass its path in.

## The rules in short (see rules.py for the exact values)
- **Volume:** max 2 sets per exercise (MATT). Main days 12-14 sets (MATT). Optional Saturday max 9 (MATT). Max 8 sets per muscle per session (DOC). About 10 sets per muscle per week, up to 15 (DOC); secondary muscles count 0.5 (DOC). Abs 6-7 sets a week (MATT).
- **Schedule:** weekends always train; two weekday off days, ideally Mon or Tue plus one of Wed/Thu/Fri (MATT). Tennis on Saturday about half the weeks, so Friday never has legs and Saturday legs are "only if no tennis" (MATT). Weekly targets must hold without the optional Saturday (MATT).
- **Recovery:** a compound lift on the same primary muscle two days in a row = FAIL. Accessory work on the same muscle two days in a row = WARN, three days in a row = FAIL. Arms are not exempt (MATT). Abs, calves, forearms, adductors, abductors and lower back are exempt.
- **Frequency:** each upper-body muscle at least 2 days a week (DOC). Upper chest, biceps and triceps ideally 3 (DOC; WARN only, MATT says 2 is fine).
- **One movement path per workout:** two exercises in the same family on the same day = FAIL (MATT, e.g. Bayesian curl + preacher). Hinges may pair (RDL + back extension).
- **Weekly coverage (DOC):** pinned and overhead tricep moves, supinated and hammer curls, vertical and horizontal pulls, incline press, chest fly, overhead press, lateral raise, rear-delt isolation, hip hinge, knee-flexion curl, quad move, calves with knees straight. Max 1 overhead tricep extension a week and 1 standing cable fly a week (MATT).
- **Dislikes (FAIL):** incline Smith, seated cable fly setup, DB preacher, machine shoulder press, barbell overhead press, cable reverse fly, face pull, DB hammer curl, barbell RDL, hanging leg raise, 1-arm DB row, reverse crunch. Gym-specific: upstairs leg extension at Chelsea Piers, Crunch's pendulum machine.
- **Soft (WARN):** single-leg / standing leg curl (prefers double-leg), weighted dips. **Experiments (INFO):** DB shoulder press, close-grip pulldown.

## How to use it
1. **Checking a plan:** refresh `plan_2027.json` from the sheet (or write the proposed plan in the same format), add any new exercise to `exercises.py`, run `check_plan.py`, and fix every FAIL before proposing or editing the sheet. Report WARNs for Matt to weigh.
2. **Checking past training:** run `run_year.py` on the Strong export for the range he names. Weeks with fewer than 3 lifting days are skipped. Note that it treats each week as a loop, so a Sunday-to-Monday pair can be counted inside one week; say so when it matters.
3. **New week of data:** turn it into a test file with `log_to_plan.py`, add his feedback for that week to `feedback_log.md`, update `rules.py` / `exercises.py`, and add the expectation to `test_rules.py`.
4. **New feedback:** only his own words make or change a rule. Log it with the date, tag it MATT, and keep his scope (don't widen "I don't like X at Chelsea Piers" into "never X").
5. After any change, run `test_rules.py` and the 2027 plan check, and confirm both before reporting.

Run the scripts with `python3 -I` so nothing in the data folder can shadow a module.
