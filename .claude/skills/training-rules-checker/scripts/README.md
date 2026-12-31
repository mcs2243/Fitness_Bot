# Matt's training rules checker

- rules.py: every rule, with its source (DOC = "Workout" Google Doc, MATT = told Claude directly, NOTES = 2026 Strong notes).
- exercises.py: exercise library (muscles, movement path, gyms).
- plan_2027.json: snapshot of the Workout Checklist "2027" tab.
- check_plan.py: run `python3 -I check_plan.py plan_2027.json`.

To use: refresh plan_2027.json from the sheet, add any new exercise to exercises.py, run the checker,
and fix every FAIL before changing the sheet. WARN and INFO are for Matt to weigh.

## Testing
- log_to_plan.py turns one week of the Strong export into a plan file.
- test_2026_week_mar09.json is a real week from 2026 (Mar 9-15), used as test data.
- test_rules.py checks that the checker catches the problems Matt already named in 2026, the Saturday problems in the 2027 plan, and passes the Saturday-shoulders proposal. Run `python3 -I test_rules.py`.
- run_year.py runs the checker on every week of a date range in the Strong log and totals the fails by rule. Run: `python3 -I run_year.py strong_workouts.csv 2025-01-01 2025-12-31`.
