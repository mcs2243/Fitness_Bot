"""Run the checker on every week (Mon-Sun) of a stretch of the Strong log and sum up the results.

Usage: python3 -I run_year.py strong_workouts.csv 2025-01-01 2025-12-31
Assumes tennis on Saturday (MATT: half the Saturdays), so Friday legs always count against the rule.
Weeks with fewer than 3 lifting days are skipped (travel or sick weeks).
"""
import csv, datetime as dt, re, sys, os
from collections import Counter, defaultdict, OrderedDict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_plan as C

src, a, b = sys.argv[1:4]
start = dt.date.fromisoformat(a); end = dt.date.fromisoformat(b)
weeks = defaultdict(lambda: {d: OrderedDict() for d in C.R.WEEK})
for r in csv.DictReader(open(src, newline="", encoding="utf-8")):
    d = dt.date.fromisoformat(r["Date"][:10])
    if start <= d <= end and r["Set Order"].isdigit():
        monday = d - dt.timedelta(days=d.weekday())
        day = weeks[monday][d.strftime("%a")]
        n = r["Exercise Name"].strip()
        day[n] = day.get(n, 0) + 1

def to_days(w):
    days = {}
    for wd in C.R.WEEK:
        rows = []
        for n, s in w[wd].items():
            if n.lower() in C.CARDIO:
                continue
            ex = C.EXERCISES.get(n.lower()) or C.EXERCISES.get(C.base(n)) or {}
            rows.append(dict(name=n, base=C.base(n), sets=s, credits={}, ex=ex))
        days[wd] = dict(off=not rows, optional=False, tennis=(wd == "Sat"), rows=rows)
    return days

checked = skipped = clean = 0
fail_weeks = Counter(); examples = {}
rule_of = lambda line: re.match(r"\[(\w+)\]", line).group(1)
def kind(line):
    t = rule_of(line)
    if t == "volume" and "per exercise" in line: return "3+ sets on an exercise"
    if t == "volume" and "optional" not in line: return "over 14 sets in a day"
    if t == "recovery" and "compound" in line: return "compound lifts on back-to-back days"
    if t == "recovery": return "a muscle 3 days in a row"
    if t == "redundant": return "same movement path twice in one workout"
    if t == "dislike": return "an exercise you dislike"
    if t == "schedule" and "before tennis" in line: return "legs the day before tennis"
    if t == "schedule": return "off days (2 weekdays off, weekends on)"
    if t == "coverage": return "a weekly must-have missing (doc)"
    if t == "triceps": return "2+ overhead tricep extensions"
    return t
for monday in sorted(weeks):
    days = to_days(weeks[monday])
    if sum(not v["off"] for v in days.values()) < 3:
        skipped += 1; continue
    checked += 1
    C.out = {"FAIL": [], "WARN": [], "INFO": []}
    C.check(days)
    kinds = {kind(f) for f in C.out["FAIL"]}
    if not kinds: clean += 1
    for k in kinds:
        fail_weeks[k] += 1
        examples.setdefault(k, Counter())
    for f in C.out["FAIL"]:
        examples[kind(f)][re.sub(r"^\[\w+\] (with|without) Saturday: |^\[\w+\] \w{3}: |^\[\w+\] ", "", f)] += 1
print(f"Weeks checked: {checked} (skipped {skipped} with under 3 lifting days). Weeks with 0 fails: {clean}.")
for k, n in fail_weeks.most_common():
    top = "; ".join(f"{e} (x{c})" for e, c in examples[k].most_common(3))
    print(f"\n{k}: failed in {n} of {checked} weeks\n   most common: {top[:400]}")
