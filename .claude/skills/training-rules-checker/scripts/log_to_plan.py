"""Turn one week of the Strong app export into a plan file the checker can read.

Usage: python3 -I log_to_plan.py strong_workouts.csv 2026-03-09 2026-03-15 out.json [--tennis Sat]
Counts working sets only (Strong's numbered sets; warm-ups, drop sets and rest timers are skipped).
"""
import csv, datetime as dt, json, sys
from collections import OrderedDict

WEEK = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
src, a, b, out = sys.argv[1:5]
tennis = sys.argv[sys.argv.index("--tennis") + 1] if "--tennis" in sys.argv else None
days = {d: OrderedDict() for d in WEEK}
for r in csv.DictReader(open(src, newline="", encoding="utf-8")):
    d = r["Date"][:10]
    if a <= d <= b and r["Set Order"].isdigit():
        wd = dt.date.fromisoformat(d).strftime("%a")
        n = r["Exercise Name"].strip()
        days[wd][n] = days[wd].get(n, 0) + 1
plan = {"source": f"Strong log {a} to {b}", "days": {}}
for wd in WEEK:
    ex = [[n, s, {}] for n, s in days[wd].items()]
    plan["days"][wd] = {"off": not ex, "optional": False, "tennis": wd == tennis, "exercises": ex}
json.dump(plan, open(out, "w"), indent=1)
print(f"wrote {out}: " + ", ".join(f"{wd} {sum(s for _, s, _ in plan['days'][wd]['exercises'])}" for wd in WEEK))
