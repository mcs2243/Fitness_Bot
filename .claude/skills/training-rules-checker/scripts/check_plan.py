"""Check a weekly plan against Matt's rules.

Usage:  python3 -I check_plan.py plan_2027.json
The plan file lists each day's exercises as [name, sets, {sheet credits}], copied from the Workout Checklist tab.
Rules live in rules.py, exercise facts in exercises.py. Prints FAIL / WARN / INFO lines, then a weekly table.
"""
import json
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rules as R  # noqa: E402
from exercises import EXERCISES, SAME_DAY_EXEMPT_FAMILIES, CARDIO  # noqa: E402

out = {"FAIL": [], "WARN": [], "INFO": []}


def flag(level, rule, msg):
    out[level].append(f"[{rule}] {msg}")


def base(name):
    return re.sub(r"\s*\(.*?\)", "", name).strip().lower()


PLAN_GYM = "CPF"


def load(path):
    global PLAN_GYM
    plan = json.load(open(path))
    PLAN_GYM = plan.get("gym", "CPF")
    days = {}
    for d in R.WEEK:
        info = plan["days"].get(d, {"off": True, "exercises": []})
        rows = []
        for name, sets, credits in info["exercises"]:
            if name.strip().lower() in CARDIO:
                continue  # cardio isn't checked by the lifting rules
            b = base(name)
            ex = EXERCISES.get(name.strip().lower()) or EXERCISES.get(b)
            if ex is None:
                flag("FAIL", "library", f"{d}: '{name}' isn't in exercises.py, so it can't be checked. Add it.")
            rows.append(dict(name=name, base=b, sets=sets, credits=credits, ex=ex or {}))
        days[d] = dict(off=info.get("off", False) or not rows, optional=info.get("optional", False),
                       tennis=info.get("tennis", False), rows=rows)
    return days


def muscle_sets(rows):
    m = defaultdict(float)
    for r in rows:
        for p in r["ex"].get("primary", []):
            m[p] += r["sets"]
        for s in r["ex"].get("secondary", []):
            m[s] += r["sets"] * R.SECONDARY_CREDIT
    return m


def trained_primary(rows):
    return {p for r in rows for p in r["ex"].get("primary", [])}


def check(days):
    main = [d for d in R.WEEK if not days[d]["off"] and not days[d]["optional"]]
    opt = [d for d in R.WEEK if not days[d]["off"] and days[d]["optional"]]

    # Schedule
    for d in ("Sat", "Sun"):
        if R.WEEKEND_MUST_TRAIN and days[d]["off"]:
            flag("FAIL", "schedule", f"{d} is off; weekends can't be off (MATT).")
    weekday_off = [d for d in R.WEEK[:5] if days[d]["off"]]
    if len(weekday_off) != R.WEEKDAY_OFF_DAYS:
        flag("FAIL", "schedule", f"{len(weekday_off)} weekday off days ({', '.join(weekday_off) or 'none'}); wants {R.WEEKDAY_OFF_DAYS} (MATT).")
    if not ({"Mon", "Tue"} & set(weekday_off)) or not ({"Wed", "Thu", "Fri"} & set(weekday_off)):
        flag("WARN", "schedule", "Off days should be Mon or Tue plus one of Wed/Thu/Fri (MATT).")

    for d in R.WEEK:
        day = days[d]
        if day["off"]:
            continue
        total = sum(r["sets"] for r in day["rows"])
        if day["optional"]:
            if total > R.MAX_SETS_OPTIONAL_DAY:
                flag("FAIL", "volume", f"{d} (optional) has {total} sets; max {R.MAX_SETS_OPTIONAL_DAY} (MATT).")
        else:
            if total > R.MAX_SETS_MAIN_DAY:
                flag("FAIL", "volume", f"{d} has {total} sets; max {R.MAX_SETS_MAIN_DAY} (MATT).")
            elif total < R.MIN_SETS_MAIN_DAY:
                flag("WARN", "volume", f"{d} has {total} sets; usually {R.MIN_SETS_MAIN_DAY}-{R.MAX_SETS_MAIN_DAY} (MATT/DOC).")
        for r in day["rows"]:
            if r["sets"] > R.MAX_SETS_PER_EXERCISE:
                flag("FAIL", "volume", f"{d}: {r['name']} is {r['sets']} sets; max {R.MAX_SETS_PER_EXERCISE} per exercise (MATT).")
            hits = [why for key, why in R.DISLIKED.items() if key in r["base"]]
            if r["ex"].get("disliked"):
                hits.append(r["ex"]["disliked"])
            if hits:
                flag("FAIL", "dislike", f"{d}: {r['name']} ({hits[0]}).")
            full = r["name"].lower()
            for g, items in R.DISLIKED_AT.items():
                for key, why in items.items():
                    if key in full:
                        lvl = "FAIL" if g == PLAN_GYM else "WARN"
                        flag(lvl, "dislike", f"{d}: {r['name']} at {'Chelsea Piers' if g == 'CPF' else 'Crunch Plano'} ({why}).")
            for key, why in R.PREFER.items():
                if key in full:
                    flag("WARN", "preference", f"{d}: {r['name']} ({why}).")
            if full in R.EXPERIMENTING or r["base"] in R.EXPERIMENTING:
                flag("INFO", "experiment", f"{d}: {r['name']} is one you're still experimenting with.")
            if r["ex"].get("soft_dislike"):
                flag("WARN", "dislike", f"{d}: {r['name']} ({r['ex']['soft_dislike']}).")
            # sheet credit consistency (DOC: main muscle full sets, secondary half)
            vals = [v for v in r["credits"].values() if v]
            if vals and max(vals) != r["sets"]:
                flag("WARN", "sheet", f"{d}: {r['name']} is {r['sets']} sets but the sheet credits a muscle with {max(vals)}.")
            for col, v in r["credits"].items():
                if v and v not in (r["sets"], r["sets"] * R.SECONDARY_CREDIT):
                    flag("WARN", "sheet", f"{d}: {r['name']} credits {col} {v}; expected {r['sets']} or {r['sets'] * R.SECONDARY_CREDIT}.")
            gyms = r["ex"].get("gyms")
            has_backup = "(" in r["name"] and ("at crunch" in r["name"].lower() or "backup" in r["name"].lower())
            if gyms and len(gyms) == 1 and not has_backup:
                other = "Crunch Plano" if gyms[0] == "CPF" else "Chelsea Piers"
                flag("WARN", "gym", f"{d}: {r['name']} was only logged at {'Chelsea Piers' if gyms[0]=='CPF' else 'Crunch Plano'}; no backup listed for {other}.")
        # same-workout redundancy
        fam = defaultdict(list)
        for r in day["rows"]:
            f = r["ex"].get("family")
            if f:
                fam[f].append(r["name"])
        for f, names in fam.items():
            if len(names) > 1 and f not in R.ALLOWED_SAME_DAY_FAMILIES and f not in SAME_DAY_EXEMPT_FAMILIES:
                flag("FAIL", "redundant", f"{d}: {' + '.join(names)} use the same movement path ({f}) (MATT).")
        for m, s in muscle_sets(day["rows"]).items():
            if s > R.MAX_SETS_PER_MUSCLE_PER_SESSION:
                flag("WARN", "volume", f"{d}: {m} gets {s:g} sets in one session; DOC says 4-8.")

    # No legs the day before tennis
    if R.NO_LEGS_DAY_BEFORE_TENNIS:
        i = R.WEEK.index(R.TENNIS_DAY)
        prev = R.WEEK[i - 1]
        legs = trained_primary(days[prev]["rows"]) & R.LEG_MUSCLES
        if legs:
            flag("FAIL", "schedule", f"{prev} trains {', '.join(sorted(legs))} the day before tennis (MATT).")

    # Recovery: consecutive days, with and without the optional day.
    # MATT: compounds on the same muscle 2 days running = FAIL; accessories 2 days = WARN, 3 days = FAIL.
    def compound_muscles(rows):
        return {p for r in rows if r["ex"].get("compound") for p in r["ex"].get("primary", [])}

    for label, use in (("without Saturday", main), ("with Saturday", main + opt)):
        hits = defaultdict(list)
        for d in R.WEEK:
            if d in use:
                for m in trained_primary(days[d]["rows"]):
                    hits[m].append(d)
        for m, ds in hits.items():
            if m in R.RECOVERY_EXEMPT or m == "upper_chest":
                continue
            idx = sorted(R.WEEK.index(d) for d in ds)
            run, best, pairs, comp_pairs = 1, 1, [], []
            for a, b in zip(idx, idx[1:] + [idx[0] + 7]):
                if b - a == 1:
                    run += 1
                    da, db = R.WEEK[a], R.WEEK[b % 7]
                    pairs.append(f"{da}->{db}")
                    if m in compound_muscles(days[da]["rows"]) and m in compound_muscles(days[db]["rows"]):
                        comp_pairs.append(f"{da}->{db}")
                    best = max(best, run)
                else:
                    run = 1
            if comp_pairs and R.COMPOUND_BACK_TO_BACK_FAILS:
                flag("FAIL", "recovery", f"{label}: {m} gets compound lifts on back-to-back days ({', '.join(comp_pairs)}) (MATT).")
            if best >= 3:
                flag("FAIL", "recovery", f"{label}: {m} is trained {best} days in a row ({', '.join(pairs)}).")
            elif pairs and not comp_pairs:
                flag("WARN", "recovery", f"{label}: {m} is trained on back-to-back days with accessory work ({', '.join(pairs)}).")

    # Weekly sets and frequency
    def weekly(ds):
        tot = defaultdict(float)
        freq = defaultdict(int)
        for d in ds:
            for m, s in muscle_sets(days[d]["rows"]).items():
                tot[m] += s
            for m in trained_primary(days[d]["rows"]):
                freq[m] += 1
        return tot, freq

    tot_main, freq_main = weekly(main)
    tot_all, freq_all = weekly(main + opt)
    muscles = sorted(set(tot_all) | set(freq_all))
    for m in muscles:
        if m in R.WEEKLY_INFO_SKIP:
            continue
        if tot_main[m] < R.WEEKLY_TARGET:
            flag("INFO", "weekly", f"{m}: {tot_main[m]:g} sets/week without Saturday ({tot_all[m]:g} with); DOC target {R.WEEKLY_TARGET}.")
        if tot_all[m] > R.WEEKLY_CAP:
            flag("WARN", "weekly", f"{m}: {tot_all[m]:g} sets/week, over DOC cap {R.WEEKLY_CAP}.")
        if m not in R.FREQUENCY_EXEMPT and freq_main[m] and freq_main[m] < R.MIN_DAYS_PER_MUSCLE:
            flag("WARN", "frequency", f"{m}: {freq_main[m]} day/week without Saturday; DOC says {R.MIN_DAYS_PER_MUSCLE}.")
    for m in R.LAGGING:
        if freq_main[m] < R.LAGGING_DAYS:
            flag("WARN", "frequency", f"{m} (priority): {freq_main[m]} days/week without Saturday, {freq_all[m]} with; DOC says {R.LAGGING_DAYS} for lagging muscles.")
    lo, hi = R.ABS_PER_WEEK
    if not lo <= tot_main["abs"] <= hi:
        flag("WARN", "weekly", f"abs: {tot_main['abs']:g} sets/week; MATT wants {lo}-{hi}.")

    # Coverage
    pats_main = {p for d in main for r in days[d]["rows"] for p in r["ex"].get("patterns", [])}
    pats_all = pats_main | {p for d in opt for r in days[d]["rows"] for p in r["ex"].get("patterns", [])}
    for need, pats in R.COVERAGE.items():
        if not set(pats) & pats_main:
            lvl = "WARN" if set(pats) & pats_all else "FAIL"
            where = "only on optional Saturday" if lvl == "WARN" else "missing all week"
            flag(lvl, "coverage", f"{need}: {where} (DOC).")
    cf = [d for d in main + opt for r in days[d]["rows"] if "cable_fly" in r["ex"].get("patterns", [])]
    if len(cf) < R.CABLE_FLY_PER_WEEK:
        flag("WARN", "chest", f"No standing cable fly this week; MATT wants {R.CABLE_FLY_PER_WEEK}.")
    ohe = [(d, r["name"]) for d in main + opt for r in days[d]["rows"] if r["ex"].get("overhead_ext")]
    if len(ohe) > R.MAX_OVERHEAD_TRICEP_EXTENSIONS_PER_WEEK:
        flag("FAIL", "triceps", f"{len(ohe)} overhead tricep extensions: {', '.join(d for d, _ in ohe)} (MATT: max 1).")

    # Variety
    seen = defaultdict(list)
    for d in main:
        for r in days[d]["rows"]:
            seen[r["base"]].append(d)
    for b, ds in seen.items():
        if len(ds) > 1 and EXERCISES.get(b, {}).get("family") != "crunch":
            flag("WARN", "variety", f"{b} is on {', '.join(ds)}; DOC says rotate, MATT is bored of repeats.")

    return tot_main, tot_all, freq_main, freq_all, muscles


def main():
    days = load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "plan_2027.json"))
    tot_main, tot_all, freq_main, freq_all, muscles = check(days)
    for lvl in ("FAIL", "WARN", "INFO"):
        print(f"\n== {lvl} ({len(out[lvl])})")
        for line in out[lvl]:
            print("  " + line)
    print("\n== Weekly table (sets / days), without Sat -> with Sat")
    for m in muscles:
        print(f"  {m:12s} {tot_main[m]:5g} / {freq_main[m]}   ->  {tot_all[m]:5g} / {freq_all[m]}")


if __name__ == "__main__":
    main()
