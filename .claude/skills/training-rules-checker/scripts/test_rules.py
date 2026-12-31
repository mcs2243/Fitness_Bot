"""Regression test: the checker must catch what Matt already told us was wrong in 2026.

Usage: python3 -I test_rules.py
Test data: test_2026_week_mar09.json, a real week from his Strong log (Mar 9-15, 2026).
"""
import io, os, sys, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_plan as C

def run(path):
    C.out = {"FAIL": [], "WARN": [], "INFO": []}
    C.check(C.load(path))
    return C.out

# Each expected FAIL is a substring that must appear in some FAIL line, with the reason Matt gave.
EXPECT_2026 = [
    ("Incline Smith Machine (Narrow Grip - 30 D) (MATT", "incline Smith is restrictive"),
    ("Preacher Curl (Dumbbell)", "dislikes DB preacher"),
    ("Hammer Curl (Dumbbell)", "DB hammer curl was awful"),
    ("Romanian Deadlift (Barbell)", "barbell RDL never hit hamstrings"),
    ("Sat: Seated Cable Fly", "doesn't like setting up the seated cable fly"),
    ("is 3 sets; max 2 per exercise", "no exercise over 2 sets"),
    ("Triceps Extension (Cable) + Tricep Extension (Cable) Single Arm", "same path in one workout"),
    ("Seated Row (Cable) + Wide ISO-Lateral Row", "same path in one workout"),
]
# Things that must NOT fail (Matt's corrections, Dec 30).
MUST_NOT_FAIL_2026 = [
    ("Seated Overhead Press (Dumbbell)", "DB shoulder press is an experiment, not a dislike"),
    ("Lat Pulldown - Close Grip", "close-grip pulldown is an experiment, not a dislike"),
    ("calves", "calf press on the leg press keeps knees straight"),
]

def main():
    ok = True
    fails = run(os.path.join(HERE, "test_2026_week_mar09.json"))["FAIL"]
    for needle, why in EXPECT_2026:
        hit = any(needle in f for f in fails)
        ok &= hit
        print(("PASS " if hit else "MISS ") + f"2026 week catches: {why}")
    for needle, why in MUST_NOT_FAIL_2026:
        bad = any(needle in f for f in fails)
        ok &= not bad
        print(("PASS " if not bad else "MISS ") + f"2026 week does not fail: {why}")
    # The 2027 plan as it stands: Saturday problems must show up.
    f27 = run(os.path.join(HERE, "test_2027_before_reshuffle.json"))["FAIL"]
    for needle, why in [("biceps is trained 3 days", "biceps 3 days running"),
                        ("triceps is trained 3 days", "triceps 3 days running")]:
        hit = any(needle in f for f in f27)
        ok &= hit
        print(("PASS " if hit else "MISS ") + f"2027 plan catches: {why}")
    # Single-leg curl is a soft preference now (WARN, not FAIL).
    w26 = C.out  # from the last run is overwritten below, so rerun
    warns = run(os.path.join(HERE, "test_2026_week_mar09.json"))["WARN"]
    hit = any("Single Leg Leg Curl" in w for w in warns) and not any("Single Leg Leg Curl" in f for f in C.out["FAIL"])
    ok &= hit
    print(("PASS " if hit else "MISS ") + "2026 week: single-leg curl is a WARN (prefers double-leg), not a FAIL")
    # Dec 30 proposal: full Saturday kept, no muscle 3 days running.
    p30 = os.path.join(HERE, "plan_2027_proposal_dec30.json")
    if os.path.exists(p30):
        f30 = run(p30)["FAIL"]
        hit = not any("days in a row" in f for f in f30)
        ok &= hit
        print(("PASS " if hit else "MISS ") + "Dec 30 proposal: no muscle trained 3 days in a row")
    prop = os.path.join(HERE, "plan_2027_proposal_sat_shoulders.json")
    if os.path.exists(prop):
        n = len(run(prop)["FAIL"])
        ok &= n == 0
        print(("PASS " if n == 0 else "MISS ") + f"Saturday-shoulders proposal has {n} fails")
    # Compound rule: a row on Fri and Sat must FAIL; a pullover (accessory) on Sat after Friday rows must only WARN.
    import json, tempfile
    p = json.load(open(os.path.join(HERE, "plan_2027.json")))
    p["days"]["Sat"]["exercises"].insert(0, ["Chest-Supported Row", 2, {}])
    tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump(p, tmp); tmp.close()
    hit = any("compound lifts on back-to-back days" in f for f in run(tmp.name)["FAIL"]); os.unlink(tmp.name)
    ok &= hit
    print(("PASS " if hit else "MISS ") + "a row on Friday and Saturday fails (compounds back to back)")
    warns = run(os.path.join(HERE, "plan_2027.json"))["WARN"]
    hit = any("back is trained on back-to-back days with accessory" in w for w in warns)
    ok &= hit
    print(("PASS " if hit else "MISS ") + "Friday rows then Saturday pullover only warns (accessory)")
    n = len(run(os.path.join(HERE, "plan_2027.json"))["FAIL"])
    ok &= n == 0
    print(("PASS " if n == 0 else "MISS ") + f"current 2027 plan has {n} fails")
    print("\nALL PASS" if ok else "\nSOME CHECKS MISSED")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
