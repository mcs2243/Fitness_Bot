"""Matt's training rules, as code.

Every rule names its source:
  DOC  = his "Workout" Google Doc (programming notes)
  MATT = something Matt told Claude directly (Dec 26-30, 2026)
  NOTES = his own Strong app notes from 2026

Severity: FAIL breaks a rule he set; WARN goes against a doc guideline or a soft preference; INFO is a number to look at.
Edit the constants below when a rule changes, then rerun check_plan.py.
"""

# ---- Volume ---------------------------------------------------------------
MAX_SETS_PER_EXERCISE = 2          # MATT: "I don't like doing 3 sets for anything"; "2 sets in me" for hard leg moves
MAX_SETS_MAIN_DAY = 14             # MATT: ~12 sets a workout, 14 max
MIN_SETS_MAIN_DAY = 12             # MATT: ~12 a workout; DOC: aim 12-15 working sets/session
MAX_SETS_OPTIONAL_DAY = 9          # MATT: Saturday was "6 or 7 sets max"; Dec 30 he kept chest, tricep, curl, lateral raise + optional leg ext (9). Raised to 9; change back if he says so.
MAX_SETS_PER_MUSCLE_PER_SESSION = 8  # DOC: muscle groups grow best with 4-8 working sets per session
WEEKLY_TARGET = 10                 # DOC: ~10 sets/week is the efficient amount (MATT: fine if some are under)
WEEKLY_CAP = 15                    # DOC: go up to 15 if needed
SECONDARY_CREDIT = 0.5             # DOC: compounds count 0.5 set for secondary muscles
ABS_PER_WEEK = (6, 7)              # MATT: ~6-7 ab sets a week, mostly weighted cable crunch

# ---- Frequency and recovery ----------------------------------------------
MIN_DAYS_PER_MUSCLE = 2            # DOC: hit each muscle group twice weekly
LAGGING = ["upper_chest", "biceps", "triceps"]  # MATT: arms + upper chest are priorities (stalled in 2026)
LAGGING_DAYS = 3                   # DOC: lagging muscles 3x/week (MATT: 2x is fine for biceps -> WARN only)
# Recovery: a muscle trained on back-to-back days gets WARN; three days running gets FAIL.
# MATT: "at least 24 hours before re-targeting the same muscle group"
RECOVERY_EXEMPT = {"abs", "calves", "forearms", "adductors", "abductors", "lower_back"}
# MATT: ~1.5 leg days a week is fine and legs aren't a weak point, so leg muscles skip the 2-days rule.
FREQUENCY_EXEMPT = {"quads", "hamstrings", "glutes", "calves", "adductors", "abductors", "lower_back", "abs"}
WEEKLY_INFO_SKIP = {"lower_back", "adductors", "abductors", "abs"}

# ---- Schedule -------------------------------------------------------------
WEEK = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WEEKEND_MUST_TRAIN = True          # MATT: weekends can't be off
WEEKDAY_OFF_DAYS = 2               # MATT: two off days during the week, ideally Mon or Tue + one of Wed/Thu/Fri
TENNIS_DAY = "Sat"                 # MATT: Saturday tennis; kills his legs
TENNIS_SATURDAY_SHARE = 0.5        # MATT (Dec 30): assume tennis on half the Saturdays of the year, not the other half
# So: Friday never gets legs (half the Saturdays are tennis), and Saturday leg work is marked "only if no tennis".
NO_LEGS_DAY_BEFORE_TENNIS = True   # MATT: no legs right before tennis
OPTIONAL_DAY = "Sat"               # MATT: weekly targets must hold without it
LEG_MUSCLES = {"quads", "hamstrings", "glutes", "calves", "adductors", "abductors"}

# ---- Same-workout redundancy ---------------------------------------------
# MATT: never hit a muscle the same way with the same movement path in one workout.
# Two exercises with the same `family` on the same day = FAIL.
# He called Bayesian + machine preacher "the exact same bicep exercise", so all
# supinated curls share one family. Hinges are allowed in a pair: he asked for RDL 2 + back extension 1.
ALLOWED_SAME_DAY_FAMILIES = {"hinge"}

# ---- Weekly coverage (DOC "All Info Each Muscle Group") -------------------
COVERAGE = {
    "triceps: an elbow-pinned move": ["tri_pinned"],                          # DOC + MATT ("if you can fit one")
    "triceps: an overhead / elbow-moving move": ["tri_overhead", "tri_jm"],    # DOC
    "biceps: a supinated curl": ["curl_supinated"],                            # DOC
    "biceps: a hammer curl": ["curl_hammer"],                                  # DOC
    "back: a vertical pull": ["vertical_pull"],                                # DOC
    "back: a horizontal pull": ["horizontal_row"],                            # DOC
    "chest: an incline press": ["incline_press"],                              # DOC
    "chest: an isolation (fly)": ["chest_fly"],                                # DOC
    "shoulders: an overhead press": ["overhead_press"],                       # DOC
    "shoulders: a lateral raise": ["lateral_raise"],                           # DOC
    "shoulders: a rear-delt isolation": ["rear_delt_fly"],                     # DOC
    "hamstrings: a hip hinge": ["hinge"],                                      # DOC
    "hamstrings: a knee-flexion curl": ["knee_flexion"],                       # DOC
    "quads: a knee-extension or squat": ["squat", "knee_extension"],          # DOC
    "calves: knees straight": ["calf_standing"],                               # MATT (Dec 30): knees straight, no bend; DOC: standing
}
MAX_OVERHEAD_TRICEP_EXTENSIONS_PER_WEEK = 1   # MATT: don't want 2 overhead tricep extensions
CABLE_FLY_PER_WEEK = 1             # MATT (Dec 30): 1 cable fly a week, the standing version (he lacks stability, but wants one)
# MATT (Dec 30, latest): compounds (rows, squats, presses...) hitting the same muscle on back-to-back days = FAIL.
# Accessories (isolation work) on the same muscle 2 days in a row = WARN, 3 days in a row = FAIL. No muscle is exempt.
COMPOUND_BACK_TO_BACK_FAILS = True
RECOVERY_GOAL = "minimize"         # MATT (Dec 30): if Fri-Sat-Sun overlap can't be removed, minimize it. 3 days in a row still FAILS.

# ---- Exercises he doesn't want -------------------------------------------
DISLIKED = {
    "incline smith": "MATT: restrictive at Chelsea Piers",
    "seated cable fly": "MATT (Dec 30): doesn't like setting up the seated cable fly",
    "dumbbell preacher": "MATT: dislikes DB preacher",
    "machine shoulder press": "MATT: injured him (long arms)",
    "barbell overhead press": "MATT: no barbell OHP",
    "cable reverse fly": "NOTES: 'I still don't like this movement'",
    "face pull": "NOTES: 'Idk if this is helpful'",
    "dumbbell hammer curl": "NOTES: 'ok this was awful'",
    "barbell rdl": "NOTES: never hit hamstrings, low back hurt",
    "hanging leg raise": "MATT",
    "1-arm dumbbell row": "MATT: doesn't like the row",
    "reverse crunch": "MATT: dropped",
}
# Text in parentheses (a backup option) is ignored when matching dislikes above.
# MATT (Dec 30): dumbbell shoulder press and close-grip pulldown are still experiments, not dislikes.

# Gym-specific dislikes. A plan day runs at plan["gym"] (default CPF). A match at that gym = FAIL,
# a match at the other gym = WARN. Matched against the whole name, backups in parentheses included.
DISLIKED_AT = {
    "CPF": {
        "upstairs leg extension": "MATT (Dec 30) + NOTES (Oct 20): the upstairs leg extension is bad; the ground-floor one is good",
    },
    "CRUNCH": {
        "pendulum": "MATT (Dec 30): Crunch's pendulum machine is bad (NOTES Nov 17 'oh I hate this'); the movement is good, Chelsea Piers has none",
    },
}
# Soft preferences: WARN, not FAIL.
PREFER = {
    "single leg leg curl": "MATT (Dec 30): 50/50, would do it but would rather do a double-leg curl",
    "standing leg curl": "MATT (Dec 30): 50/50 on single-leg curls; prefers double-leg",
}
EXPERIMENTING = {"dumbbell shoulder press", "seated overhead press (dumbbell)", "lat pulldown - close grip", "close-grip pulldown"}

# ---- Variety --------------------------------------------------------------
# DOC: "don't make training monotonous with same lifts every week"; MATT: bored of his lifts.
# Same exercise on two main days = WARN.
