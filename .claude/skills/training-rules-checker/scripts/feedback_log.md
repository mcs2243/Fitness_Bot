# Feedback log

Each entry: date, what Matt said (his words, short), and what changed in the rules or tests.
Every week: turn that week's Strong log into a test file with log_to_plan.py, add his feedback here,
update rules.py / exercises.py, and add the expectation to test_rules.py.

## Dec 26, 2026 (voice)
- 2 sets per exercise, ~12-14 sets a workout -> MAX_SETS_PER_EXERCISE, MAX_SETS_MAIN_DAY
- Incline Smith at Chelsea Piers is restrictive; likes incline chest press machine and pec fly machine -> DISLIKED
- "I don't like our cables for that because I lack stability" (cable flys) -> DISLIKED
- Weekends can't be off; two weekday off days; no legs before Saturday tennis -> schedule rules

## Dec 30, 2026
- Saturday: 6 or 7 sets max, truly optional; weekly targets hold without it -> MAX_SETS_OPTIONAL_DAY
- No same muscle with the same movement path in one workout (Bayesian + preacher) -> family check
- Max 1 overhead tricep extension a week -> MAX_OVERHEAD_TRICEP_EXTENSIONS_PER_WEEK
- "2 sets in me" for hard leg moves -> belt squat 2 sets
- At least 24 hours before hitting a muscle again -> recovery check
- Dumbbell shoulder press and close-grip pulldown: still experimenting -> removed from dislikes (EXPERIMENTING)
- Doesn't like the standing leg curl at Chelsea Piers -> DISLIKED_AT["CPF"]
- Calf raises with knees straight, no bend -> calves rule; leg-press calf press counts
- Don't name specific movements in the 3-set rule; any exercise over 2 sets fails
- Notes mined for gym-tagged dislikes: pendulum squat at Crunch ("oh I hate this", Nov 17), upstairs leg extension at CPF (Oct 20)

## Dec 30, 2026 (later)
- Keep Saturday's chest press, tricep extension, incline curl, lateral raise and leg extension -> Saturday cap raised to 9 (was 7)
- If Fri-Sat-Sun overlap can't be removed, minimize it -> recovery: back-to-back WARN, 3 in a row FAIL
- Tennis on half the Saturdays of the year -> TENNIS_SATURDAY_SHARE = 0.5; Friday stays leg-free, Saturday legs "only if no tennis"
- 1 cable fly a week, standing; doesn't like setting up the seated cable fly -> CABLE_FLY_PER_WEEK, seated cable fly disliked
  (his notes: the "no control" lines were on standing crossovers, Aug 2025 and Dec 20 2026 at Crunch)
- Single-leg curl: 50/50, would rather do double-leg -> PREFER (WARN), no longer a gym dislike
- Leg extension: upstairs at CPF is bad, ground floor is good -> plan names say "ground floor at CPF"
- Pendulum squat: good movement; Crunch's machine is bad, CPF has none, Cowboys Fit's was great -> DISLIKED_AT["CRUNCH"]
- Arms 2 days in a row is fine; isolated arm work 3 days in a row is not -> BACK_TO_BACK_OK for biceps/triceps, 3 in a row still FAILS
- Doesn't like weighted dips that much -> soft dislike; Friday chest is flat dumbbell press (close-grip press would put triceps Fri-Sat-Sun)
- Chest and back 2 days in a row: not ideal, not a hard rule -> WARN like any other muscle
- Compounds hitting the same muscle 2 days in a row = FAIL; accessories 2 days = WARN, 3 days = FAIL; arms not exempt -> COMPOUND_BACK_TO_BACK_FAILS, compound flag in exercises.py
- Dislikes the lat pulldown but keeps it for now as the main vertical pull (Dec 30). Not a rule yet.

## Dec 30 evening: 2025 season check
- Ran run_year.py on 2025: 0 of 52 weeks pass. Matt agreed with every fail type ("yeah fair").
- Overhead tricep: unsure whether 2025's plain "Triceps Extension" was overhead; left as pinned.
- Matt: add every exercise from the Strong export to the library. Done: all lifting names from 2020-2026 are now in exercises.py (the older ones auto-classified from their names; cardio is skipped).
