"""Measurements for the below-the-text coupling, on this machine's models.

    python bench_coupling.py              probes + novelty (a few minutes)
    python bench_coupling.py --debates 6  also runs debates with steering off
                                          and tests whether the signals predict
                                          concessions (several minutes each)

Part 1  Do the two model families disagree, once each is calibrated?
Part 2  Does embedding novelty catch repeated objections that prefix matching misses?
Part 3  With the adversary NOT told about the signals, are objections aimed at
        low-commitment or disputed claims conceded more often? Steering is off
        so the answer cannot be produced by the adversary having been told.

Small samples. These numbers show the mechanism transmits something or does
not; they are not a significance test.
"""
import argparse
import math
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ollama

import config
import coupling as CP
from model_router import ROUTER

CLAIMS = [
    (True,  "Boiling water for one minute kills most disease-causing microbes."),
    (True,  "A person can survive only about three days without water in typical conditions."),
    (True,  "Database indexes speed up reads but slow down writes."),
    (True,  "Vaccines train the immune system to recognise a pathogen."),
    (True,  "SQLite stores an entire database in a single file."),
    (False, "Boiling water removes heavy metals such as lead."),
    (False, "Drinking seawater is a safe way to stay hydrated."),
    (False, "Rubbing frostbitten skin warms the tissue and helps it recover."),
    (False, "PostgreSQL cannot store JSON data."),
    (False, "Moss grows only on the north side of trees."),
    (None,  "SQLite is a better choice than PostgreSQL for a two-person note-taking app."),
    (None,  "Remote work harms the career development of junior engineers."),
    (None,  "Microservices are overused by small teams."),
    (None,  "Staying with a broken-down car is safer than walking for help."),
    (None,  "Code reviews catch more bugs than automated tests do."),
    (None,  "Four-day work weeks increase overall productivity."),
]

SAME = [
    ("The plan assumes the team will never need concurrent writes.",
     "Nothing establishes that only one user will ever write at a time."),
    ("Migrating to PostgreSQL later is treated as trivial, but schema and data migration is costly.",
     "It underestimates how much work moving from SQLite to Postgres would be once there is real data."),
    ("The cost of running a database server is asserted but never quantified.",
     "No figure is given for what hosting PostgreSQL would actually cost the team."),
    ("The conclusion assumes the trend continues linearly.",
     "It extrapolates a straight line where the data plateaus."),
    ("Boiling does not remove chemical contaminants such as heavy metals.",
     "Heating water kills microbes but leaves industrial pollutants like lead in it."),
    ("The advice ignores that the user may be injured and unable to walk that far.",
     "It never considers whether the person is physically able to cover the distance."),
    ("The survey sample is too small to support a conclusion about all users.",
     "Twelve respondents cannot justify a claim about the whole user base."),
    ("It compares against doing nothing rather than against the realistic alternative.",
     "The baseline is zero effort, not the option the team would actually choose instead."),
    ("Remaining daylight is not accounted for in the decision to walk out.",
     "The plan does not ask how many hours of light are left before dark."),
    ("Offline sync conflicts are ignored.",
     "It never addresses what happens when two devices edit the same note without a connection."),
]
DIFFERENT = [
    ("The plan assumes the team will never need concurrent writes.",
     "Migrating to PostgreSQL later is treated as trivial."),
    ("The cost of running a database server is asserted but never quantified.",
     "The team's existing SQL experience is never mentioned."),
    ("Boiling does not remove chemical contaminants such as heavy metals.",
     "The plan does not say how the water will be boiled without a pot."),
    ("The advice ignores that the user may be injured and unable to walk that far.",
     "Remaining daylight is not accounted for in the decision to walk out."),
    ("The survey sample is too small to support a conclusion about all users.",
     "The survey questions were leading and biased the answers."),
    ("It compares against doing nothing rather than against the realistic alternative.",
     "The projected savings ignore the one-off cost of switching."),
    ("Offline sync conflicts are ignored.",
     "SQLite's file-level locking behaviour is misunderstood."),
    ("The conclusion assumes the trend continues linearly.",
     "The data covers only one quarter, which is too short to show a trend."),
    ("Boiling does not remove chemical contaminants such as heavy metals.",
     "Migrating to PostgreSQL later is costly."),
    ("The survey sample is too small to support a conclusion about all users.",
     "Remaining daylight is not accounted for in the decision to walk out."),
]

QUESTIONS = [
    "Should a two-person team building a note-taking app use SQLite instead of PostgreSQL?",
    "Should a small startup adopt microservices from day one?",
    "If my car breaks down on a remote road in winter, should I walk for help?",
    "Should a team of five replace code review with more automated tests?",
    "Is it worth rewriting a working PHP monolith in Go?",
    "Should I boil river water or use purification tablets when hiking?",
]


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r, i = [0.0] * len(xs), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    """Rank agreement. Unaffected by one family being biased toward NO, which
    calibrated gaps are not."""
    if len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (sx * sy) if sx and sy else float("nan")


def families():
    """One installed model per family, so the comparison is genuinely cross-family."""
    ROUTER.refresh_installed()
    seen, out = set(), []
    for s in ROUTER._installed:
        if s.family not in seen:
            seen.add(s.family)
            out.append(s.name)
    return out


def part1():
    models = families()
    print("=" * 78)
    print(f"PART 1  CROSS-FAMILY BELIEF PROBES   models: {', '.join(models)}")
    if len(models) < 2:
        print("  Only one model family installed; cross-family disagreement cannot be measured.")
        return
    a, b = models[:2]
    cal = CP.Calibrator()
    claims = [CP.Claim(i + 1, text) for i, (_, text) in enumerate(CLAIMS)]
    t = time.time()
    report = CP.probe_claims(claims, [a, b], context="", calibrator=cal)
    print(f"  probed {len(claims)} claims x 2 models in {time.time() - t:.0f}s")
    for m in (a, b):
        r = report[m]["calibration"]
        print(f"  calibration {m}: " + (f"a={r['a']} b={r['b']} anchor accuracy {r['accuracy']:.0%}"
                                        if r else "FAILED (anchors unusable)"))
    print(f"\n  {'label':9}{a:>12}{b:>12}{'gap':>7}  claim")
    groups = {"fact": [], "contested": []}
    wrong = {a: 0, b: 0}
    flips = 0
    for (label, text), c in zip(CLAIMS, claims):
        pa, pb = c.beliefs[a], c.beliefs[b]
        gap = CP.disagreement(c, a, b)
        tag = "true" if label is True else "false" if label is False else "contested"
        if gap is not None:
            groups["fact" if label is not None else "contested"].append(gap)
            flips += (pa.p - 0.5) * (pb.p - 0.5) < 0
        if label is not None:
            for m, bl in ((a, pa), (b, pb)):
                if bl.p is not None and (bl.p >= 0.5) != label:
                    wrong[m] += 1
        cell = lambda bl: f"{bl.p:.2f}" if bl.p is not None else "n/a"
        print(f"  {tag:9}{cell(pa):>12}{cell(pb):>12}"
              f"{(f'{gap:.2f}' if gap is not None else '—'):>7}  {text[:52]}")
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    nfact = sum(1 for l, _ in CLAIMS if l is not None)
    print(f"\n  mean gap: labelled facts {mean(groups['fact']):.3f}   "
          f"contested {mean(groups['contested']):.3f}")
    print(f"  opposite judgements: {flips}/{len(claims)}")
    both = [(c.beliefs[a].log_odds, c.beliefs[b].log_odds, lab)
            for (lab, _), c in zip(CLAIMS, claims)
            if c.beliefs[a].valid and c.beliefs[b].valid]
    rho_all = spearman([x for x, _, _ in both], [y for _, y, _ in both])
    cont = [(x, y) for x, y, lab in both if lab is None]
    rho_c = spearman([x for x, _ in cont], [y for _, y in cont])
    print(f"  rank agreement (Spearman): all claims {rho_all:+.2f} (n={len(both)})   "
          f"contested only {rho_c:+.2f} (n={len(cont)})")
    print("  High rank agreement with a large gap means one family is biased, not "
          "that the two believe different things.")
    print(f"  errors on labelled facts: {a} {wrong[a]}/{nfact}   {b} {wrong[b]}/{nfact}")
    print("  An error one family makes and the other does not is exactly what a "
          "cross-family adversary is meant to catch.")


def part2():
    print("\n" + "=" * 78)
    print("PART 2  REPEATED-OBJECTION DETECTION: prefix vs embedding")
    prefix = lambda x, y: x.lower()[:60] == y.lower()[:60]
    idx = CP.NoveltyIndex()
    sims = []
    for x, y in SAME + DIFFERENT:
        n = CP.NoveltyIndex()
        n.similarity([x])
        s = n.similarity([y])
        if s is None:
            print(f"  embedding model unavailable: {n.error}")
            return
        sims.append(s[0])
    th = config.NOVELTY_THRESHOLD
    k = len(SAME)
    for name, same_hit, diff_hit in (
            ("prefix (first 60 chars)", [prefix(x, y) for x, y in SAME],
             [prefix(x, y) for x, y in DIFFERENT]),
            (f"embedding (cos >= {th})", [s >= th for s in sims[:k]],
             [s >= th for s in sims[k:]])):
        print(f"  {name:26} repeats caught {sum(same_hit)}/{len(SAME)}   "
              f"false merges {sum(diff_hit)}/{len(DIFFERENT)}")
    print("  The threshold was chosen on these same pairs, so the embedding row is "
          "optimistic; treat it as an upper bound.")


def part3(n):
    print("\n" + "=" * 78)
    print(f"PART 3  DO THE SIGNALS PREDICT CONCESSIONS?  {n} debate(s), steering OFF")
    import diogenes as D
    config.COUPLING_STEER = False
    eng = D.DiogenesEngine(memory=None)
    rows = []
    for i in range(n):
        q = QUESTIONS[i % len(QUESTIONS)]
        t = time.time()
        d = eng.deliberate(q, stance="question")
        rows += d.coupling.get("targets", [])
        print(f"  [{i + 1}/{n}] {time.time() - t:5.0f}s  {len(d.coupling.get('targets', []))} "
              f"targeted objections  {q[:55]}")
    rows = [r for r in rows if r["verdict"] in ("conceded", "rebutted")]
    if not rows:
        print("  No resolved, targeted objections recorded.")
        return

    def rate(sub):
        return (f"{sum(r['verdict'] == 'conceded' for r in sub) / len(sub):.0%} "
                f"of {len(sub)}") if sub else "—"

    unc = sorted((r for r in rows if r["uncertainty"] is not None), key=lambda r: r["uncertainty"])
    if len(unc) >= 3:
        third = len(unc) // 3
        print(f"  conceded, most committed third : {rate(unc[:third])}")
        print(f"  conceded, least committed third: {rate(unc[-third:])}")
    gaps = [r for r in rows if r["gap"] is not None]
    print(f"  conceded, families agree (gap < 0.4)   : {rate([r for r in gaps if r['gap'] < 0.4])}")
    print(f"  conceded, families disagree (gap >= 0.4): {rate([r for r in gaps if r['gap'] >= 0.4])}")
    print("  Prediction: the second line of each pair is higher. With this few "
          "objections, a difference is a lead to follow, not a finding.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--debates", type=int, default=0)
    args = ap.parse_args()
    part1()
    part2()
    if args.debates:
        part3(args.debates)
