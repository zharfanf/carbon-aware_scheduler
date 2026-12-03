# check_classes.py
from collections import Counter
from generate_jobs import generate_jobs

TYPES = ["IoT", "Web", "Multimedia", "DataAnalytics", "ML"]


def classify(runtime, slack, arrival):
    """Post-hoc classifier used for results.csv (must not change)."""
    if runtime == 1 and slack <= 1:
        return "IoT"
    if runtime <= 2 and slack <= 2 and 6 <= arrival <= 18:
        return "Web"
    if runtime == 3 and slack <= 2:
        return "DataAnalytics"
    if runtime >= 3 and slack >= 3:
        return "ML"
    return "Multimedia"


def main():
    jobs = generate_jobs(100, seed=42)
    print(f"Generated {len(jobs)} jobs, seed=42\n")

    # --- 1. Classified counts ---
    classified = Counter(
        classify(j["runtime"], j["slack"], j["arrival"]) for j in jobs
    )
    print("Classified counts:")
    for k in TYPES:
        print(f"  {k:15s} {classified[k]:3d}")

    # --- 2. Drawn (generator label) counts ---
    drawn = Counter(j["type"] for j in jobs)
    print("\nDrawn (generator label):")
    for k in TYPES:
        print(f"  {k:15s} {drawn[k]:3d}")

    # --- 3. Transition matrix: drawn -> classified ---
    print("\nTransition matrix (drawn -> classified):")
    header = f"{'drawn \\ classified':<20s}" + "".join(f"{t[:5]:>8s}" for t in TYPES)
    print(header)
    for src in TYPES:
        row = Counter(
            classify(j["runtime"], j["slack"], j["arrival"])
            for j in jobs if j["type"] == src
        )
        line = f"{src:<20s}" + "".join(f"{row[t]:>8d}" for t in TYPES)
        print(line)

    # --- 4. Mismatch list ---
    mismatches = [
        (j["id"], j["type"],
         classify(j["runtime"], j["slack"], j["arrival"]),
         j["runtime"], j["slack"], j["arrival"])
        for j in jobs
        if j["type"] != classify(j["runtime"], j["slack"], j["arrival"])
    ]
    print(f"\nMismatches: {len(mismatches)}")
    for mid, gt, ct, rt, sl, ar in mismatches[:15]:
        print(f"  id={mid:<3d} gen={gt:<14s} cls={ct:<14s} "
              f"(runtime={rt}, slack={sl}, arrival={ar})")
    if len(mismatches) > 15:
        print(f"  ... and {len(mismatches) - 15} more")


if __name__ == "__main__":
    main()