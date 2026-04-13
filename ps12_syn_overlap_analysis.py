"""
ps12_syn_overlap_analysis.py
Analyze overlap patterns in synthetic clip GT annotations.

Checks:
  - Staggered overlaps (event B starts during A, extends beyond A)
  - Fully contained (event B entirely within A)
  - Separate (no temporal overlap)
  - Same-class overlaps
  - Distinct single vs multi-label event counts

Usage:
  python ps12_syn_overlap_analysis.py --syn_dir synthetic_clips\SYN3_hard
"""

import csv
import argparse
from pathlib import Path
from collections import defaultdict

BASE = Path(r"C:\Users\Admin\uw_project\PS12")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--syn_dir", type=str, required=True)
    args = parser.parse_args()

    syn_dir = Path(args.syn_dir)
    if not syn_dir.is_absolute():
        syn_dir = BASE / syn_dir

    gt_path = list(syn_dir.glob("*_GT.csv"))[0]
    set_name = gt_path.stem.replace("_GT", "")

    # Load GT grouped by clip
    clips = defaultdict(list)
    with open(gt_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            clips[row["file_name"]].append({
                "start": float(row["start_time"]),
                "end": float(row["end_time"]),
                "class": row["class_name"],
            })

    print(f"{'=' * 80}")
    print(f"Overlap Analysis: {set_name}")
    print(f"{'=' * 80}")
    print(f"Total clips: {len(clips)}")
    print(f"Total GT rows: {sum(len(v) for v in clips.values())}")

    # Analyze each clip
    n_single_event_clips = 0      # clips with exactly 1 annotation
    n_multi_ann_clips = 0         # clips with 2+ annotations
    n_staggered = 0               # partial overlap, boundaries differ
    n_contained = 0               # one event fully inside another
    n_separate = 0                # no temporal overlap between events
    n_identical_range = 0         # same start AND end (source-level multi-label)
    n_same_class_overlap = 0      # same class overlapping
    n_cross_class_overlap = 0     # different class overlapping

    staggered_examples = []
    contained_examples = []
    same_class_examples = []

    for fname, anns in sorted(clips.items()):
        if len(anns) <= 1:
            n_single_event_clips += 1
            continue

        n_multi_ann_clips += 1

        # Check all pairs
        for i in range(len(anns)):
            for j in range(i + 1, len(anns)):
                a, b = anns[i], anns[j]
                a_s, a_e = a["start"], a["end"]
                b_s, b_e = b["start"], b["end"]

                # Ensure a starts first
                if b_s < a_s:
                    a_s, a_e, b_s, b_e = b_s, b_e, a_s, a_e
                    a, b = b, a

                # Check overlap type
                if a_e <= b_s:
                    # No overlap
                    n_separate += 1
                elif a_s == b_s and a_e == b_e:
                    # Identical range (source-level multi-label)
                    n_identical_range += 1
                elif b_s >= a_s and b_e <= a_e:
                    # B fully contained in A
                    n_contained += 1
                    contained_examples.append(
                        f"  {fname}  A={a['class']}[{a_s:.0f}-{a_e:.0f}s] "
                        f"contains B={b['class']}[{b_s:.0f}-{b_e:.0f}s]")
                elif b_s < a_e and b_e > a_e:
                    # Staggered: B starts during A, extends beyond A
                    n_staggered += 1
                    staggered_examples.append(
                        f"  {fname}  A={a['class']}[{a_s:.0f}-{a_e:.0f}s] "
                        f"<-overlap-> B={b['class']}[{b_s:.0f}-{b_e:.0f}s]")

                # Same vs cross class overlap check
                has_overlap = not (a_e <= b_s)  # any temporal overlap
                if has_overlap:
                    if a["class"] == b["class"]:
                        n_same_class_overlap += 1
                        same_class_examples.append(
                            f"  {fname}  {a['class']}  "
                            f"[{a_s:.0f}-{a_e:.0f}s] + [{b_s:.0f}-{b_e:.0f}s]")
                    else:
                        n_cross_class_overlap += 1

    # Report
    print(f"\n--- Clip types ---")
    print(f"  Single-annotation clips: {n_single_event_clips}")
    print(f"  Multi-annotation clips:  {n_multi_ann_clips}")

    print(f"\n--- Annotation pair overlap types ---")
    total_pairs = n_separate + n_identical_range + n_contained + n_staggered
    print(f"  Total pairs analyzed:    {total_pairs}")
    print(f"  Separate (no overlap):   {n_separate}")
    print(f"  Identical range:         {n_identical_range}  "
          f"(source-level multi-label, same start+end)")
    print(f"  Fully contained:         {n_contained}  "
          f"(shorter event inside longer)")
    print(f"  Staggered overlap:       {n_staggered}  "
          f"(partial overlap, different boundaries)")

    print(f"\n--- Overlap class analysis ---")
    print(f"  Same-class overlaps:     {n_same_class_overlap}")
    print(f"  Cross-class overlaps:    {n_cross_class_overlap}")

    if staggered_examples:
        print(f"\n--- Staggered overlap examples (first 10) ---")
        for ex in staggered_examples[:10]:
            print(ex)

    if contained_examples:
        print(f"\n--- Contained overlap examples (first 10) ---")
        for ex in contained_examples[:10]:
            print(ex)

    if same_class_examples:
        print(f"\n--- Same-class overlap examples (first 10) ---")
        for ex in same_class_examples[:10]:
            print(ex)

    if n_staggered == 0:
        print(f"\n*** WARNING: No staggered overlaps found! ***")
        print(f"    All overlaps are either identical-range (multi-label) "
              f"or fully contained.")
        print(f"    Competition clips have staggered overlaps where one "
              f"event cuts across")
        print(f"    another's boundary. The generator's force_overlap_with "
              f"logic may need fixing.")

    print(f"\n{'=' * 80}")


if __name__ == "__main__":
    main()
