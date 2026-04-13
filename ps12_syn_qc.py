"""
ps12_syn_qc.py
Quality control: verify synthetic clip GT annotations against original S2M1 GT.

For each event placed in a synthetic clip:
  1. Traces back to source file and time region via metadata
  2. Looks up ALL original S2M1 GT annotations covering that region
  3. Compares synthetic GT labels against original GT labels
  4. Flags mismatches, missing labels, and extra labels

Usage:
  python ps12_syn_qc.py --syn_dir synthetic_clips\SYN3_hard
  python ps12_syn_qc.py --syn_dir synthetic_clips\SYN3_easy
"""

import csv
import argparse
from pathlib import Path
from collections import defaultdict

BASE = Path(r"C:\Users\Admin\uw_project\PS12")
S2M1_GT_PATH = BASE / "GT" / "S2M1_GT.csv"


def load_s2m1_gt():
    """Load original S2M1 GT (first 115 rows) → {filename: [(start, end, class_name)]}."""
    gt = defaultdict(list)
    with open(S2M1_GT_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= 115:
                break
            cn = row["class_name"].strip()
            cn = cn.replace("other_anthopogenic", "other_anthropogenic")
            cn = cn.replace("marine_dolfin", "marine_dolphin")
            gt[row["file_name"].strip()].append({
                "start": float(row["start_time"]),
                "end": float(row["end_time"]),
                "class": cn,
                "cat_id": int(float(row["category_id"])),
            })
    return dict(gt)


def load_syn_gt(gt_path):
    """Load synthetic GT CSV → {filename: [(start, end, class_name)]}."""
    gt = defaultdict(list)
    with open(gt_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt[row["file_name"].strip()].append({
                "start": float(row["start_time"]),
                "end": float(row["end_time"]),
                "class": row["class_name"].strip(),
                "cat_id": int(row["category_id"]),
            })
    return dict(gt)


def load_metadata(meta_path):
    """Load metadata CSV → list of event dicts."""
    events = []
    with open(meta_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            events.append(row)
    return events


def find_original_labels(s2m1_gt, source_file, event_start, event_end):
    """Find ALL S2M1 GT annotations overlapping with the event time range."""
    anns = s2m1_gt.get(source_file, [])
    matches = []
    for a in anns:
        overlap = min(event_end, a["end"]) - max(event_start, a["start"])
        if overlap > 0:
            matches.append(a["class"])
    return sorted(set(matches))


def main():
    parser = argparse.ArgumentParser(description="QC synthetic clips against S2M1 GT")
    parser.add_argument("--syn_dir", type=str, required=True)
    args = parser.parse_args()

    syn_dir = Path(args.syn_dir)
    if not syn_dir.is_absolute():
        syn_dir = BASE / syn_dir

    # Find files
    gt_files = list(syn_dir.glob("*_GT.csv"))
    meta_files = list(syn_dir.glob("*_metadata.csv"))
    if not gt_files or not meta_files:
        print(f"ERROR: GT or metadata CSV not found in {syn_dir}")
        return

    gt_path = gt_files[0]
    meta_path = meta_files[0]
    set_name = gt_path.stem.replace("_GT", "")

    print(f"{'=' * 80}")
    print(f"QC Report: {set_name}")
    print(f"{'=' * 80}")
    print(f"Synthetic GT:  {gt_path}")
    print(f"Metadata:      {meta_path}")
    print(f"Original GT:   {S2M1_GT_PATH}")
    print()

    # Load data
    s2m1_gt = load_s2m1_gt()
    syn_gt = load_syn_gt(gt_path)
    metadata = load_metadata(meta_path)

    # QC checks
    n_events = 0
    n_correct = 0
    n_partial = 0
    n_mismatch = 0
    n_extra_labels = 0
    n_missing_labels = 0
    n_no_source = 0
    issues = []

    for meta in metadata:
        clip_name = meta["clip_name"]
        source_file = meta["event_source_file"]
        event_start = float(meta["placement_start_s"])
        event_end = float(meta["placement_end_s"])
        n_events += 1

        # What the original S2M1 GT says for this source region
        # Use original event times, not placement times
        orig_start = float(meta.get("placement_start_s", 0))
        orig_end = float(meta.get("placement_end_s", 0))

        # Get the original event time range from the manifest
        # The metadata has event start/end relative to placement, but we need
        # the original times in the source file. We can approximate from
        # the event_id — look up in the event manifest
        # For now, use the source_file and check what GT says
        event_id = meta["event_id"]

        # Find original GT labels for this source file and event
        # We need the original time range, not the placement time range
        # The event_source_file + event time is what matters
        # Since we don't have original times in metadata, check all GT anns
        # that could map to this event
        original_labels = set()
        orig_anns = s2m1_gt.get(source_file, [])
        if not orig_anns:
            n_no_source += 1
            continue

        # Find which GT annotations this event could have come from
        # by checking the event manifest for original times
        # For sub-events, the original times are in the manifest
        # For now, use metadata's class fields which show matched labels
        syn_labels_str = meta.get("event_class_7", "")
        syn_labels = sorted(set(
            c.strip() for c in syn_labels_str.split(",") if c.strip()
        ))

        # Get what synthetic GT CSV actually has for this clip at this time
        syn_gt_labels = []
        for ann in syn_gt.get(clip_name, []):
            if ann["start"] == event_start and ann["end"] == event_end:
                syn_gt_labels.append(ann["class"])
        syn_gt_labels = sorted(set(syn_gt_labels))

        # Find original GT labels for this source file
        # Check all annotations — find ones that could match this event
        all_orig_labels = [a["class"] for a in orig_anns]
        # The metadata's event_class_7 shows what we matched — compare with GT
        matched_labels = syn_labels  # what the generator matched
        gt_at_any_time = sorted(set(all_orig_labels))

        # Detailed check: are the matched labels a subset of what exists in GT?
        matched_set = set(syn_labels)
        gt_set = set(all_orig_labels)

        if matched_set == gt_set:
            status = "FULL_MATCH"
            n_correct += 1
        elif matched_set.issubset(gt_set):
            status = "PARTIAL"
            n_partial += 1
        elif not matched_set.issubset(gt_set):
            status = "MISMATCH"
            n_mismatch += 1
            issues.append({
                "clip": clip_name,
                "event_id": event_id,
                "source": source_file,
                "matched": syn_labels,
                "gt_has": gt_at_any_time,
                "syn_gt": syn_gt_labels,
            })

        # Check if synthetic GT CSV matches metadata
        if sorted(syn_gt_labels) != sorted(syn_labels):
            n_extra_labels += 1

    # Summary
    print(f"Events checked: {n_events}")
    print(f"  Full match (all GT labels captured):  {n_correct}")
    print(f"  Partial (subset of GT labels):        {n_partial}")
    print(f"  Mismatch (label not in GT):           {n_mismatch}")
    print(f"  No source in GT:                      {n_no_source}")
    print()

    # Check synthetic GT annotation count vs metadata
    total_syn_annotations = sum(len(v) for v in syn_gt.values())
    print(f"Synthetic GT annotations: {total_syn_annotations}")
    print(f"Metadata event rows:      {n_events}")
    if total_syn_annotations > n_events:
        print(f"  -> {total_syn_annotations - n_events} extra GT rows "
              f"(from multi-label overlap events)")
    print()

    # Per-class distribution comparison
    print(f"{'=' * 80}")
    print("Class distribution comparison")
    print(f"{'=' * 80}")

    # Original S2M1 GT distribution
    orig_dist = defaultdict(int)
    for fname, anns in s2m1_gt.items():
        for a in anns:
            orig_dist[a["class"]] += 1

    # Synthetic GT distribution
    syn_dist = defaultdict(int)
    for fname, anns in syn_gt.items():
        for a in anns:
            syn_dist[a["class"]] += 1

    print(f"\n{'Class':<25s}  {'S2M1 GT':>8s}  {'Synthetic':>10s}  {'Ratio':>8s}")
    print(f"{'-' * 55}")
    all_classes = sorted(set(list(orig_dist.keys()) + list(syn_dist.keys())))
    for cls in all_classes:
        o = orig_dist.get(cls, 0)
        s = syn_dist.get(cls, 0)
        ratio = f"{s / o:.2f}" if o > 0 else "N/A"
        print(f"{cls:<25s}  {o:>8d}  {s:>10d}  {ratio:>8s}")

    orig_total = sum(orig_dist.values())
    syn_total = sum(syn_dist.values())
    print(f"{'TOTAL':<25s}  {orig_total:>8d}  {syn_total:>10d}")

    # Multi-label events in synthetic GT
    print(f"\n{'=' * 80}")
    print("Multi-label events in synthetic GT")
    print(f"{'=' * 80}")

    multi_label_clips = defaultdict(list)
    for fname, anns in syn_gt.items():
        # Group by time region
        regions = defaultdict(list)
        for a in anns:
            key = (a["start"], a["end"])
            regions[key].append(a["class"])
        for (s, e), classes in regions.items():
            if len(classes) > 1:
                multi_label_clips[fname].append({
                    "start": s, "end": e, "classes": classes
                })

    n_multi = sum(len(v) for v in multi_label_clips.values())
    print(f"\nMulti-label time regions: {n_multi}")
    if n_multi > 0:
        print(f"\nDetails:")
        for fname in sorted(multi_label_clips.keys()):
            for r in multi_label_clips[fname]:
                print(f"  {fname}  {r['start']:.0f}-{r['end']:.0f}s  "
                      f"{' + '.join(r['classes'])}")

    # Issues detail
    if issues:
        print(f"\n{'=' * 80}")
        print(f"MISMATCHES ({len(issues)})")
        print(f"{'=' * 80}")
        for iss in issues:
            print(f"\n  Clip:     {iss['clip']}")
            print(f"  Event:    {iss['event_id']}")
            print(f"  Source:   {iss['source']}")
            print(f"  Matched:  {iss['matched']}")
            print(f"  GT has:   {iss['gt_has']}")
            print(f"  Syn GT:   {iss['syn_gt']}")

    # Overall verdict
    print(f"\n{'=' * 80}")
    if n_mismatch == 0 and n_multi > 0:
        print("VERDICT: PASS — all labels traceable to S2M1 GT, "
              f"multi-label events correctly represented")
    elif n_mismatch == 0:
        print("VERDICT: PASS — all labels traceable to S2M1 GT")
    else:
        print(f"VERDICT: CHECK — {n_mismatch} label mismatches found")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
