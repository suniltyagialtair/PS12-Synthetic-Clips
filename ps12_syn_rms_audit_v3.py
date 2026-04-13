"""
ps12_syn_rms_audit.py
Measure RMS of acoustic events vs quiet (unannotated) portions
in synthetic clips using the GT CSV.

Usage:
  python ps12_syn_rms_audit.py
  python ps12_syn_rms_audit.py --syn_dir synthetic_clips\SYN1
"""

import csv
import numpy as np
import soundfile as sf
from pathlib import Path
from collections import defaultdict

BASE = Path(r"C:\Users\Admin\uw_project\PS12")
SYN_DIR = BASE / "synthetic_clips" / "SYN1"
SR = 16000


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--syn_dir", type=str,
                        default=str(SYN_DIR))
    args = parser.parse_args()
    syn_dir = Path(args.syn_dir)

    # Find GT CSV
    gt_files = list(syn_dir.glob("*_GT.csv"))
    if not gt_files:
        print(f"ERROR: No GT CSV found in {syn_dir}")
        return
    gt_path = gt_files[0]
    print(f"GT: {gt_path}")

    # Load annotations grouped by file
    anns_by_file = defaultdict(list)
    with open(gt_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            anns_by_file[row["file_name"]].append({
                "start_s": float(row["start_time"]),
                "end_s": float(row["end_time"]),
                "class": row["class_name"],
            })

    # Process each clip
    event_rms_all = []
    quiet_rms_all = []
    per_class_rms = defaultdict(list)
    snr_all = []

    wav_files = sorted(syn_dir.glob("*.wav"))
    print(f"Clips: {len(wav_files)}")
    print()
    print(f"{'Clip':<28s}  {'Dur':>5s}  {'#Evt':>4s}  "
          f"{'Evt RMS':>10s}  {'Quiet RMS':>10s}  {'SNR dB':>7s}")
    print("-" * 80)

    for wav_path in wav_files:
        fname = wav_path.name
        audio, sr = sf.read(str(wav_path), dtype="float32")
        clip_dur = len(audio) / sr

        anns = anns_by_file.get(fname, [])

        # Merge overlapping annotations
        sorted_anns = sorted(anns, key=lambda a: a["start_s"])
        merged = []
        for a in sorted_anns:
            s, e = int(a["start_s"] * sr), int(a["end_s"] * sr)
            s = max(0, s)
            e = min(len(audio), e)
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        # Event RMS (per annotation, unmerged — for per-class stats)
        for a in sorted_anns:
            s = max(0, int(a["start_s"] * sr))
            e = min(len(audio), int(a["end_s"] * sr))
            if e > s:
                seg = audio[s:e]
                rms = np.sqrt(np.mean(seg ** 2))
                event_rms_all.append(rms)
                per_class_rms[a["class"]].append(rms)

        # Merged event RMS (for clip-level SNR)
        event_samples = np.concatenate(
            [audio[s:e] for s, e in merged]) if merged else np.array([])
        evt_rms = np.sqrt(np.mean(event_samples ** 2)) if len(
            event_samples) > 0 else 0.0

        # Quiet portions = everything NOT in merged annotations
        quiet_mask = np.ones(len(audio), dtype=bool)
        for s, e in merged:
            quiet_mask[s:e] = False
        quiet_samples = audio[quiet_mask]
        quiet_rms = np.sqrt(np.mean(quiet_samples ** 2)) if len(
            quiet_samples) > 0 else 0.0

        # SNR
        if quiet_rms > 1e-10:
            snr_db = 20 * np.log10(evt_rms / quiet_rms)
        else:
            snr_db = float("inf")

        quiet_rms_all.append(quiet_rms)
        snr_all.append(snr_db)

        print(f"{fname:<28s}  {clip_dur:5.0f}  {len(anns):4d}  "
              f"{evt_rms:10.6f}  {quiet_rms:10.6f}  {snr_db:7.1f}")

    # Summary
    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    evt_arr = np.array(event_rms_all)
    quiet_arr = np.array(quiet_rms_all)
    snr_arr = np.array([s for s in snr_all if s != float("inf")])

    print(f"\nEvent RMS ({len(evt_arr)} annotations):")
    print(f"  mean={evt_arr.mean():.6f}  std={evt_arr.std():.6f}  "
          f"min={evt_arr.min():.6f}  max={evt_arr.max():.6f}")

    print(f"\nQuiet RMS ({len(quiet_arr)} clips):")
    print(f"  mean={quiet_arr.mean():.6f}  std={quiet_arr.std():.6f}  "
          f"min={quiet_arr.min():.6f}  max={quiet_arr.max():.6f}")

    print(f"\nMeasured SNR ({len(snr_arr)} clips):")
    print(f"  mean={snr_arr.mean():.1f} dB  std={snr_arr.std():.1f}  "
          f"min={snr_arr.min():.1f}  max={snr_arr.max():.1f}")

    print(f"\nPer-class event RMS:")
    for cls in sorted(per_class_rms.keys()):
        arr = np.array(per_class_rms[cls])
        print(f"  {cls:<25s}  n={len(arr):3d}  "
              f"mean={arr.mean():.6f}  min={arr.min():.6f}  "
              f"max={arr.max():.6f}")


if __name__ == "__main__":
    main()
