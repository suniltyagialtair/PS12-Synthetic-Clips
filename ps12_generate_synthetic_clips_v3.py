"""
ps12_generate_synthetic_clips_v3.py
Generate competition-format synthetic clips for PS12 training.

Changes from v2:
  - Phase randomization and combined augmentation removed (destroyed temporal structure)
  - Minimum SNR raised to 6 dB (was 3 dB)
  - Events filtered by peak_rms >= 0.0045 (rejects acoustically empty events)
  - 5 augmentation types: circular, gain, mask, ambient, doppler

Ambient:  unannotated gaps (>=20s) from labeled clips (S1/S2/S2M1/I3_Test)
Events:   labeled event WAVs from labeled_events_p50_v2/ (S2M1 only, 7-class)
Augment:  5 techniques preserving temporal structure
Output:   WAV (16 kHz float32) + GT CSV (S2M1 format) + metadata CSV

Four clip types:
  A) single         — one event, no overlap
  B) same_class     — two events of the same class, staggered overlap
  C) cross_class    — 2-3 events of different classes, staggered overlap
  D) multi_separate — 2-3 events of any class, NO temporal overlap

Usage:
  python ps12_generate_synthetic_clips_v3.py
  python ps12_generate_synthetic_clips_v3.py --set_name SYN3_hard --snr_range 1 6 --seed 100
  python ps12_generate_synthetic_clips_v3.py --set_name SYN3_medium --snr_range 6 9 --seed 200
  python ps12_generate_synthetic_clips_v3.py --set_name SYN3_easy --snr_range 9 12 --seed 300
"""

import os
import csv
import json
import argparse
import random
import numpy as np
import soundfile as sf
from pathlib import Path
from collections import defaultdict
import time

# ─────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────
BASE = Path(r"C:\Users\Admin\uw_project\PS12")

PREPROC_DIRS = {
    "S1":      BASE / "preproc_v2" / "S1",
    "S2":      BASE / "preproc_v2" / "S2",
    "S2M1":    BASE / "preproc_v2" / "S2M1",
    "I3_Test": BASE / "preproc_v2" / "I3_Test",
}

GT_FILES = {
    "S1":      ("coco_json", BASE / "GT" / "S1_GT.json"),
    "S2":      ("coco_json", BASE / "GT" / "S2_GT.json"),
    "S2M1":    ("s2m1_csv",  BASE / "GT" / "S2M1_GT.csv"),
    "I3_Test": ("i3_csv",    BASE / "GT" / "I3_annotations_enriched.csv"),
}

EVENTS_DIR = BASE / "labeled_events_p50_v2"
MANIFEST_PATH = EVENTS_DIR / "manifest_4class.csv"
S2M1_GT_PATH = BASE / "GT" / "S2M1_GT.csv"

OUTPUT_BASE = BASE / "synthetic_clips"

SR = 16000
MIN_GAP_SEC = 20

# 4-class → 7-class default mapping (for S1/S2/I3 events)
CLASS_MAP_4_TO_7 = {
    "vessel":  ("large_vessel",        1),
    "marine":  ("marine_whale",        3),
    "natural": ("natural_sound",       6),
    "anthro":  ("other_anthropogenic", 7),
}

CLASS_NAME_TO_ID = {
    "large_vessel": 1, "small_vessel": 2,
    "marine_whale": 3, "marine_dolphin": 4, "other_marine_animal": 5,
    "natural_sound": 6, "other_anthropogenic": 7,
}

# Augmentation parameters (from ps12_generate_augmentations_v2.py)
GAIN_RANGE = (0.8, 1.2)
MASK_FRAC_RANGE = (0.025, 0.10)   # 2.5-10% of event length
DOPPLER_RANGE = (0.95, 1.05)
AMBIENT_MIX_RATIO = 0.2

SNR_RANGE_DB = (6, 15)

# Minimum peak RMS to include an event — rejects acoustically empty events
# that passed the per-clip percentile RMS gate but have no audible content
MIN_PEAK_RMS = 0.0045

# ═════════════════════════════════════════════════════════════════════
# AUGMENTATION FUNCTIONS (from ps12_generate_augmentations_v2.py)
# ═════════════════════════════════════════════════════════════════════

def aug_circular_shift(x, rng):
    shift = rng.integers(0, len(x))
    return np.roll(x, shift), {"type": "circular", "shift": int(shift)}


def aug_gain_scale(x, rng):
    gain = rng.uniform(*GAIN_RANGE)
    return x * gain, {"type": "gain", "gain": round(float(gain), 4)}


def aug_time_mask(x, rng):
    k = rng.integers(int(len(x) * MASK_FRAC_RANGE[0]),
                     int(len(x) * MASK_FRAC_RANGE[1]) + 1)
    t = rng.integers(0, max(1, len(x) - k))
    x_out = x.copy()
    x_out[t:t + k] = 0
    return x_out, {"type": "mask", "mask_start": int(t), "mask_len": int(k)}


def aug_ambient_mix(x, ambient_segment, rng):
    """Mix event with a slice of ambient audio."""
    amb = ambient_segment
    if len(amb) < len(x):
        amb = np.tile(amb, (len(x) // len(amb)) + 1)[:len(x)]
    elif len(amb) > len(x):
        start = rng.integers(0, max(1, len(amb) - len(x)))
        amb = amb[start:start + len(x)]
    mixed = (1 - AMBIENT_MIX_RATIO) * x + AMBIENT_MIX_RATIO * amb
    return mixed, {"type": "ambient", "mix_ratio": AMBIENT_MIX_RATIO}


def aug_doppler(x, rng):
    factor = rng.uniform(*DOPPLER_RANGE)
    target_len = int(len(x) / factor)
    indices = np.linspace(0, len(x) - 1, target_len)
    x_warped = np.interp(indices, np.arange(len(x)), x)
    if len(x_warped) > len(x):
        x_warped = x_warped[:len(x)]
    elif len(x_warped) < len(x):
        x_warped = np.pad(x_warped, (0, len(x) - len(x_warped)), mode="edge")
    return x_warped, {"type": "doppler", "factor": round(float(factor), 4)}


def aug_phase_shift(x, rng):
    X = np.fft.rfft(x)
    mag = np.abs(X)
    rand_phase = rng.uniform(0, 2 * np.pi, size=len(X))
    rand_phase[0] = 0
    if len(x) % 2 == 0:
        rand_phase[-1] = 0
    X_shifted = mag * np.exp(1j * rand_phase)
    x_out = np.fft.irfft(X_shifted, n=len(x))
    return x_out, {"type": "phase", "phase": "randomized"}


def aug_combined(x, ambient_segment, rng):
    params = {"type": "combined", "chain": {}}
    x, p = aug_circular_shift(x, rng)
    params["chain"]["circular"] = p
    x, p = aug_doppler(x, rng)
    params["chain"]["doppler"] = p
    x, p = aug_gain_scale(x, rng)
    params["chain"]["gain"] = p
    x, p = aug_ambient_mix(x, ambient_segment, rng)
    params["chain"]["ambient"] = p
    x, p = aug_time_mask(x, rng)
    params["chain"]["mask"] = p
    x, p = aug_phase_shift(x, rng)
    params["chain"]["phase"] = p
    return x, params


def apply_random_augmentation(x, ambient_segment, rng):
    """Pick one of 5 augmentation types randomly and apply.
    Phase and combined excluded — they destroy temporal structure,
    making impulsive sounds (dolphin clicks, anthropogenic pings)
    unrecognizable to the human ear."""
    choice = rng.integers(0, 5)
    if choice == 0:
        return aug_circular_shift(x, rng)
    elif choice == 1:
        return aug_gain_scale(x, rng)
    elif choice == 2:
        return aug_time_mask(x, rng)
    elif choice == 3:
        return aug_ambient_mix(x, ambient_segment, rng)
    else:
        return aug_doppler(x, rng)


# ═════════════════════════════════════════════════════════════════════
# GT PARSING — find unannotated gaps per clip
# ═════════════════════════════════════════════════════════════════════

def parse_coco_gt(json_path):
    """Parse S1/S2 COCO JSON GT → {filename: [(start, end), ...]}."""
    with open(json_path, "r") as f:
        gt = json.load(f)
    id_to_file = {a["id"]: a["file_name"] for a in gt["audios"]}
    id_to_dur = {a["id"]: a["duration"] for a in gt["audios"]}
    anns = defaultdict(list)
    for a in gt["annotations"]:
        fname = id_to_file[a["audio_id"]]
        anns[fname].append((float(a["start_time"]), float(a["end_time"])))
    # Include files with no annotations (pure ambient)
    durations = {}
    for a in gt["audios"]:
        durations[a["file_name"]] = float(a["duration"])
        if a["file_name"] not in anns:
            anns[a["file_name"]] = []
    return dict(anns), durations


def parse_s2m1_gt(csv_path):
    """Parse S2M1 GT CSV (first 115 rows) → {filename: [(start, end), ...]}."""
    anns = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= 115:
                break
            fname = row["file_name"].strip()
            # Fix known naming: ensure .wav extension
            if not fname.endswith(".wav"):
                fname += ".wav"
            anns[fname].append((float(row["start_time"]), float(row["end_time"])))
    return dict(anns)


def parse_i3_gt(csv_path):
    """Parse I3 enriched CSV → {filename: [(start, end), ...]}."""
    anns = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row["file_name"].strip()
            if not fname.endswith(".wav"):
                fname += ".wav"
            anns[fname].append((float(row["start_time"]), float(row["end_time"])))
    return dict(anns)


def find_gaps(annotations, clip_duration, min_gap=MIN_GAP_SEC):
    """Find unannotated time gaps in a clip.

    Args:
        annotations: list of (start, end) tuples
        clip_duration: total clip length in seconds
        min_gap: minimum gap duration to keep

    Returns:
        list of (gap_start_s, gap_end_s)
    """
    if not annotations:
        # Entire clip is ambient
        if clip_duration >= min_gap:
            return [(0.0, clip_duration)]
        return []

    # Sort and merge overlapping annotations
    sorted_anns = sorted(annotations, key=lambda x: x[0])
    merged = [sorted_anns[0]]
    for s, e in sorted_anns[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    gaps = []
    # Gap before first annotation
    if merged[0][0] >= min_gap:
        gaps.append((0.0, merged[0][0]))
    # Gaps between annotations
    for i in range(len(merged) - 1):
        gap_start = merged[i][1]
        gap_end = merged[i + 1][0]
        if gap_end - gap_start >= min_gap:
            gaps.append((gap_start, gap_end))
    # Gap after last annotation
    if clip_duration - merged[-1][1] >= min_gap:
        gaps.append((merged[-1][1], clip_duration))

    return gaps


def build_ambient_pool():
    """Build pool of unannotated ambient gaps from all labeled clips.

    Returns:
        list of dicts: {set, file, gap_start_s, gap_end_s, duration_s, wav_path}
    """
    pool = []
    total_duration = 0.0

    for set_name, (fmt, gt_path) in GT_FILES.items():
        if not gt_path.exists():
            print(f"  WARNING: GT not found: {gt_path}")
            continue

        preproc_dir = PREPROC_DIRS[set_name]
        if not preproc_dir.exists():
            print(f"  WARNING: preproc dir not found: {preproc_dir}")
            continue

        # Parse GT
        if fmt == "coco_json":
            anns, durations = parse_coco_gt(gt_path)
        elif fmt == "s2m1_csv":
            anns = parse_s2m1_gt(gt_path)
            durations = {}
        elif fmt == "i3_csv":
            anns = parse_i3_gt(gt_path)
            durations = {}

        # Scan all WAVs in preproc dir
        wav_files = sorted(preproc_dir.glob("*.wav"))
        set_gaps = 0

        for wav_path in wav_files:
            fname = wav_path.name

            # Get clip duration from file
            info = sf.info(str(wav_path))
            clip_dur = info.duration

            # Get annotations for this file (try exact name match)
            clip_anns = anns.get(fname, [])
            # Try without set prefix (some GT files omit it)
            if not clip_anns:
                # Try matching by number suffix
                for gt_fname, gt_anns in anns.items():
                    # Match by trailing number: *_XXX.wav
                    if fname.split("_")[-1] == gt_fname.split("_")[-1]:
                        clip_anns = gt_anns
                        break

            gaps = find_gaps(clip_anns, clip_dur)
            for g_start, g_end in gaps:
                dur = g_end - g_start
                pool.append({
                    "set": set_name,
                    "file": fname,
                    "gap_start_s": round(g_start, 2),
                    "gap_end_s": round(g_end, 2),
                    "duration_s": round(dur, 2),
                    "wav_path": str(wav_path),
                })
                total_duration += dur
                set_gaps += 1

        print(f"  {set_name}: {len(wav_files)} clips, "
              f"{set_gaps} gaps (>={MIN_GAP_SEC}s)")

    print(f"  Total ambient pool: {len(pool)} gaps, "
          f"{total_duration:.0f}s ({total_duration / 3600:.1f}h)")
    return pool


# ═════════════════════════════════════════════════════════════════════
# EVENT LOADING + 7-CLASS LABEL LOOKUP
# ═════════════════════════════════════════════════════════════════════

def load_s2m1_7class_lookup():
    """Build per-file list of GT annotation ranges with 7-class labels.
    For S2M1 events only.

    Returns:
        {source_file: [(start, end, class_name_7, category_id), ...]}
    """
    lookup = defaultdict(list)
    if not S2M1_GT_PATH.exists():
        return lookup
    with open(S2M1_GT_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= 115:
                break
            cn = row["class_name"].strip()
            # Fix known typos
            cn = cn.replace("other_anthopogenic", "other_anthropogenic")
            cn = cn.replace("marine_dolfin", "marine_dolphin")
            cat_id = CLASS_NAME_TO_ID.get(cn, int(float(row["category_id"])))
            fname = row["file_name"].strip()
            gt_start = float(row["start_time"])
            gt_end = float(row["end_time"])
            lookup[fname].append((gt_start, gt_end, cn, cat_id))
    n_total = sum(len(v) for v in lookup.values())
    print(f"  S2M1 7-class lookup: {n_total} annotations across "
          f"{len(lookup)} files")
    return dict(lookup)


def match_s2m1_7class(lookup, source_file, event_start_s, event_end_s):
    """Find the best-matching S2M1 GT annotation for an extracted event.

    Match criterion: GT annotation overlaps with event time range.
    If multiple GT annotations overlap, pick the one with most temporal overlap.

    Returns:
        (class_name_7, category_id) or None
    """
    gt_anns = lookup.get(source_file, [])
    if not gt_anns:
        return None

    best = None
    best_overlap = -1

    for gt_start, gt_end, cn, cat_id in gt_anns:
        overlap = min(event_end_s, gt_end) - max(event_start_s, gt_start)
        if overlap > best_overlap and overlap > 0:
            best = (cn, cat_id)
            best_overlap = overlap

    return best


def load_events():
    """Load event manifest and build per-class pools.

    Manifest columns (from manifest_4class.csv):
        event_id, event_name, source, source_file, start_s, end_s,
        duration_s, n_samples, event_rms, peak_rms, threshold, label,
        all_classes, n_overlapping_gts, class_coarse, class_coarse_id,
        is_sub_event, parent_event_id

    Returns:
        events_by_class: {class_4: [event_dict, ...]}
    """
    # Load S2M1 7-class lookup
    s2m1_lookup = load_s2m1_7class_lookup()

    # Find the manifest
    manifest_path = MANIFEST_PATH
    if not manifest_path.exists():
        alt = EVENTS_DIR / "event_manifest.csv"
        if alt.exists():
            manifest_path = alt
        else:
            print(f"  ERROR: No manifest found at {MANIFEST_PATH}")
            return {}

    pools = defaultdict(list)
    n_found = 0
    n_missing = 0
    n_quiet = 0
    n_matched_7class = 0
    n_unmatched_7class = 0
    cls7_counts = defaultdict(int)

    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        print(f"  Manifest columns: {cols}")

        for row in reader:
            # ── Only use S2M1 events (7-class labels) ──
            source = row.get("source", "").strip()
            if source != "S2M1":
                continue

            # ── 4-class label from class_coarse ──
            cls4 = None
            cc = row.get("class_coarse", "").strip().lower()
            if cc in ("vessel", "comp_vessel"):
                cls4 = "vessel"
            elif cc in ("marine", "marine_animal", "comp_marine"):
                cls4 = "marine"
            elif cc in ("natural", "natural_sound", "comp_natural"):
                cls4 = "natural"
            elif cc in ("anthro", "other_anthropogenic",
                        "comp_anthro", "anthropogenic"):
                cls4 = "anthro"
            if cls4 is None:
                continue

            # ── WAV path: EVENTS_DIR / source / event_name ──
            source = row.get("source", "").strip()
            event_name = row.get("event_name", "").strip()
            wav_path = None

            if source and event_name:
                p = EVENTS_DIR / source / event_name
                if p.exists():
                    wav_path = p
                else:
                    # Try with .wav extension
                    if not event_name.endswith(".wav"):
                        p2 = EVENTS_DIR / source / (event_name + ".wav")
                        if p2.exists():
                            wav_path = p2

            if wav_path is None:
                n_missing += 1
                continue

            # ── Filter by peak_rms — reject acoustically empty events ──
            peak_rms_str = row.get("peak_rms", "")
            if peak_rms_str:
                try:
                    if float(peak_rms_str) < MIN_PEAK_RMS:
                        n_quiet += 1
                        continue
                except ValueError:
                    pass

            # ── 7-class label lookup (S2M1 only) ──
            source_file = row.get("source_file", "").strip()
            start_s = row.get("start_s", "")
            end_s = row.get("end_s", "")

            cls7, cat_id = CLASS_MAP_4_TO_7[cls4]  # default
            matched_7class = False

            if source == "S2M1" and start_s and end_s:
                try:
                    match = match_s2m1_7class(
                        s2m1_lookup, source_file,
                        float(start_s), float(end_s))
                    if match:
                        cls7, cat_id = match
                        matched_7class = True
                except (ValueError, TypeError):
                    pass

            if matched_7class:
                n_matched_7class += 1
            else:
                n_unmatched_7class += 1
            cls7_counts[cls7] += 1

            pools[cls4].append({
                "wav_path": str(wav_path),
                "class_4": cls4,
                "class_7": cls7,
                "category_id": cat_id,
                "source_set": source,
                "source_file": source_file,
                "event_id": row.get("event_id", ""),
                "event_name": event_name,
                "start_time": start_s,
                "end_time": row.get("end_s", ""),
            })
            n_found += 1

    if n_missing:
        print(f"  WARNING: {n_missing} events skipped (WAV not found)")
    if n_quiet:
        print(f"  Filtered: {n_quiet} events below peak_rms {MIN_PEAK_RMS}")
    for cls, evts in pools.items():
        print(f"  {cls}: {len(evts)} events")
    print(f"  Total: {n_found} events loaded")
    print(f"  7-class matched: {n_matched_7class}, "
          f"fell back to default: {n_unmatched_7class}")
    print(f"  7-class distribution:")
    for cn in sorted(cls7_counts.keys()):
        print(f"    {cn}: {cls7_counts[cn]}")

    return dict(pools)


# ═════════════════════════════════════════════════════════════════════
# SNR MIXING
# ═════════════════════════════════════════════════════════════════════

def mix_at_snr(ambient_segment, event_signal, target_snr_db):
    """Scale event to achieve target SNR relative to ambient, return scaled event."""
    eps = 1e-10
    p_amb = np.mean(ambient_segment ** 2) + eps
    p_evt = np.mean(event_signal ** 2) + eps
    current_snr = 10 * np.log10(p_evt / p_amb)
    scale = 10 ** ((target_snr_db - current_snr) / 20)
    return event_signal * scale


# ═════════════════════════════════════════════════════════════════════
# CLIP GENERATION
# ═════════════════════════════════════════════════════════════════════

def load_ambient_segment(gap_info):
    """Load the ambient gap audio from a preprocessed clip."""
    audio, sr = sf.read(gap_info["wav_path"], dtype="float32",
                        start=int(gap_info["gap_start_s"] * SR),
                        stop=int(gap_info["gap_end_s"] * SR))
    return audio


def load_event_audio(event_info):
    """Load event WAV."""
    audio, sr = sf.read(event_info["wav_path"], dtype="float32")
    if sr != SR:
        return None
    return audio


def place_event(ambient, event_audio, rng, placed_regions,
                max_overlap=2, force_overlap_with=None):
    """Find a valid position and place event.

    force_overlap_with: if set, (start, end) of an existing event to
                        partially overlap with (not fully contained).
    Returns: (start_sample, end_sample) or None if placement failed.
    """
    evt_len = len(event_audio)
    max_evt_len = int(0.8 * len(ambient))
    if evt_len > max_evt_len:
        event_audio = event_audio[:max_evt_len]
        evt_len = max_evt_len
    if evt_len < SR:  # < 1s
        return None, event_audio

    max_start = len(ambient) - evt_len
    if max_start <= 0:
        return None, event_audio

    for _ in range(50):
        if force_overlap_with is not None:
            # Place so we partially overlap with target region
            ref_s, ref_e = force_overlap_with
            # Overlap range: event must start before ref_e and end after ref_s
            # but NOT be fully contained or fully containing
            # Strategy: start between (ref_s - evt_len + min_overlap) and
            #           (ref_e - min_overlap)
            min_overlap = max(SR, evt_len // 4)  # at least 1s or 25%
            lo = max(0, ref_s - evt_len + min_overlap)
            hi = min(max_start, ref_e - min_overlap)
            if lo > hi:
                lo, hi = 0, max_start
            start_sample = rng.integers(lo, hi + 1)
        else:
            start_sample = rng.integers(0, max_start + 1)

        end_sample = start_sample + evt_len

        # Check overlap count
        overlap_count = sum(
            1 for (s, e) in placed_regions
            if not (end_sample <= s or start_sample >= e)
        )
        if overlap_count > max_overlap:
            continue

        return (start_sample, end_sample), event_audio

    return None, event_audio


def append_event_annotations(annotations, metadata, evt, s, e,
                              aug_params, target_snr):
    """Append ONE GT annotation row and ONE metadata row per placed event.

    Multi-class overlap in synthetic clips comes from physically placing
    separate events with overlapping time regions — not from giving one
    event multiple labels.
    """
    start_s = round(s / SR)
    end_s = round(e / SR)

    annotations.append({
        "start_time": start_s, "end_time": end_s,
        "class_name": evt["class_7"],
        "category_id": evt["category_id"],
    })

    metadata.append({
        "event_source_set": evt["source_set"],
        "event_source_file": evt["source_file"],
        "event_id": evt["event_id"],
        "event_class_4": evt["class_4"],
        "event_class_7": evt["class_7"],
        "event_category_id": evt["category_id"],
        "event_wav": Path(evt["wav_path"]).name,
        "aug_type": aug_params.get("type", "unknown"),
        "aug_params": json.dumps(aug_params),
        "placement_start_s": start_s,
        "placement_end_s": end_s,
        "target_snr_db": round(float(target_snr), 1),
    })


def generate_clip(clip_type, ambient_pool, event_pools, rng,
                  debug=False):
    """Generate one synthetic clip.

    Returns:
        mixed_audio, annotations_list, metadata_list
    """
    # Pick ambient gap
    gap = random.choice(ambient_pool)
    ambient = load_ambient_segment(gap)
    if len(ambient) < MIN_GAP_SEC * SR:
        if debug:
            print(f"    FAIL: ambient too short ({len(ambient)} samples)")
        return None, None, None

    # Keep a clean copy for ambient-mix augmentation
    ambient_clean = ambient.copy()
    annotations = []
    metadata = []
    placed_regions = []

    if clip_type == "single":
        # One event, no overlap
        cls4 = random.choice(list(event_pools.keys()))
        evt = random.choice(event_pools[cls4])
        evt_audio = load_event_audio(evt)
        if evt_audio is None:
            if debug:
                info = sf.info(evt["wav_path"])
                print(f"    FAIL: event SR={info.samplerate} != {SR}"
                      f"  file={Path(evt['wav_path']).name}")
            return None, None, None

        # Augment
        evt_aug, aug_params = apply_random_augmentation(
            evt_audio.astype(np.float64), ambient_clean.astype(np.float64),
            rng)
        evt_aug = evt_aug.astype(np.float32)

        # Place
        target_snr = rng.uniform(*SNR_RANGE_DB)
        placement, evt_aug = place_event(ambient, evt_aug, rng,
                                         placed_regions, max_overlap=0)
        if placement is None:
            return None, None, None

        s, e = placement
        scaled = mix_at_snr(ambient[s:e], evt_aug, target_snr)
        ambient[s:e] += scaled
        placed_regions.append((s, e))

        append_event_annotations(annotations, metadata, evt, s, e,
                                  aug_params, target_snr)

    elif clip_type == "same_class":
        # Two events of same class, overlapping
        cls4 = random.choice(list(event_pools.keys()))
        if len(event_pools[cls4]) < 2:
            return None, None, None
        evts = random.sample(event_pools[cls4], 2)

        first_evt_audio = load_event_audio(evts[0])
        second_evt_audio = load_event_audio(evts[1])
        if first_evt_audio is None or second_evt_audio is None:
            return None, None, None

        for i, (evt, evt_audio) in enumerate(
                [(evts[0], first_evt_audio), (evts[1], second_evt_audio)]):
            evt_aug, aug_params = apply_random_augmentation(
                evt_audio.astype(np.float64),
                ambient_clean.astype(np.float64), rng)
            evt_aug = evt_aug.astype(np.float32)

            target_snr = rng.uniform(*SNR_RANGE_DB)

            if i == 0:
                placement, evt_aug = place_event(
                    ambient, evt_aug, rng, placed_regions, max_overlap=0)
            else:
                # Force partial overlap with first event
                placement, evt_aug = place_event(
                    ambient, evt_aug, rng, placed_regions,
                    max_overlap=2,
                    force_overlap_with=placed_regions[0])

            if placement is None:
                if i == 0:
                    return None, None, None
                continue

            s, e = placement
            scaled = mix_at_snr(ambient[s:e], evt_aug, target_snr)
            ambient[s:e] += scaled
            placed_regions.append((s, e))

            append_event_annotations(annotations, metadata, evt, s, e,
                                      aug_params, target_snr)

    elif clip_type == "cross_class":
        # 2-3 events of different classes, overlapping
        available_classes = list(event_pools.keys())
        n_events = min(rng.integers(2, 4), len(available_classes))
        chosen_classes = random.sample(available_classes, n_events)

        for i, cls4 in enumerate(chosen_classes):
            evt = random.choice(event_pools[cls4])
            evt_audio = load_event_audio(evt)
            if evt_audio is None:
                continue

            evt_aug, aug_params = apply_random_augmentation(
                evt_audio.astype(np.float64),
                ambient_clean.astype(np.float64), rng)
            evt_aug = evt_aug.astype(np.float32)

            target_snr = rng.uniform(*SNR_RANGE_DB)

            if i == 0:
                placement, evt_aug = place_event(
                    ambient, evt_aug, rng, placed_regions, max_overlap=0)
            else:
                # Force partial overlap with first event
                placement, evt_aug = place_event(
                    ambient, evt_aug, rng, placed_regions,
                    max_overlap=2,
                    force_overlap_with=placed_regions[0])

            if placement is None:
                if i == 0:
                    return None, None, None
                continue

            s, e = placement
            scaled = mix_at_snr(ambient[s:e], evt_aug, target_snr)
            ambient[s:e] += scaled
            placed_regions.append((s, e))

            append_event_annotations(annotations, metadata, evt, s, e,
                                      aug_params, target_snr)

    elif clip_type == "multi_separate":
        # 2-3 events of any class, NO temporal overlap
        available_classes = list(event_pools.keys())
        n_events = rng.integers(2, 4)

        for i in range(n_events):
            cls4 = random.choice(available_classes)
            evt = random.choice(event_pools[cls4])
            evt_audio = load_event_audio(evt)
            if evt_audio is None:
                continue

            evt_aug, aug_params = apply_random_augmentation(
                evt_audio.astype(np.float64),
                ambient_clean.astype(np.float64), rng)
            evt_aug = evt_aug.astype(np.float32)

            target_snr = rng.uniform(*SNR_RANGE_DB)

            # Place with NO overlap allowed
            placement, evt_aug = place_event(
                ambient, evt_aug, rng, placed_regions, max_overlap=0)

            if placement is None:
                if i == 0:
                    return None, None, None
                continue

            s, e = placement
            scaled = mix_at_snr(ambient[s:e], evt_aug, target_snr)
            ambient[s:e] += scaled
            placed_regions.append((s, e))

            append_event_annotations(annotations, metadata, evt, s, e,
                                      aug_params, target_snr)

    # Add ambient source info to all metadata rows
    for m in metadata:
        m["ambient_set"] = gap["set"]
        m["ambient_file"] = gap["file"]
        m["ambient_gap_start_s"] = gap["gap_start_s"]
        m["ambient_gap_end_s"] = gap["gap_end_s"]
        m["ambient_gap_duration_s"] = gap["duration_s"]

    return ambient, annotations, metadata


# ═════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="PS12 synthetic clip generator v2"
    )
    parser.add_argument("--n_clips", type=int, default=60)
    parser.add_argument("--set_name", type=str, default="SYN1")
    parser.add_argument("--snr_range", type=float, nargs=2, default=[6, 15])
    parser.add_argument("--type_weights", type=float, nargs=4,
                        default=[0.3, 0.15, 0.15, 0.4],
                        help="Weights for [single, same_class, cross_class, multi_separate]")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    global SNR_RANGE_DB
    SNR_RANGE_DB = tuple(args.snr_range)

    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    print("=" * 60)
    print(f"PS12 Synthetic Clip Generator v3 — Set: {args.set_name}")
    print("=" * 60)

    out_dir = OUTPUT_BASE / args.set_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build ambient pool from unannotated gaps
    print(f"\n--- Ambient pool (gaps >= {MIN_GAP_SEC}s) ---")
    ambient_pool = build_ambient_pool()
    if not ambient_pool:
        print("ERROR: No ambient gaps found.")
        return

    # 2. Load events
    print(f"\n--- Event pool ---")
    event_pools = load_events()
    if not event_pools:
        print("ERROR: No events loaded.")
        return

    # 3. Compute clip type distribution
    clip_types = ["single", "same_class", "cross_class", "multi_separate"]
    weights = args.type_weights
    total_w = sum(weights)
    counts = [int(round(args.n_clips * w / total_w)) for w in weights]
    # Adjust to match exact n_clips
    while sum(counts) < args.n_clips:
        counts[0] += 1
    while sum(counts) > args.n_clips:
        counts[0] -= 1

    type_queue = []
    for ct, n in zip(clip_types, counts):
        type_queue.extend([ct] * n)
    random.shuffle(type_queue)

    print(f"\n--- Diagnostics ---")
    # Test-load one event from each class to check SR and format
    for cls4, evts in event_pools.items():
        evt = evts[0]
        try:
            info = sf.info(evt["wav_path"])
            print(f"  {cls4} sample: {Path(evt['wav_path']).name}  "
                  f"SR={info.samplerate}  frames={info.frames}  "
                  f"dur={info.duration:.1f}s  fmt={info.subtype}")
        except Exception as e:
            print(f"  {cls4} sample: ERROR reading {evt['wav_path']}: {e}")

    # Test-load one ambient gap
    test_gap = ambient_pool[0]
    try:
        test_amb, test_sr = sf.read(test_gap["wav_path"], dtype="float32",
                                     start=int(test_gap["gap_start_s"] * SR),
                                     stop=int(test_gap["gap_end_s"] * SR))
        print(f"  ambient sample: {test_gap['file']}  "
              f"gap={test_gap['gap_start_s']}-{test_gap['gap_end_s']}s  "
              f"loaded={len(test_amb)} samples ({len(test_amb)/SR:.1f}s)  "
              f"SR={test_sr}")
    except Exception as e:
        print(f"  ambient sample: ERROR: {e}")

    print(f"\n--- Generating {args.n_clips} clips ---")
    print(f"  single: {counts[0]}, same_class: {counts[1]}, "
          f"cross_class: {counts[2]}, multi_separate: {counts[3]}")
    print(f"  SNR range: {SNR_RANGE_DB[0]}-{SNR_RANGE_DB[1]} dB")
    print()

    all_annotations = []
    all_metadata = []
    t_start = time.time()

    clip_idx = 0
    attempts = 0
    max_attempts = args.n_clips * 10
    fail_reasons = defaultdict(int)

    while clip_idx < args.n_clips and attempts < max_attempts:
        attempts += 1
        clip_type = type_queue[clip_idx]
        clip_name = f"{args.set_name}_Test_{clip_idx + 1:03d}.wav"

        mixed, anns, meta = generate_clip(
            clip_type, ambient_pool, event_pools, rng,
            debug=(attempts <= 5))

        if mixed is None:
            fail_reasons["generate_returned_None"] += 1
            if attempts <= 5:
                print(f"  DEBUG attempt {attempts}: generate_clip({clip_type})"
                      f" returned None")
            continue

        if not anns:
            fail_reasons["empty_annotations"] += 1
            if attempts <= 5:
                print(f"  DEBUG attempt {attempts}: empty annotations")
            continue

        # Save WAV
        sf.write(str(out_dir / clip_name), mixed, SR, subtype="FLOAT")

        # Record annotations (S2M1 GT format)
        for ann in anns:
            all_annotations.append({
                "file_name": clip_name,
                "start_time": ann["start_time"],
                "end_time": ann["end_time"],
                "class_name": ann["class_name"],
                "category_id": ann["category_id"],
            })

        # Record metadata
        for m in meta:
            m["clip_name"] = clip_name
            m["clip_type"] = clip_type
            m["clip_duration_s"] = round(len(mixed) / SR, 2)
            all_metadata.append(m)

        dur = len(mixed) / SR
        n_events = len(anns)
        aug_types = ", ".join(m["aug_type"] for m in meta)
        print(f"  [{clip_idx + 1:3d}/{args.n_clips}] {clip_name}  "
              f"dur={dur:.0f}s  type={clip_type}  events={n_events}  "
              f"aug=[{aug_types}]")

        clip_idx += 1

    elapsed = time.time() - t_start

    if clip_idx < args.n_clips:
        print(f"\n  WARNING: only generated {clip_idx}/{args.n_clips} clips "
              f"({max_attempts} attempts exhausted)")
        print(f"  Failure reasons: {dict(fail_reasons)}")

    # ── Write GT CSV (S2M1 format) ────────────────────────────────────
    gt_path = out_dir / f"{args.set_name}_GT.csv"
    with open(gt_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["file_name", "start_time", "end_time",
                           "class_name", "category_id"]
        )
        writer.writeheader()
        writer.writerows(all_annotations)

    # ── Write metadata CSV ────────────────────────────────────────────
    meta_path = out_dir / f"{args.set_name}_metadata.csv"
    if all_metadata:
        meta_fields = [
            "clip_name", "clip_type", "clip_duration_s",
            "ambient_set", "ambient_file",
            "ambient_gap_start_s", "ambient_gap_end_s",
            "ambient_gap_duration_s",
            "event_source_set", "event_source_file", "event_id",
            "event_wav",
            "event_class_4", "event_class_7", "event_category_id",
            "aug_type", "aug_params",
            "placement_start_s", "placement_end_s", "target_snr_db",
        ]
        with open(meta_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=meta_fields,
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_metadata)

    # ── Summary ───────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"DONE — {clip_idx} clips, {len(all_annotations)} annotations "
          f"in {elapsed:.0f}s")
    print(f"WAVs:     {out_dir}")
    print(f"GT CSV:   {gt_path}")
    print(f"Metadata: {meta_path}")

    # Class distribution
    cls_counts = defaultdict(int)
    for a in all_annotations:
        cls_counts[a["class_name"]] += 1
    print(f"\nClass distribution:")
    for cls in sorted(cls_counts.keys()):
        print(f"  {cls}: {cls_counts[cls]}")

    # Clip type distribution
    type_counts = defaultdict(int)
    for m in all_metadata:
        type_counts[m["clip_type"]] += 1
    print(f"\nClip type distribution:")
    for ct in clip_types:
        print(f"  {ct}: {type_counts.get(ct, 0)}")

    # Augmentation distribution
    aug_counts = defaultdict(int)
    for m in all_metadata:
        aug_counts[m["aug_type"]] += 1
    print(f"\nAugmentation distribution:")
    for at in sorted(aug_counts.keys()):
        print(f"  {at}: {aug_counts[at]}")

    # Ambient source diversity
    amb_files = set(m["ambient_file"] for m in all_metadata)
    amb_sets = set(m["ambient_set"] for m in all_metadata)
    print(f"\nAmbient sources: {len(amb_files)} unique clips "
          f"from {len(amb_sets)} sets")


if __name__ == "__main__":
    main()
