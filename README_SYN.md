# PS12 Synthetic Clips — SYN3

## Overview

180 synthetic underwater acoustic clips (3 sets × 60 clips) generated in the competition format, with 7-class ground truth annotations at three difficulty levels.

Each clip contains 1–3 acoustic events embedded in real ocean ambient noise at controlled SNR levels, with full traceability of every component.

## Sets

| Set | SNR Range | Difficulty | Clips |
|-----|-----------|------------|-------|
| SYN3_hard | 1–6 dB | Hard — events faintly visible on spectrogram | 60 |
| SYN3_medium | 6–9 dB | Medium — events audible with attention | 60 |
| SYN3_easy | 9–12 dB | Easy — events clearly audible | 60 |

## Contents (per set)

| File | Description |
|------|-------------|
| `SYN3_{level}_Test_001.wav` … `_060.wav` | Synthetic audio clips (16 kHz, float32, mono) |
| `SYN3_{level}_GT.csv` | Ground truth annotations (S2M1 format) |
| `SYN3_{level}_metadata.csv` | Full provenance and augmentation details per event |

## Ground Truth Format (GT CSV)

Columns: `file_name, start_time, end_time, class_name, category_id`

Matches the S2M1_GT.csv format. Timestamps rounded to nearest second. Each annotation row represents one acoustic event. Overlapping events at the same time region have separate rows with different start/end boundaries.

### Class Labels

| category_id | class_name |
|-------------|------------|
| 1 | large_vessel |
| 2 | small_vessel |
| 3 | marine_whale |
| 4 | marine_dolphin |
| 5 | other_marine_animal |
| 6 | natural_sound |
| 7 | other_anthropogenic |

## Clip Types

Four types of clips are generated in configurable proportions (default 30/15/15/40%):

- **Single event** — one acoustic event, no overlaps
- **Same-class overlap** — two events of the same class, partially overlapping with staggered boundaries
- **Cross-class overlap** — 2–3 events of different classes, partially overlapping with staggered boundaries
- **Multi-separate** — 2–3 events of any class, NO temporal overlap

This mirrors the competition data structure where ~65% of clips contain 2 concurrent events and some clips have non-overlapping events at different times.

## Construction Method

**Ambient beds:** Unannotated time regions (≥20s, confirmed silent by GT) extracted from preprocessed competition clips (S1, S2, S2M1, I3_Test). 322 ambient gaps totalling 4.3 hours across 4 recording sessions.

**Acoustic events:** Extracted from S2M1 competition clips using RMS-gated detection within GT-annotated regions. Only events with peak RMS ≥ 0.0045 are used — this filters out acoustically empty events that passed the per-clip percentile gate but have no audible content. 291 events across all 7 classes. Each event is matched to its 7-class label from the original S2M1 GT by temporal overlap.

**Augmentation:** Each event is augmented with one of 5 techniques before placement:

1. Circular time shift — shifts the waveform cyclically
2. Gain scaling — random amplitude variation (±20%)
3. Time masking — zeroes out a contiguous block (2.5–10% of event duration)
4. Ambient mixing — blends 80% event + 20% real ocean ambient
5. Doppler warping — simulates CPA speed variation (±5% time stretch)

Phase randomization and combined augmentation were excluded because they destroy the temporal structure of impulsive sounds (dolphin clicks, anthropogenic pings), making them unrecognizable.

**SNR-controlled mixing:** Events are scaled to achieve a target SNR relative to the local ambient energy, then additively mixed into the ambient bed. The event is scaled, not the ambient — preserving natural ocean noise characteristics.

## Metadata (metadata CSV)

One row per placed event with full provenance:

- **Ambient source:** which clip and time region the ambient bed was taken from
- **Event source:** which extracted event WAV was used, from which original clip
- **Augmentation:** which technique was applied, with exact parameters
- **Placement:** start/end time and target SNR in the synthetic clip

## Preprocessing Applied

All source audio (ambient and events) has been preprocessed with:

1. Resampling to 16 kHz
2. 8 kHz ambient fill (for clips originally at 8 kHz SR)
3. IIR notch filter at 62.5 Hz fundamental (127 harmonics, 1 Hz bandwidth) — removes the recording chain comb artifact
4. Highpass 2.5 Hz Butterworth (order 4) — removes ocean swell infrasound

## Quality Control

Each set has been verified with:

- **RMS audit** — event RMS vs quiet RMS per clip, per-class breakdown, measured SNR
- **QC check** — every synthetic label traced back to original S2M1 GT, zero mismatches
- **Overlap analysis** — staggered overlaps, contained overlaps, separate events, same-class overlaps all verified present; zero identical-range artifacts

## Notes

- Clip durations vary (typically 20–120s) based on the ambient gap length
- Events sourced exclusively from S2M1 to ensure accurate 7-class labels
- Up to 2 events may overlap at any given time, matching competition rules
- Seed-controlled generation for reproducibility (hard=100, medium=200, easy=300)
- SYN3_hard clips may require spectrogram view for event verification at 1–6 dB SNR

## Version History

| Version | Changes |
|---------|---------|
| SYN1 | Initial generation with 7 augmentation types, SNR 3–15 dB |
| SYN2 | Removed phase randomization and combined augmentation, SNR 6–15 dB |
| SYN3 | Added peak_rms filter (≥0.0045), three SNR tiers, four clip types (added multi_separate), single label per event |

---

*Generated by Oravont Systems LLP for PS12 Grand Challenge*
