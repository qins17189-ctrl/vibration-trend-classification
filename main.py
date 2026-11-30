"""Vibration trend classification and onset estimation.

Entry for the make.fun bounty "Vibration Trend Classification and
Onset Estimation".  Only the Python 3.13 standard library is used.

Usage (as run by the grader): python3 -P -s main.py, with
MAKEFUN_INPUT_DIR pointing at a directory of ``*.in`` files and
MAKEFUN_OUTPUT_DIR at the directory for the matching ``*.out`` files.
Each input is one UTF-8 JSON line {"timestamps": [...], "values": [...]}
and each output is one JSON line {"label": ..., "onset_time": ...}.

Method, from the bounty brief (RULES.txt):
  * Values are positive amplitudes on very different scales, so every
    threshold below is relative to the series' own baseline, never an
    absolute amplitude.  A single reading that deviates from both
    neighbours while the neighbours agree is a glitch and is replaced
    by the neighbours' mean.
  * Low inactive readings (value < 0.05) are excluded from the active
    series, unless that would leave fewer than 15 readings, in which
    case all readings are used.
  * A change is confirmed only if there are at least 15 active
    readings spanning at least 14 days overall, at least 6 strictly
    before the onset spanning at least 10 days, and at least 7 at or
    after the onset spanning at least 14 days.  Otherwise the answer
    is ``insufficient_data``.  A change with no such confirmation, or
    a series with too few active readings, is insufficient, not a
    change and not ``no_change``.
  * The onset is the first reading where a sustained upward shift
    begins.  Two detectors are used.  (1) Abrupt step: one reading
    jumps at least 8% over the previous reading, the median of the
    next 5 readings is at least 10% above the median of the previous
    5, and both sides are flat (at least 4 of 5 readings within 15%
    of their side's median).  This catches small steps such as a
    1.05 -> 1.20 level shift, which a gradual drift never shows.
    (2) Sustained shift: the median of the next 5 active readings is
    at least 1.6x the median of the previous 5 and at least 1.6x the
    starting baseline, and the shift persists for the next 10
    readings.  The onset is then walked back only through readings
    that are already at least half the level reached at the
    detection point, so a gradual rise is dated at its start without
    walking back through an unrelated earlier elevation.
  * A shift to a level that was already present at the start of the
    series is a recurring operating level, not a change.
  * After the onset: if the values rise to a peak at least 2x the
    baseline and the low half of the last 10 readings falls back to
    within 1.4x of the baseline, the label is ``spike_recovery``;
    if the median of the last third of the post-onset readings is at
    least 1.5x the baseline but no more than 1.25x the median of the
    first third, the values settled into a plateau and the label is
    ``step_stable``; otherwise the baseline keeps rising and it is
    ``sustained_rise``.
  * With no confirmed change and enough active readings, the label
    is ``no_change`` (including negligible drift and recurring
    levels).  ``onset_time`` is the timestamp of the first changed
    (active) reading, and null for ``no_change``/``insufficient_data``.

The program is deterministic: same input always gives same output.
"""

import json
import os
import sys
from pathlib import Path


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (float(s[mid - 1]) + float(s[mid])) / 2.0


def _remove_glitches(vs):
    out = list(vs)
    for i in range(1, len(vs) - 1):
        prev, cur, nxt = vs[i - 1], vs[i], vs[i + 1]
        ref = (prev + nxt) / 2.0
        if ref > 0 and abs(nxt - prev) <= 0.4 * max(abs(prev), abs(nxt), 1e-12):
            if abs(cur - ref) > 0.8 * ref:
                out[i] = ref
    return out


def _window_median(vs, start, stop):
    return _median(vs[max(0, start):stop])


def _flat(vs, med):
    if med <= 0:
        return False
    return sum(1 for v in vs if abs(v - med) <= 0.15 * med) >= 4


def _find_onset(ts, vs):
    m = len(vs)
    if m < 15:
        return None
    baseline = _median(vs[:5])
    if baseline <= 0:
        return None
    for i in range(1, m - 4):
        pre = _window_median(vs, i - 5, i)
        post = _window_median(vs, i, i + 5)
        if pre <= 0 or post < 1.10 * pre:
            continue
        if vs[i] < 1.08 * vs[i - 1]:
            continue
        if not _flat(vs[max(0, i - 5):i], pre):
            continue
        if not _flat(vs[i:i + 5], post):
            continue
        return i
    for i in range(3, m - 4):
        pre = _window_median(vs, i - 5, i)
        post = _window_median(vs, i, i + 5)
        if pre <= 0 or post < 1.6 * pre or post < 1.6 * baseline:
            continue
        nxt = vs[i:i + 10]
        if len(nxt) < 5:
            continue
        if _median(nxt) < 1.3 * baseline and sum(
                1 for v in nxt if v >= 1.5 * baseline) < 5:
            continue
        onset = i
        level = vs[i]
        while onset > 0:
            prev_v = vs[onset - 1]
            following = vs[onset - 1:onset + 2]
            if (prev_v >= 1.2 * baseline and prev_v >= 0.5 * level
                    and _median(following) >= 1.2 * baseline):
                onset -= 1
            else:
                break
        return onset
    return None


def _confirmed(ts, vs, onset):
    m = len(vs)
    if m < 15 or ts[-1] - ts[0] < 14:
        return False
    if onset < 6 or ts[onset - 1] - ts[0] < 10:
        return False
    if m - onset < 7 or ts[-1] - ts[onset] < 14:
        return False
    return True


def _label_after_onset(vs, onset):
    post = vs[onset:]
    pre = vs[:onset]
    baseline = _median(pre) if pre else post[0]
    if baseline <= 0:
        baseline = post[0]
    peak = max(post)
    elevated = sum(1 for v in post if v >= 2.0 * baseline)
    tail_sorted = sorted(post[-10:]) if len(post) >= 10 else sorted(post)
    tail_low = _median(tail_sorted[:max(1, len(tail_sorted) // 2)])
    if peak >= 2.0 * baseline and elevated >= 3 and tail_low <= 1.4 * baseline:
        return "spike_recovery"
    third = max(3, len(post) // 3)
    first_third = _median(post[:third])
    last_third = _median(post[-third:])
    if last_third >= 1.5 * baseline and last_third <= 1.25 * first_third:
        return "step_stable"
    late = post[len(post) * 3 // 5:] if len(post) >= 5 else post
    tail = _median(post[-5:]) if len(post) >= 5 else _median(post)
    if late and tail >= 1.5 * baseline:
        spread = (max(late) - min(late)) / max(_median(late), 1e-12)
        if spread <= 0.30:
            return "step_stable"
    return "sustained_rise"


def classify(timestamps, values):
    if len(values) < 4 or len(timestamps) < 4:
        return "insufficient_data", None
    n = min(len(timestamps), len(values))
    pairs = sorted(zip(timestamps[:n], values[:n]), key=lambda p: p[0])
    orig_ts = [p[0] for p in pairs]
    vs = _remove_glitches([float(p[1]) for p in pairs])
    ts = [float(p[0]) for p in pairs]
    active = [i for i, v in enumerate(vs) if v >= 0.05]
    idx = active if len(active) >= 15 else list(range(n))
    a_vs = [vs[i] for i in idx]
    a_ts = [ts[i] for i in idx]
    a_orig = [orig_ts[i] for i in idx]
    m = len(a_vs)
    if m < 15:
        return "insufficient_data", None
    onset = _find_onset(a_ts, a_vs)
    if onset is None:
        if a_ts[-1] - a_ts[0] >= 14:
            return "no_change", None
        return "insufficient_data", None
    early = _median(a_vs[:max(5, m // 4)])
    late_level = _median(a_vs[onset:])
    if early > 0 and abs(late_level - early) <= 0.4 * early:
        return "no_change", None
    if not _confirmed(a_ts, a_vs, onset):
        return "insufficient_data", None
    label = _label_after_onset(a_vs, onset)
    return label, a_orig[onset]


def _process_file(in_file, out_file):
    try:
        data = json.loads(in_file.read_text(encoding="utf-8").strip())
        label, onset = classify(data.get("timestamps") or [],
                                data.get("values") or [])
    except Exception:
        label, onset = "insufficient_data", None
    out_file.write_text(json.dumps({"label": label, "onset_time": onset},
                                  ensure_ascii=False) + "\n",
                        encoding="utf-8")


def main(argv=None):
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    in_path = Path(input_dir)
    if in_path.is_file():
        files = [in_path]
    else:
        files = sorted(in_path.glob("*.in"))
    for in_file in files:
        _process_file(in_file, out_dir / (in_file.stem + ".out"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
