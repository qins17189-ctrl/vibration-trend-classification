"""Vibration trend classification and onset estimation.

Entry for the make.fun bounty "Vibration Trend Classification and
Onset Estimation".  Only the Python 3.13 standard library is used.

Usage (as run by the grader):
    python3 -P -s main.py
with MAKEFUN_INPUT_DIR pointing at a directory of ``*.in`` files and
MAKEFUN_OUTPUT_DIR pointing at the directory for the matching ``*.out``
files.  Each input file is one UTF-8 JSON line::

    {"timestamps": [...], "values": [...]}

and each output file is one JSON line::

    {"label": "...", "onset_time": <timestamp or null>}

Method, from the bounty brief:
  * Readings are sorted by timestamp.  A single reading that deviates
    from both neighbours while the neighbours agree is a glitch and is
    replaced by the neighbours' mean, so one bad point can never create
    an onset or a spike.
  * Low inactive readings (value < 1) are excluded from the active
    series, unless that would leave too few readings, in which case all
    readings are used (a low-baseline series must not be discarded).
  * ``insufficient_data`` when there are fewer than 15 active readings,
    or when the active readings span less than 14 days and no flat
    (no-change) pattern is present, or when no onset can be confirmed.
  * ``no_change`` when the active range is < 2, or <= 0.5% of the
    maximum, or (for >= 5 readings) every step is <= 0.05 in absolute
    value and the total range is < 10.
  * An onset is the first index where the values start changing
    consistently and substantially: either two consecutive steps in the
    same direction, each >= 2% of the value before the step, or one
    abrupt step of >= 10% after which the new level holds (a step
    across an inactive period).  A change < 2% is a blip, not an onset.
  * After the onset: if the values keep rising (allowing only tiny
    <= 1% dips) and the final stretch is flat, the series moved to a
    persistent higher plateau -> ``step_stable``; if they keep rising
    to the end -> ``sustained_rise``; if they rise to a peak and then
    fall back to near the pre-onset baseline (or lose at least half
    of the rise) -> ``spike_recovery``.
  * ``onset_time`` is the timestamp of the first changed (active)
    reading; it is null for ``no_change`` and ``insufficient_data``.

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
    """Replace single-point deviations by the neighbours' mean."""
    out = list(vs)
    for i in range(1, len(vs) - 1):
        prev, cur, nxt = vs[i - 1], vs[i], vs[i + 1]
        if abs(nxt - prev) <= 0.05 * max(abs(prev), 1e-9):
            if (abs(cur - prev) > 0.10 * max(abs(prev), 1e-9)
                    and abs(cur - nxt) > 0.10 * max(abs(nxt), 1e-9)):
                out[i] = (prev + nxt) / 2.0
    return out


def _find_onset(vs):
    """Return the index of the first changed reading, or None."""
    m = len(vs)
    for i in range(1, m - 1):
        prev, cur, nxt = vs[i - 1], vs[i], vs[i + 1]
        if cur == prev:
            continue
        jump = cur - prev
        # Abrupt step that then holds its new level.
        if abs(jump) >= 0.10 * max(abs(prev), 1e-9):
            if abs(nxt - cur) <= 0.05 * max(abs(cur), 1e-9):
                return i
        # Two consecutive steps, same direction, each >= 2%.
        d1 = vs[i] - vs[i - 1]
        d2 = vs[i + 1] - vs[i]
        if d1 == 0 or d2 == 0 or (d1 > 0) != (d2 > 0):
            continue
        if (abs(d1) >= 0.02 * max(abs(vs[i - 1]), 1e-9)
                and abs(d2) >= 0.02 * max(abs(vs[i]), 1e-9)):
            return i
    return None


def _label_after_onset(vs, onset):
    """Classify the shape of the series after the onset."""
    post = vs[onset:]
    pre = vs[:onset]
    baseline = _median(pre) if pre else post[0]
    if baseline <= 0:
        baseline = post[0]
    peak = max(post)
    rise = peak - baseline
    nondec = True
    for i in range(1, len(post)):
        if post[i] < post[i - 1] - 0.01 * max(abs(post[i - 1]), 1e-9):
            nondec = False
            break
    if nondec:
        final = post[-1]
        j = len(post) - 1
        while j > 0 and abs(post[j - 1] - final) <= 0.02 * max(abs(final), 1e-9):
            j -= 1
        flat_len = len(post) - j
        if (flat_len >= 3 and flat_len >= 0.30 * len(post)
                and final >= baseline * 1.10):
            return "step_stable"
        return "sustained_rise"
    tail = post[-3:] if len(post) >= 3 else post
    tail_med = _median(tail)
    if rise > 0 and (abs(tail_med - baseline) <= 0.30 * max(abs(baseline), 1e-9)
                     or tail_med <= baseline + 0.20 * rise):
        return "spike_recovery"
    if rise > 0 and (peak - tail_med) >= 0.5 * rise:
        return "spike_recovery"
    return "sustained_rise"


def classify(timestamps, values):
    """Return (label, onset_time) for one series."""
    if len(values) < 4 or len(timestamps) < 4:
        return "insufficient_data", None
    n = min(len(timestamps), len(values))
    pairs = sorted(zip(timestamps[:n], values[:n]), key=lambda p: p[0])
    orig_ts = [p[0] for p in pairs]
    vs = _remove_glitches([float(p[1]) for p in pairs])
    ts = [float(p[0]) for p in pairs]
    active = [i for i, v in enumerate(vs) if v >= 1.0]
    if len(active) >= 15 or (len(active) >= 4 and _median(vs) >= 1.0):
        idx = active
    else:
        idx = list(range(n))
    a_vs = [vs[i] for i in idx]
    a_ts = [ts[i] for i in idx]
    a_orig = [orig_ts[i] for i in idx]
    m = len(a_vs)
    if m < 15:
        return "insufficient_data", None
    lo, hi = min(a_vs), max(a_vs)
    rng = hi - lo
    if rng < 2 or rng <= 0.005 * hi:
        return "no_change", None
    if m >= 5 and rng < 10:
        if all(abs(a_vs[i + 1] - a_vs[i]) <= 0.05 for i in range(m - 1)):
            return "no_change", None
    if a_ts[-1] - a_ts[0] < 14:
        return "insufficient_data", None
    onset = _find_onset(a_vs)
    if onset is None or m - onset < 3:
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
