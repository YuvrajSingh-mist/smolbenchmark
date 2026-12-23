"""Integrate sampled GPU power over first-token-to-completion intervals.

Historical laptop telemetry uses Asia/Kolkata local timestamps. Set
RTX_TELEMETRY_TIMEZONE for runs recorded in another timezone. No extrapolation
or median-power fallback is permitted; gaps over 1 s invalidate a request.
"""
import bisect
import json
import math
import os
from pathlib import Path
from zoneinfo import ZoneInfo

TELEMETRY_TZ = ZoneInfo(os.environ.get("RTX_TELEMETRY_TIMEZONE", "Asia/Kolkata"))
MAX_GAP_S = 1.0

def integrate(samples, start, end):
    """Trapezoids with linearly interpolated interval boundaries; no extrapolation."""
    times = [t for t, _ in samples]
    i = bisect.bisect_right(times, start) - 1
    if i < 0 or not times or end > times[-1] or end <= start:
        return None
    energy = 0.0
    while i + 1 < len(samples) and samples[i][0] < end:
        t0, p0 = samples[i]
        t1, p1 = samples[i + 1]
        if t1 <= t0 or t1 - t0 > MAX_GAP_S:
            return None
        a, b = max(start, t0), min(end, t1)
        if b > a:
            pa = p0 + (p1-p0) * (a-t0)/(t1-t0)
            pb = p0 + (p1-p0) * (b-t0)/(t1-t0)
            energy += (pa+pb)*0.5*(b-a)
        i += 1
    return energy if energy > 0 else None

def decode_energy(combo_dir, smi):
    samples = sorted({t: p for t, p, *_ in smi
                      if math.isfinite(t) and math.isfinite(p) and p >= 0}.items())
    path = Path(combo_dir) / "profile_export.jsonl"
    requests = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
                meta, metrics = record.get("metadata", record), record.get("metrics", {})
                if meta.get("was_cancelled") or meta.get("context_overflow_skip") or record.get("error"):
                    continue
                def metric(key):
                    entry = metrics.get(key, {})
                    return entry.get("value"), entry.get("unit")
                ttft, unit = metric("time_to_first_token")
                tokens, token_unit = metric("output_sequence_length")
                start_ns, end_ns = meta.get("request_start_ns"), meta.get("request_end_ns")
                if unit != "ms" or token_unit != "tokens" or not all(
                    isinstance(v, (int, float)) and math.isfinite(v)
                    for v in (ttft, tokens, start_ns, end_ns)):
                    continue
                start, end = (start_ns + ttft*1e6)/1e9, end_ns/1e9
                if ttft < 0 or tokens <= 0 or start >= end:
                    continue
                requests.append((start, end, tokens))
            except (ValueError, TypeError, AttributeError):
                continue
    total_j = total_s = total_tokens = 0.0
    matched = 0
    # These harnesses run at concurrency one. Reject overlapping intervals.
    requests.sort()
    overlapping = any(a[1] > b[0] for a, b in zip(requests, requests[1:]))
    for start, end, tokens in requests if not overlapping else []:
        joules = integrate(samples, start, end)
        if joules is None:
            continue
        total_j += joules
        total_s += end-start
        total_tokens += tokens
        matched += 1
    return dict(tok_j=total_tokens/total_j if total_j else None,
                power_w=total_j/total_s if total_s else None,
                energy_j=total_j if matched else None, tokens=total_tokens,
                matched_requests=matched, eligible_requests=len(requests),
                duration_s=total_s)
