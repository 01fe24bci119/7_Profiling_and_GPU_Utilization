import json
import argparse


def merge_intervals(intervals):
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def calculate_overlap(list_a, list_b):
    overlap = 0.0
    i, j = 0, 0
    while i < len(list_a) and j < len(list_b):
        start = max(list_a[i][0], list_b[j][0])
        end = min(list_a[i][1], list_b[j][1])
        if start < end:
            overlap += (end - start)
        if list_a[i][1] < list_b[j][1]:
            i += 1
        else:
            j += 1
    return overlap


def analyze(trace_path):
    with open(trace_path, "r") as f:
        data = json.load(f)

    events = data.get("traceEvents", [])
    compute_intervals = []
    memcpy_intervals = []

    for ev in events:
        if ev.get("ph") == "X" and "dur" in ev:
            cat = ev.get("cat", "").lower()
            name = ev.get("name", "").lower()
            ts = ev["ts"]
            dur = ev["dur"]
            if "kernel" in cat:
                compute_intervals.append((ts, ts + dur))
            elif "gpu_memcpy" in cat or "memcpy" in name:
                memcpy_intervals.append((ts, ts + dur))

    merged_compute = merge_intervals(compute_intervals)
    merged_memcpy = merge_intervals(memcpy_intervals)
    all_gpu = merge_intervals(compute_intervals + memcpy_intervals)

    if not all_gpu:
        print("No GPU events found.")
        return

    window_us = all_gpu[-1][1] - all_gpu[0][0]
    busy_us = sum(e - s for s, e in all_gpu)
    idle_us = window_us - busy_us
    overlap_us = calculate_overlap(merged_compute, merged_memcpy)
    utilization = (busy_us / window_us) * 100.0 if window_us > 0 else 0.0

    print(f"Trace File          : {trace_path}")
    print(f"Profiled Window     : {window_us / 1000:.2f} ms")
    print(f"GPU Busy Time       : {busy_us / 1000:.2f} ms")
    print(f"Total Idle Gaps     : {idle_us / 1000:.2f} ms")
    print(f"Copy-Compute Overlap: {overlap_us / 1000:.2f} ms")
    print(f"GPU Utilization     : {utilization:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=str, required=True)
    args = parser.parse_args()
    analyze(args.trace)
