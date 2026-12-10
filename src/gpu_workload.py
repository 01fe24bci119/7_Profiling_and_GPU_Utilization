import argparse
import time
import torch
from torch.profiler import profile, ProfilerActivity


def run_baseline(device, steps=10, batch_size=2048, dim=4096):
    w1 = torch.randn(dim, dim, device=device)
    w2 = torch.randn(dim, dim, device=device)
    host_batches = [torch.randn(batch_size, dim) for _ in range(steps)]

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    for x_cpu in host_batches:
        x_gpu = x_cpu.to(device, non_blocking=False)
        out = torch.relu(x_gpu @ w1)
        out = torch.relu(out @ w2)
        torch.cuda.synchronize()

    total_time = time.perf_counter() - start_time
    return total_time


def run_optimized(device, steps=10, batch_size=2048, dim=4096):
    w1 = torch.randn(dim, dim, device=device)
    w2 = torch.randn(dim, dim, device=device)
    host_batches = [torch.randn(batch_size, dim).pin_memory() for _ in range(steps)]

    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    gpu_buffers = [torch.empty((batch_size, dim), device=device) for _ in range(2)]

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    for i in range(steps):
        s_idx = i % 2
        stream = streams[s_idx]
        with torch.cuda.stream(stream):
            gpu_buffers[s_idx].copy_(host_batches[i], non_blocking=True)
            out = torch.relu(gpu_buffers[s_idx] @ w1)
            out = torch.relu(out @ w2)

    torch.cuda.synchronize()
    total_time = time.perf_counter() - start_time
    return total_time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "optimized"], required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--trace", type=str, default="trace.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runner = run_baseline if args.mode == "baseline" else run_optimized

    runner(device, steps=2)

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True
    ) as prof:
        elapsed = runner(device, steps=args.steps)

    prof.export_chrome_trace(args.trace)
    print(f"Mode: {args.mode} | Total Time: {elapsed * 1000:.2f} ms | Trace saved: {args.trace}")


if __name__ == "__main__":
    main()
