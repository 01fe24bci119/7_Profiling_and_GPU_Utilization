# Experiment 7: GPU Profiling and Utilization Optimization

## 1. Experiment Explanation
When running GPU workloads such as matrix multiplications and activations on an NVIDIA RTX 5060 Ti, the GPU can sit idle when host-to-device memory copies and kernel executions happen one after another instead of overlapping. In a synchronous baseline setup with pageable host memory, each batch transfer stalls execution before compute runs.

By switching to **pinned host memory** (`pin_memory()`) and **multiple CUDA streams** (double buffering), host-to-device transfers (`Memcpy HtoD`) overlap with GPU kernel execution (`compute-bound` and `memory-bound` kernels), reducing idle gaps and improving total throughput.

---

## 2. Objective
* Verify Python, PyTorch, CUDA, and GPU hardware status (`nvidia-smi`) before running experiments.
* Profile a baseline GPU workload (`trace_baseline.json`) and inspect its execution, trace metrics, and Perfetto timeline.
* Profile an optimized GPU workload (`trace_optimized.json`) using pinned memory and CUDA streams, then compare execution time, GPU utilization, idle gaps, and copy-compute overlap.

---

## 3. Technical Stack
* **Language:** Python 3.11.9
* **Deep Learning & Profiling:** PyTorch 2.15.0+cu134 (`torch.cuda`, `torch.profiler`)
* **GPU & Timeline Tools:** `nvidia-smi` (Driver 621.40, CUDA UMD 13.5), Perfetto UI (`ui.perfetto.dev`)
* **Data & Plotting:** NumPy, Matplotlib

---

## 4. Step-by-Step Procedure & Commands

### Step 1: Verify Python, GPU, and PyTorch CUDA Setup
Check Python version, GPU details, and PyTorch CUDA availability.
```powershell
python --version && nvidia-smi && python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```
> **Command Explanation:** Prints the Python version, shows the `nvidia-smi` GPU table (NVIDIA GeForce RTX 5060 Ti), and confirms PyTorch detects CUDA.

![Environment and GPU Check](ss/nvisi-smi.png)

---

### Step 2: Install Required Dependencies
Install the Python packages required by the project.
```powershell
pip install -r requirements.txt
```
> **Command Explanation:** Installs all required Python libraries listed in `requirements.txt`.

---

### Step 3: Run the Baseline Workload with Profiling
Run the unoptimized baseline workload (`200` batches, `67 MB` batch size) and save the profiler trace.
```powershell
python gpu_workload.py --mode baseline --profile
```
> **Command Explanation:** Executes the baseline workload on the GPU (`3.877 s` total time, `51.6 batches/s`) and exports `trace_baseline.json`.

![Baseline Workload Execution](ss/baseline_workload_execution.png)

---

### Step 4: Analyze the Baseline Trace and Inspect the Timeline
Run the trace analyzer on `trace_baseline.json` and open the trace in Perfetto UI.
```powershell
python analyze_trace.py trace_baseline.json
```
> **Command Explanation:** Computes profiled window (`206.41 ms`), kernel busy time (`97.37 ms`), GPU utilization (`47.2%`), copy busy time (`104.17 ms`), overlap (`0.00 ms`), and idle gaps above `50 us` (`97.15 ms`).

![Baseline Trace Analysis](ss/baseline_trace_analysis.png)

![Baseline Perfetto Timeline](ss/baseline_timeline.png)

---

### Step 5: Run the Optimized Workload with Profiling
Run the optimized workload using pinned memory and CUDA streams (`200` batches, `67 MB` batch size).
```powershell
python gpu_workload.py --mode optimized --profile
```
> **Command Explanation:** Executes the optimized workload (`1.865 s` total time, `107.2 batches/s`) with pinned host-to-device copies and exports `trace_optimized.json`.

![Optimized Workload Execution](ss/optimised_workload_execution.png)

---

### Step 6: Analyze the Optimized Trace and Inspect the Timeline
Run the trace analyzer on `trace_optimized.json` and inspect stream overlap in Perfetto UI.
```powershell
python analyze_trace.py trace_optimized.json
```
> **Command Explanation:** Computes profiled window (`104.09 ms`), kernel busy time (`98.17 ms`), GPU utilization (`94.3%`), copy busy time (`51.14 ms`), copy-kernel overlap (`45.48 ms`), and idle gaps above `50 us` (`0.00 ms`).

![Optimized Trace Analysis](ss/optimised_trace_analysis.png)

![Optimized Perfetto Timeline](ss/optimized_timeline.png)

---

## 5. Results Comparison Table

| Metric | Baseline | Optimized | Change / Impact |
| :--- | :---: | :---: | :---: |
| **Workload Total Time** | 3.863 s (3.877 s in profile run) | 1.865 s | **~2.07x faster** |
| **Throughput** | 51.6 batches/s | 107.2 batches/s | **+55.6 batches/s** |
| **Profiled Window** | 206.41 ms | 104.09 ms | **-49.6% shorter window** |
| **Kernel Busy Time** | 97.37 ms | 98.17 ms | Nearly unchanged |
| **Copy Busy Time** | 104.17 ms | 51.14 ms | **-50.9% lower copy time** |
| **Copy Overlapped with Kernel** | 0.00 ms | 45.48 ms | **+45.48 ms overlap** |
| **Idle Gaps (> 50 us)** | 97.15 ms (10 gaps) | 0.00 ms (0 gaps) | **Eliminated** |
| **GPU Utilization** | 47.2% | 94.3% | **+47.1 percentage points** |

### Simple Explanation of the Table
* **Idle Gaps Eliminated:** Idle gaps above `50 us` dropped from `97.15 ms` across `10` gaps in the baseline run to `0.00 ms` in the optimized run.
* **Higher Utilization & Speedup:** Because `45.48 ms` of memory copy overlapped with kernel execution and copy time dropped to `51.14 ms`, GPU utilization rose from `47.2%` to `94.3%` and total workload time fell from `3.863 s` to `1.865 s`.

---

## 6. Performance Graphs & Simple Explanation

| Execution Time | GPU Utilization |
| :---: | :---: |
| ![Execution Time Comparison](results/graphs/exp7_execution_time_comparison.png) | ![GPU Utilization Comparison](results/graphs/exp7_gpu_utilization_comparison.png) |

| Idle Gap Comparison | Copy and Overlap Comparison |
| :---: | :---: |
| ![Idle Gap Comparison](results/graphs/exp7_idle_gap_comparison.png) | ![Copy Overlap Comparison](results/graphs/exp7_copy_overlap_comparison.png) |

### Simple Explanation of the Graphs
1. **Total Workload Execution Time:** Compares total runtime (`3.863 s` baseline vs. `1.865 s` optimized), showing the workload finishes in less than half the time after optimization.
2. **GPU Utilization:** Shows GPU utilization rising from `47.2%` to `94.3%` as stalls are removed.
3. **GPU Idle Gap Time (> 50 us gaps):** Shows `97.15 ms` of idle gap time in the baseline run dropping to `0.00 ms` in the optimized run.
4. **Memory Copy and Copy/Kernel Overlap:** Shows copy busy time dropping from `104.17 ms` to `51.14 ms` while copy/kernel overlap increases from `0.00 ms` to `45.48 ms`.

---

## 7. Folder Structure

```text
Experiment_7_GPU_Profiling/
├── src/
│   ├── gpu_workload.py
│   └── analyze_trace.py
├── ss/
│   ├── nvisi-smi.png
│   ├── baseline_workload_execution.png
│   ├── baseline_trace_analysis.png
│   ├── baseline_timeline.png
│   ├── optimised_workload_execution.png
│   ├── optimised_trace_analysis.png
│   └── optimized_timeline.png
├── results/
│   ├── graphs/
│   │   ├── exp7_execution_time_comparison.png
│   │   ├── exp7_gpu_utilization_comparison.png
│   │   ├── exp7_idle_gap_comparison.png
│   │   └── exp7_copy_overlap_comparison.png
│   └── logs/
│       ├── analysis_summary.txt
│       ├── baseline_nvidia_smi.csv
│       └── optimized_nvidia_smi.csv
├── .gitignore
├── requirements.txt
└── README.md
```
