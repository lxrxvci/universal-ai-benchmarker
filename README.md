# 🚀 Universal AI Hardware Profiler (M4 Silicon vs. OpenVINO)

An engineering benchmarking suite designed to evaluate cross-platform AI inference performance. This project tests a standard computer vision model (MobileNetV2) across different hardware accelerators (CPU, GPU, NPU) and compilation frameworks to measure real-world latency and throughput.

## 📊 The Benchmark Results
*Hardware: 2025 Apple MacBook Air (M4 Chip, 10-core CPU, 10-core GPU, 16-core Neural Engine)*

| Framework / Hardware | Compiler / Backend | Latency | Throughput |
| :--- | :--- | :--- | :--- |
| **PyTorch** | Apple Metal (MPS / GPU) | 3.91 ms | 255.56 FPS |
| **Intel OpenVINO** | OpenVINO IR (CPU) | 1.64 ms | 608.73 FPS |
| **Apple Core ML** | Neural Engine (NPU) | **0.39 ms** | **2566.74 FPS** |

## 🧠 Engineering Insights
1. **NPU Dominance:** Converting the model to Apple's native Core ML format to utilize the M4 Neural Engine resulted in a **10x speedup** over the baseline GPU performance.
2. **Compiler Efficiency:** Intel's OpenVINO toolkit, despite running solely on the CPU, outperformed standard PyTorch on the GPU by stripping away Python overhead and utilizing hyper-optimized C++ execution graphs.
3. **Hardware-Software Co-Design:** This data demonstrates that selecting the correct inference compiler is just as critical as the underlying silicon architecture.

## 🛠️ Tech Stack
* **Language:** Python 3.11
* **AI Frameworks:** PyTorch, Torchvision
* **Optimization Compilers:** Intel OpenVINO, Apple `coremltools`

## 🚀 How to Run Locally
1. Clone this repository.
2. Create a virtual environment and install dependencies: `pip install torch torchvision openvino coremltools numpy`
3. Run the complete benchmark suite: `python final_benchmark.py`