import torch
import openvino as ov
import coremltools as ct
import time
import numpy as np
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

ITERATIONS = 100

def run_pytorch():
    print("Loading PyTorch (MPS/GPU)...")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).to(device)
    model.eval()
    dummy = torch.randn(1, 3, 224, 224).to(device)
    
    for _ in range(10): model(dummy) # Warmup
    
    start = time.time()
    for _ in range(ITERATIONS):
        with torch.no_grad():
            model(dummy)
    total_time = time.time() - start
    return (total_time / ITERATIONS) * 1000, ITERATIONS / total_time

def run_openvino():
    print("Loading Intel OpenVINO (CPU)...")
    core = ov.Core()
    # Read the files we generated on Day 3
    model = core.read_model("mobilenet_v2_openvino.xml")
    compiled_model = core.compile_model(model, "CPU")
    
    # OpenVINO prefers standard Numpy arrays instead of PyTorch tensors
    dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    for _ in range(10): compiled_model([dummy]) # Warmup
    
    start = time.time()
    for _ in range(ITERATIONS):
        compiled_model([dummy])
    total_time = time.time() - start
    return (total_time / ITERATIONS) * 1000, ITERATIONS / total_time

def run_coreml():
    print("Loading Apple Core ML (NPU/Neural Engine)...")
    # Read the package we generated on Day 4
    model = ct.models.MLModel("mobilenet_v2.mlpackage")
    dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    for _ in range(10): model.predict({"input": dummy}) # Warmup
    
    start = time.time()
    for _ in range(ITERATIONS):
        model.predict({"input": dummy})
    total_time = time.time() - start
    return (total_time / ITERATIONS) * 1000, ITERATIONS / total_time

def main():
    print("\n🏁 STARTING THE M4 AI HARDWARE BENCHMARK 🏁\n")
    
    pt_lat, pt_fps = run_pytorch()
    ov_lat, ov_fps = run_openvino()
    cml_lat, cml_fps = run_coreml()
    
    print("\n" + "="*55)
    print(f"{'Framework / Hardware':<30} | {'Latency':<8} | {'Throughput'}")
    print("-" * 55)
    print(f"{'PyTorch (M4 GPU)':<30} | {pt_lat:>5.2f} ms | {pt_fps:>6.2f} FPS")
    print(f"{'Intel OpenVINO (M4 CPU)':<30} | {ov_lat:>5.2f} ms | {ov_fps:>6.2f} FPS")
    print(f"{'Apple Core ML (M4 NPU)':<30} | {cml_lat:>5.2f} ms | {cml_fps:>6.2f} FPS")
    print("="*55 + "\n")

if __name__ == "__main__":
    main()
