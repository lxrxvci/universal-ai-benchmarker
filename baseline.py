import torch
import time
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import ssl

# Bypass SSL check (if you used Option 2)
ssl._create_default_https_context = ssl._create_unverified_context

def main():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        
    print(f"✅ Using device: {device}")

    # 1. Load the model
    weights = MobileNet_V2_Weights.DEFAULT
    model = mobilenet_v2(weights=weights).to(device)
    model.eval()
    
    # 2. Create a "dummy" image (1 image, 3 color channels, 224x224 pixels)
    # We send this image to the same device (MPS) as the model
    dummy_input = torch.randn(1, 3, 224, 224).to(device)

    # 3. WARMUP (Wake up the GPU)
    print("Warming up the M4 GPU...")
    for _ in range(10):
        with torch.no_grad():
            model(dummy_input)

    # 4. THE BENCHMARK
    iterations = 100
    print(f"Running benchmark for {iterations} iterations...")
    
    start_time = time.time()
    
    for _ in range(iterations):
        with torch.no_grad():
            model(dummy_input)
            
    end_time = time.time()
    
    # 5. CALCULATE METRICS
    total_time = end_time - start_time
    avg_latency = (total_time / iterations) * 1000 # Convert to milliseconds
    fps = iterations / total_time
    
    print("\n📊 --- BASELINE RESULTS ---")
    print(f"Average Latency: {avg_latency:.2f} ms")
    print(f"Throughput: {fps:.2f} Frames Per Second (FPS)")

if __name__ == "__main__":
    main()
