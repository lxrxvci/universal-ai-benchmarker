import torch
import coremltools as ct
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import ssl

# Bypass SSL check
ssl._create_default_https_context = ssl._create_unverified_context

def main():
    print("1. Loading standard PyTorch model...")
    weights = MobileNet_V2_Weights.DEFAULT
    model = mobilenet_v2(weights=weights)
    model.eval()

    # Create a dummy input tensor
    dummy_input = torch.randn(1, 3, 224, 224)

    print("2. Tracing the model for Apple Core ML...")
    # Apple requires us to trace the model execution first
    traced_model = torch.jit.trace(model, dummy_input)

    print("3. Converting to Core ML format...")
    # Convert using coremltools
    mlmodel = ct.convert(
        traced_model,
        inputs=[ct.TensorType(name="input", shape=dummy_input.shape)],
        compute_units=ct.ComputeUnit.ALL # This tells it to use CPU, GPU, and NPU!
    )

    print("4. Saving the Core ML package...")
    # Save it as an .mlpackage file
    mlmodel.save("mobilenet_v2.mlpackage")
    
    print("✅ Conversion Complete! Check your folder for mobilenet_v2.mlpackage.")

if __name__ == "__main__":
    main()
