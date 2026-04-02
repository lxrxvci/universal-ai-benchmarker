import torch
import openvino as ov
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import ssl

# Bypass SSL check just like we did in the baseline
ssl._create_default_https_context = ssl._create_unverified_context

def main():
    print("1. Loading standard PyTorch model...")
    weights = MobileNet_V2_Weights.DEFAULT
    # Notice we keep this on the CPU for conversion!
    model = mobilenet_v2(weights=weights) 
    model.eval()

    # Create a dummy input tensor so OpenVINO knows the shape of our data
    dummy_input = torch.randn(1, 3, 224, 224)

    print("2. Converting model to OpenVINO format...")
    # This is the magic line. It translates PyTorch code into Intel's optimized math operations.
    ov_model = ov.convert_model(model, example_input=dummy_input)

    print("3. Saving OpenVINO IR files...")
    # This will create two files: model.xml (the architecture) and model.bin (the weights)
    ov.save_model(ov_model, 'mobilenet_v2_openvino.xml')
    
    print("✅ Conversion Complete! Check your folder for the .xml and .bin files.")

if __name__ == "__main__":
    main()
