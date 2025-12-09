# ===============================================
# STEP 1: Install Required Libraries
# ===============================================
!pip install torch torchvision pillow gradio transformers huggingface_hub opencv-python

# ===============================================
# STEP 2: Import Libraries
# ===============================================
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import gradio as gr
import urllib.request
import numpy as np

# ===============================================
# STEP 3: Load Pretrained ResNet-50 Model
# ===============================================
model = models.resnet50(weights="ResNet50_Weights.DEFAULT")
model.eval()  # Set to evaluation mode

# ===============================================
# STEP 4: Define Image Transformations
# ===============================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ===============================================
# STEP 5: Download ImageNet Class Labels
# ===============================================
url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
urllib.request.urlretrieve(url, "imagenet_classes.txt")

with open("imagenet_classes.txt") as f:
    classes = [line.strip() for line in f.readlines()]

# ===============================================
# STEP 6: Define Prediction Function
# ===============================================
def predict(image):
    """
    Input: PIL image or numpy array
    Output: JSON with Predicted Product and Confidence
    """
    # Convert numpy image to PIL
    image = Image.fromarray(image)
    
    # Apply transforms
    img_t = transform(image).unsqueeze(0)  # Add batch dimension

    # Forward pass
    with torch.no_grad():
        outputs = model(img_t)

    # Softmax for probabilities
    probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
    conf, idx = torch.max(probabilities, dim=0)

    return {
        "Predicted Product": classes[idx],
        "Confidence": float(round(conf.item(), 4))
    }

# ===============================================
# STEP 7: Build Gradio Interface
# ===============================================
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Upload or Capture Product Image"),
    outputs=gr.JSON(label="Prediction Result"),
    title="Product Recognition System (AR Ready)",
    description="""
    Upload an image of your product. 
    The ML model predicts the product class.
    This can be used to automatically load the corresponding 3D AR model.
    """
)

# Launch the demo
demo.launch(share=True)  # share=True generates a public URL
