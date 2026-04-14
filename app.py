
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from datasets import load_dataset

dataset = load_dataset("thels07/asl_sign_languages_alphabets_v03")
ASL_LABELS = dataset["train"].features["label"].names

st.set_page_config(page_title="ASL Alphabet Classifier (Abdulrahman Chalabi)", layout="centered")

model_path = "ASL_resnet50_LR003_V7.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Loading the model
model = models.resnet50(pretrained=True)

# Freeze all layers
for param in model.parameters():
    param.requires_grad = False

num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 26)
model = model.to(device)

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
])

def predict(image):
    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

    return ASL_LABELS[pred.item()], conf.item()

st.title("ASL Classifier (Abdulrahman Chalabi)")
st.write("This is a small UI that connects to the model to classify ASL images into letters")
st.caption(f"Model Version: {model_path}")


uploaded_file = st.file_uploader("Upload image", type=["jpg","png","jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image)

    if st.button("Predict"):
        label, confidence = predict(image)
        st.success(label)
        st.info(f"{confidence * 100:.2f}%")
