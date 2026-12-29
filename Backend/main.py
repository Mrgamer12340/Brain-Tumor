from io import BytesIO
from pathlib import Path
import urllib.request

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from torchvision import models, transforms

# 1. File paths
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_FILE = BASE_DIR.parent / "Frontend" / "index.html"
TUMOR_MODEL_PATH = BASE_DIR / "weights" / "brain_tumor_vgg16.pth"
GRADE_MODEL_PATH = BASE_DIR / "weights" / "brats_vgg16_grade.pth"

MODEL_URLS = {
    TUMOR_MODEL_PATH: "https://github.com/Mrgamer12340/Brain-Tumor/releases/download/v1.0/brain_tumor_vgg16.pth",
    GRADE_MODEL_PATH: "https://github.com/Mrgamer12340/Brain-Tumor/releases/download/v1.0/brats_vgg16_grade.pth",
}

# 2. Class names (must match training order)
TUMOR_CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
GRADE_CLASSES = ["LGG", "HGG"]
GRADE_NAMES = {"LGG": "Low-Grade (LGG)", "HGG": "High-Grade (HGG)"}
GRADE_LEVELS = ["Low-Grade (LGG)", "High-Grade (HGG)"]

# 3. Image preprocessing (makes any uploaded photo match training format)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),                              # resize photo to 224x224
    transforms.ToTensor(),                                      # convert pixels 0-255 -> 0-1
    transforms.Normalize([0.485, 0.456, 0.406],                 # same mean/std as Colab
                         [0.229, 0.224, 0.225]),
])


# 4. Build empty VGG16 structure and fill it with your saved .pth weights
def load_model(weights_path: Path, num_classes: int):
    # Download from GitHub Releases if the .pth file is not on disk yet
    if not weights_path.exists():
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {weights_path.name} from GitHub Releases...")
        urllib.request.urlretrieve(MODEL_URLS[weights_path], weights_path)

    # Step A: create empty VGG16 layers (no training, no internet download)
    model = models.vgg16(weights=None)
    model.classifier = nn.Sequential(
        nn.Linear(25088, 1024),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(1024, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, num_classes),
    )

    # Step B: load your trained weights from the .pth file into the model
    saved_weights = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(saved_weights)

    # Step C: switch to prediction mode (turns off Dropout)
    model.to(device)
    model.eval()
    return model


# Load both models once when the server starts
tumor_model = load_model(TUMOR_MODEL_PATH, num_classes=4)
grade_model = load_model(GRADE_MODEL_PATH, num_classes=2)


# 5. Helper to run one model and sort probabilities highest-first
def get_scores(model, img_tensor, class_names):
    with torch.inference_mode():
        probs = torch.softmax(model(img_tensor), dim=1)[0].tolist()
    scores = [{"label": name, "score": p} for name, p in zip(class_names, probs)]
    scores.sort(key=lambda x: x["score"], reverse=True)
    return scores


# 6. Create FastAPI app
app = FastAPI(title="NeuroScan API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Route 1: Show the frontend website
@app.get("/")
def home():
    return FileResponse(FRONTEND_FILE)


# Route 2: Simple status check
@app.get("/health")
def health():
    return {"status": "ok", "device": str(device)}


# Route 3: Upload an MRI image and get combined result from both models
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read uploaded image
    data = await file.read()
    try:
        image = Image.open(BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Please upload a valid image (JPG or PNG).")

    # Prepare image for VGG16
    img_tensor = preprocess(image).unsqueeze(0).to(device)

    # Model 1: Tumor type (Glioma, Meningioma, Pituitary, No Tumor)
    tumor_scores = get_scores(tumor_model, img_tensor, TUMOR_CLASSES)
    top_tumor = tumor_scores[0]

    # Model 2: Tumor grade (LGG or HGG) - only if a tumor is found
    grade_result = None
    if top_tumor["label"] != "No Tumor":
        raw_grade = get_scores(grade_model, img_tensor, GRADE_CLASSES)
        grade_scores = [{"label": GRADE_NAMES[s["label"]], "score": s["score"]} for s in raw_grade]
        top_grade = grade_scores[0]
        grade_result = {
            "label": top_grade["label"],
            "confidence": top_grade["score"],
            "scores": grade_scores,
            "levels": GRADE_LEVELS,
            "rank": GRADE_LEVELS.index(top_grade["label"]),
        }

    # Send combined result back to frontend
    return {
        "label": top_tumor["label"],
        "confidence": top_tumor["score"],
        "scores": tumor_scores,
        "grade": grade_result,
    }
