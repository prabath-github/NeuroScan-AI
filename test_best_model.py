import torch
import torch.nn as nn

from pathlib import Path
from PIL import Image
from torchvision import models, transforms
from tkinter import Tk, filedialog


# ==========================================
# 1. DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. LOAD SAVED BEST CLASSIFICATION MODEL
# ==========================================

checkpoint_path = (
    Path(__file__).resolve().parent
    / "outputs"
    / "efficientnet_b1_classifier_best.pt"
)

if not checkpoint_path.exists():
    raise FileNotFoundError(
        f"Best model not found at: {checkpoint_path}"
    )

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

classes = checkpoint["classes"]

input_size = checkpoint.get("input_size", 224)


# ==========================================
# 3. REBUILD MODEL ARCHITECTURE
# ==========================================

model = models.efficientnet_b1(weights=None)

in_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    in_features,
    len(classes)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)

model.eval()

print("\nBest EfficientNet-B1 model loaded!")
print("Classes:", classes)


# ==========================================
# 4. IMAGE TRANSFORMATION
# ==========================================

transform = transforms.Compose([
    transforms.Resize((input_size, input_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])


# ==========================================
# 5. PREDICTION FUNCTION
# ==========================================

def predict_mri(image_path):

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    predicted_class = classes[predicted_index.item()]

    highest_probability = confidence.item() * 100

    return predicted_class, highest_probability


# ==========================================
# 6. SELECT AND TEST MRI IMAGES IN A LOOP
# ==========================================

while True:

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    image_path = filedialog.askopenfilename(
        title="Select Brain MRI Image",
        filetypes=[
            ("MRI Images", "*.jpg *.jpeg *.png"),
            ("All Files", "*.*")
        ]
    )

    root.destroy()

    if not image_path:
        print("\nNo image selected. Exiting.")
        break

    try:

        predicted_class, confidence = predict_mri(
            image_path
        )

        print("\n" + "=" * 45)

        print("IMAGE:", Path(image_path).name)

        print("PREDICTED CLASS:", predicted_class.upper())

        print(
            f"HIGHEST PROBABILITY: {confidence:.2f}%"
        )

        print("=" * 45)

    except Exception as e:

        print("Error processing image:", e)

    choice = input(
        "\nDo you want to test another MRI? (y/n): "
    ).strip().lower()

    if choice != "y":

        print("\nTesting completed!")
        break