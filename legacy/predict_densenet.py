from torchvision import transforms, models
from torchvision.models import DenseNet121_Weights
import torch
import torch.nn as nn
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
weights = DenseNet121_Weights.IMAGENET1K_V1
model = models.densenet121(weights=weights)
num_features = model.classifier.in_features
model.classifier = nn.Linear(num_features, 2)
model.load_state_dict(torch.load("densenet_pneumonia_best.pth", map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def predict_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0]

    prob_normal = probs[0].item() * 100
    prob_pneumonia = probs[1].item() * 100
    predicted_class = "PNEUMONIA" if prob_pneumonia > prob_normal else "NORMAL"

    print(f"\n🩻 Predicted Class: {predicted_class}")
    print(f"🧍 NORMAL Probability: {prob_normal:.2f}%")
    print(f"🔥 PNEUMONIA Probability: {prob_pneumonia:.2f}%")

    return predicted_class, prob_normal, prob_pneumonia

if __name__ == "__main__":
    image_path = "test/PNEUMONIA/person8_virus_27.jpeg"
    predict_image(image_path)