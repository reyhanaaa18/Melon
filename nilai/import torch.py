import torch
from torchvision import models, transforms
from PIL import Image

# Memuat model pretrained ResNet
model = models.resnet50(pretrained=True)
model.eval()

# Preprocessing untuk gambar yang sesuai dengan model pretrained
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Memuat gambar
img_path = 'inthanon2.jpg'
img = Image.open(img_path)

# Melakukan preprocessing pada gambar
img_tensor = preprocess(img).unsqueeze(0)

# Memastikan tensor di GPU jika tersedia
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
img_tensor = img_tensor.to(device)

# Evaluasi model
with torch.no_grad():
    output = model(img_tensor)

# Mendapatkan prediksi label teratas
_, predicted_idx = torch.max(output, 1)
print(f"Predicted class index: {predicted_idx.item()}")

