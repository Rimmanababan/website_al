import os

UPLOAD_FOLDER = "static/uploads" 

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
from flask import Flask, render_template, request
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# =====================
# MODEL (SESUAI NOTEBOOK )
# =====================
class Net(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pooling = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()

        self.linear = nn.Linear((128*16*16), 128)
        self.dropout = nn.Dropout(0.5)
        self.output = nn.Linear(128, 3)  

    def forward(self, x):
        x = self.relu(self.pooling(self.conv1(x)))
        x = self.relu(self.pooling(self.conv2(x)))
        x = self.relu(self.pooling(self.conv3(x)))

        x = self.flatten(x)
        x = self.relu(self.linear(x))
        x = self.dropout(x)
        x = self.output(x)
        return x

# =====================
# LOAD MODEL
# =====================
model = Net()
state_dict = torch.load("model.pth", map_location=torch.device('cpu'))
print(state_dict.keys())  # DEBUG

model.load_state_dict(state_dict)
# =====================
# TRANSFORM GAMBAR
# =====================
transform = transforms.Compose([
    transforms.Resize((128, 128)), 
    transforms.ToTensor()
])

# =====================
# NAMA KELAS
# =====================
classes = ["cat", "dog", "wild"]  

# =====================
# FUNCTION PREDIKSI
# =====================
def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)

    return classes[predicted.item()]

# =====================
# ROUTES
# =====================
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    image_path = None

    if request.method == "POST":
        file = request.files["file"]
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)

            prediction = predict_image(filepath)
            image_path = filepath

    return render_template("index.html", prediction=prediction, image_path=image_path)

# =====================
# RUN APP
# =====================
if __name__ == "__main__":
    app.run(debug=True)