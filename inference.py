import torch

from PIL import Image

from torchvision import transforms



model = torch.load(
    "model.pth",
    weights_only=False
)

model.eval()



transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])



image = Image.open(
    r"C:\Users\HP PC\OneDrive\Desktop\Deep_Learning_Project\test.jpg"
)



image = transform(image)


image = image.unsqueeze(0)

output = model(image)


prediction = torch.argmax(
    output,
    dim=1
)


classes = [
    "car",
    "cat"
]


print(
    "Prediction:",
    classes[prediction]
)