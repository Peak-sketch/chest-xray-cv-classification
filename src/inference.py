import torch
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

import seaborn as sns
import matplotlib.pyplot as plt

test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

test_dataset = ImageFolder("data/raw/test", transform=test_transforms)

test_loader = DataLoader(test_dataset, batch_size=64, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available else "cpu")

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

model.fc = torch.nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load("models/best_model.pth"))
model.to(device)

def eval_model(model, loader):
    model.eval()
    model.to(device)

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            _, predicted = outputs.where()

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred)

    return cm, report


cm, report = eval_model(model, test_loader)

print(report)

sns.heatmap(cm, annot=True, fmt="g", cmap="Blues", cbar=False, xticklabels=test_dataset.classes, yticklabels=test_dataset.classes)
plt.xlabel("Predicted")
plt.ylabel("True")

plt.show()