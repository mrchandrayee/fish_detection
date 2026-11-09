"""Optional EfficientNet-B0 crop classifier."""
from pathlib import Path
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image


class KoiClassifier:
    def __init__(self, weights_path, class_names, device="auto"):
        self.device = self._device(device)
        self.classes = [x.strip() for x in class_names if x.strip()]
        if not self.classes:
            raise ValueError("Classifier class list is empty.")
        self.model = models.efficientnet_b0(weights=None)
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, len(self.classes))

        checkpoint = torch.load(weights_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
            saved_classes = checkpoint.get("classes")
            if saved_classes and len(saved_classes) == len(self.classes):
                self.classes = list(saved_classes)
        else:
            state = checkpoint
        # Support checkpoints saved from DataParallel.
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    @staticmethod
    def _device(device):
        if device != "auto":
            return torch.device(device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @torch.inference_mode()
    def predict(self, bgr_crop):
        if bgr_crop is None or bgr_crop.size == 0:
            return None, 0.0
        import cv2
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        tensor = self.preprocess(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(tensor), dim=1)[0]
        score, idx = torch.max(probs, dim=0)
        return self.classes[int(idx)], float(score)
