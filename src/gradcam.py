"""Grad-CAM: which regions pushed the model towards a class.

Each channel of the last convolutional feature map is weighted by the average gradient of the
class score with respect to that channel; the positive part of the weighted sum is the heatmap.
"""
import cv2
import numpy as np
import torch
from PIL import Image

from src.preprocessing import eval_transform, view_transform


def grad_cam(model, image: Image.Image, class_index: int) -> np.ndarray:
    """Return a heatmap in [0, 1] matching the model's 224×224 view of the image."""
    model.eval()
    x = eval_transform(image).unsqueeze(0).requires_grad_(True)
    with torch.enable_grad():
        features = model.features(x)
        logits = model.head(model.norm(model.pool(features)).flatten(1))
        gradients = torch.autograd.grad(logits[0, class_index], features)[0]
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * features).sum(1))[0].detach().numpy()
    cam = cv2.resize(cam, (x.shape[3], x.shape[2]), interpolation=cv2.INTER_CUBIC)
    cam = np.clip(cam, 0, None)
    return cam / cam.max() if cam.max() > 0 else cam


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.45):
    """Return (model view, coloured heatmap, blend) as RGB arrays."""
    view = np.asarray(view_transform(image))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blend = cv2.addWeighted(view, 1 - alpha, heat, alpha, 0)
    return view, heat, blend
