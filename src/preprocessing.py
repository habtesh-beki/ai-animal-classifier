"""Image transforms and upload validation."""
import io

from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms as T

import config

normalize = T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)

train_transform = T.Compose([
    T.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.5, 1.0), antialias=True),
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
    T.ToTensor(),
    normalize,
])

# Deterministic: used for validation, testing and the app.
eval_transform = T.Compose([
    T.Resize(config.STORE_SHORT_SIDE, antialias=True),
    T.CenterCrop(config.IMAGE_SIZE),
    T.ToTensor(),
    normalize,
])

# What the model sees, without normalisation (for drawing Grad-CAM overlays).
view_transform = T.Compose([
    T.Resize(config.STORE_SHORT_SIDE, antialias=True),
    T.CenterCrop(config.IMAGE_SIZE),
])


class InvalidImage(ValueError):
    """Raised with a message that is safe to show to the user."""


def load_upload(data: bytes, name: str = "image") -> Image.Image:
    """Validate uploaded bytes and return an upright RGB image."""
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise InvalidImage(f"{name}: file is larger than {config.MAX_UPLOAD_MB} MB.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            if probe.format not in {"JPEG", "PNG", "WEBP", "BMP"}:
                raise InvalidImage(f"{name}: unsupported format {probe.format}.")
            probe.verify()
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)            # respect phone camera rotation
        if img.mode in ("RGBA", "LA", "P"):           # flatten transparency onto white
            img = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
        img = img.convert("RGB")
    except InvalidImage:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            Image.DecompressionBombError) as e:
        raise InvalidImage(f"{name}: not a readable image (corrupted or unsupported).") from e
    if min(img.size) < config.MIN_UPLOAD_SIDE:
        raise InvalidImage(f"{name}: too small ({img.width}×{img.height}); "
                           f"each side needs at least {config.MIN_UPLOAD_SIDE} px.")
    return img
