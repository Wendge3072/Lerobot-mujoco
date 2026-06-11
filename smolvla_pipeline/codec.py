import base64
from io import BytesIO

import numpy as np
import torch
from PIL import Image


def encode_image(image: np.ndarray, size: tuple[int, int] = (256, 256), quality: int = 85) -> str:
    img = Image.fromarray(image.astype(np.uint8)).convert("RGB").resize(size)
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decode_image_tensor(encoded: str, device: str | torch.device) -> torch.Tensor:
    raw = base64.b64decode(encoded.encode("ascii"))
    img = Image.open(BytesIO(raw)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device=device)
