"""Extract frozen CLIP features and room/condition scores from local JPEGs."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
# Pin the pretrained checkpoint and checksums so runs use the same model files.
URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
FILES = {
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "onnx/vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    "onnx/text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
}
# These fixed room descriptions are scored for every photo, including interior-only datasets.
ROOMS = ["kitchen", "bathroom", "living room", "bedroom", "house exterior", "yard",
         "garage", "basement", "floor plan"]
# Subtract each opposing description's similarity to form an appearance score.
PAIRS = [
    ("a newly renovated kitchen with modern cabinets", "an old kitchen with dated cabinets"),
    ("a newly renovated modern bathroom", "an old bathroom with dated fixtures"),
    ("a bright spacious living room", "a small dark living room"),
    ("an elegant modern bedroom", "a worn dated bedroom"),
    ("a large well maintained house exterior", "a small weathered house exterior"),
    ("a spacious landscaped yard", "a small bare yard"),
    ("a luxury house interior with high end finishes", "a worn house interior with inexpensive finishes"),
    ("an interior with hardwood floors", "an interior with worn carpeting"),
    ("a professionally renovated home", "a home in need of repair"),
]


def weights(cache, name):
    # Use the supplied weights when present; otherwise download the same pinned checkpoint.
    path = cache / Path(name).name
    if not path.exists():
        with urlopen(URL + name, timeout=120) as response:
            contents = response.read()
        if hashlib.sha256(contents).hexdigest() != FILES[name]:
            raise ValueError(f"Download checksum mismatch for {name}")
        path.write_bytes(contents)
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"Unexpected model file {path}")
    return path


def tokens(sentence, tokenizer):
    # The fixed prompts below contain only lowercase ASCII words and spaces.
    # Apply the CLIP vocabulary's byte-pair merges within each word.
    result = [49406]
    vocab, ranks = tokenizer
    for word in sentence.split():
        pieces = list(word[:-1]) + [word[-1] + "</w>"]
        while len(pieces) > 1:
            pairs = list(zip(pieces, pieces[1:]))
            chosen = min(pairs, key=lambda pair: ranks.get(pair, float("inf")))
            if chosen not in ranks:
                break
            merged = []
            i = 0
            while i < len(pieces):
                if tuple(pieces[i:i+2]) == chosen:
                    merged.append("".join(chosen))
                    i += 2
                else:
                    merged.append(pieces[i])
                    i += 1
            pieces = merged
        result.extend(vocab[piece] for piece in pieces)
    # Surround text tokens with CLIP's required start and end tokens.
    return np.array([result + [49407]], dtype=np.int64)


def unit(matrix):
    # Normalize vector length so dot products measure cosine similarity; protect against division by zero.
    return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-9)


def pixels(path):
    # Convert each photo to RGB and crop it to the encoder's required 224 by 224 input.
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        crop = ImageOps.fit(rgb, (224, 224), method=Image.Resampling.BICUBIC)
        values = np.asarray(crop, dtype=np.float32) / 255
    # Apply CLIP's pretrained channel scaling, then arrange pixels as channels, height and width.
    means = [.48145466, .4578275, .40821073]
    std = [.26862954, .26130258, .27577711]
    return ((values - means) / std).transpose(2, 0, 1).astype(np.float32)

