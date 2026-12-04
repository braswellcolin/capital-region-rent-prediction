"""Extract frozen CLIP features and room/condition scores from local JPEGs."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageOps
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
FILES = {
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "onnx/vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    "onnx/text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
}
ROOMS = ["kitchen", "bathroom", "living room", "bedroom", "house exterior", "yard",
         "garage", "basement", "floor plan"]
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
    return np.array([result + [49407]], dtype=np.int64)


def unit(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-9)


def pixels(path):
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        crop = ImageOps.fit(rgb, (224, 224), method=Image.Resampling.BICUBIC)
        values = np.asarray(crop, dtype=np.float32) / 255
    means = [.48145466, .4578275, .40821073]
    std = [.26862954, .26130258, .27577711]
    return ((values - means) / std).transpose(2, 0, 1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(weights(args.cache, "tokenizer.json").read_text(encoding="utf-8"))["model"]
    tokenizer = cfg["vocab"], {tuple(pair.split()):i for i,pair in enumerate(cfg["merges"])}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    def session(name):
        return ort.InferenceSession(str(weights(args.cache, "onnx/"+name+"_model_quantized.onnx")),
                                    options, providers=["CPUExecutionProvider"])
    language, visual = session("text"), session("vision")
    prompts = ["a real estate photo of a " + room for room in ROOMS]
    prompts += [prompt for pair in PAIRS for prompt in pair]
    text = unit(np.vstack([language.run(None, {"input_ids":tokens(p,tokenizer)})[0] for p in prompts]))
    files = sorted((args.project/"prop_photos").glob("*.jpg"))
    ids = np.array([p.stem.split("_")[0] for p in files])
    homes = pd.read_csv(args.data/"properties.csv")["Property ID"].to_numpy(dtype=str)
    if set(homes) != set(ids):
        raise ValueError("Photo IDs must match properties.csv.")
    batches = []
    for i in range(0,len(files),8):
        batch = np.stack([pixels(p) for p in files[i:i+8]])
        batches.append(unit(visual.run(None, {"pixel_values":batch})[0]))
        if i % 240 == 0:
            print(f"CLIP photos: {i}/{len(files)}", flush=True)
    embeddings = np.vstack(batches)
    similarity = embeddings @ text.T
    room_weights = softmax(100 * similarity[:, :len(ROOMS)], axis=1)
    quality = similarity[:, len(ROOMS)::2] - similarity[:, len(ROOMS)+1::2]
    features, averages = [], []
    for home in homes:
        use = ids == home
        room, condition = room_weights[use], quality[use]
        # One pseudo-observation at the listing mean softens estimates for rooms rarely shown.
        means = condition.mean(axis=0)
        by_room = ((room[:, :6] * condition[:, :6]).sum(axis=0) + means[:6]) / (1 + room[:, :6].sum(axis=0))
        features.append(np.r_[means, by_room, room.mean(axis=0)])
        averages.append(embeddings[use].mean(axis=0))
    names = ["contrast: " + a + " vs " + b for a,b in PAIRS]
    names += ["room-weighted " + r + " contrast" for r in ROOMS[:6]] + ["fraction " + r for r in ROOMS]
    np.savez_compressed(args.data/"clip.npz", ids=homes, semantic=features, clip_mean=averages, names=names)
    print(f"Saved {len(homes)} property summaries.", flush=True)


if __name__ == "__main__":
    main()
