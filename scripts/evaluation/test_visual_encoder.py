"""Smoke test for the SigLIP 2 NaFlex visual encoder."""
from pathlib import Path
import time

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

MODEL_ID = "google/siglip2-base-patch16-naflex"

IMAGE_PATH = Path(
    "data/visual_pages/pilot/"
    "doc_85571360fab2c1a9/page_0054.jpg"
)

QUERY = "What was Cisco's total revenue for fiscal year 2025?"


def main() -> None:
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    # Keep CPU usage conservative during this initial test.
    torch.set_num_threads(2)

    print("Device: CPU")
    print("Model:", MODEL_ID)
    print("Loading processor and model...")

    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(
        MODEL_ID,
        attn_implementation="sdpa",
    ).eval()

    print(f"Model loaded in {time.perf_counter() - started:.1f}s")

    with Image.open(IMAGE_PATH) as source:
        image = source.convert("RGB")

        # Process image and text together so SigLIP 2 returns
    # aligned image-text embeddings from the contrastive model.
    inputs = processor(
        text=[QUERY],
        images=[image],
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    )

    with torch.inference_mode():
        outputs = model(**inputs)

        image_features = outputs.image_embeds
        text_features = outputs.text_embeds

        if image_features is None or text_features is None:
            raise RuntimeError(
                "SigLIP 2 did not return image-text embeddings."
            )

        image_features = torch.nn.functional.normalize(
            image_features.float(), p=2, dim=-1
        )
        text_features = torch.nn.functional.normalize(
            text_features.float(), p=2, dim=-1
        )

        cosine_similarity = (
            image_features @ text_features.T
        ).item()

    print("Image embedding shape:", tuple(image_features.shape))
    print("Text embedding shape:", tuple(text_features.shape))
    print(f"Cosine similarity: {cosine_similarity:.4f}")
    print(f"Model similarity logit: {outputs.logits_per_image.item():.4f}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
