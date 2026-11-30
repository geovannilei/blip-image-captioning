"""Image captioning and visual question answering with Salesforce BLIP."""

from functools import lru_cache

import torch
from PIL import Image
from transformers import (
    BlipForConditionalGeneration,
    BlipForQuestionAnswering,
    BlipProcessor,
)

CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
VQA_MODEL = "Salesforce/blip-vqa-base"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=None)
def _load_caption_model():
    processor = BlipProcessor.from_pretrained(CAPTION_MODEL)
    model = BlipForConditionalGeneration.from_pretrained(CAPTION_MODEL).to(DEVICE)
    model.eval()
    return processor, model


@lru_cache(maxsize=None)
def _load_vqa_model():
    processor = BlipProcessor.from_pretrained(VQA_MODEL)
    model = BlipForQuestionAnswering.from_pretrained(VQA_MODEL).to(DEVICE)
    model.eval()
    return processor, model


def _to_rgb(image):
    """Accept a file path or a PIL image and return an RGB PIL image."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    return image.convert("RGB")


@torch.no_grad()
def caption(image, prompt=None, max_new_tokens=30):
    """Generate a caption for an image.

    `prompt` optionally starts the caption (e.g. "a photography of"),
    which BLIP then completes.
    """
    processor, model = _load_caption_model()
    image = _to_rgb(image)
    if prompt:
        inputs = processor(image, prompt, return_tensors="pt").to(DEVICE)
    else:
        inputs = processor(image, return_tensors="pt").to(DEVICE)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return processor.decode(output[0], skip_special_tokens=True)


@torch.no_grad()
def answer(image, question, max_new_tokens=20):
    """Answer a natural-language question about an image."""
    processor, model = _load_vqa_model()
    image = _to_rgb(image)
    inputs = processor(image, question, return_tensors="pt").to(DEVICE)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return processor.decode(output[0], skip_special_tokens=True)
