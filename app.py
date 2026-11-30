"""Gradio web demo for BLIP image captioning and visual question answering.

Two tabs:
  * Image   - upload an image, get a caption and ask a question about it
  * Webpage - enter a URL; every image on the page is found with BeautifulSoup
              and captioned, next to the page's own alt text

Run with `docker compose up`, or locally with `python app.py`.
"""

import os
from pathlib import Path

import gradio as gr

import blip
import webpage

EXAMPLES_DIR = Path(__file__).parent / "examples"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def run(image, question):
    if image is None:
        raise gr.Error("Please upload an image first.")
    caption = blip.caption(image)
    reply = blip.answer(image, question) if question and question.strip() else ""
    return caption, reply


def run_webpage(url, question, max_images, progress=gr.Progress()):
    url = (url or "").strip()
    if not url:
        raise gr.Error("Please enter a webpage URL.")
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url

    progress(0, desc="Reading the webpage")
    try:
        images, skipped = webpage.scrape_images(url, max_images=int(max_images))
    except Exception as exc:
        raise gr.Error(f"Could not read {url}: {exc}")
    if not images:
        raise gr.Error("No usable images found on that page.")

    question = (question or "").strip()
    gallery, rows = [], []
    for img in progress.tqdm(images, desc="Captioning images"):
        caption = blip.caption(img.image)
        gallery.append((img.image, caption))
        cells = [f"[image]({img.url})", img.alt or "_(none)_", caption]
        if question:
            cells.append(blip.answer(img.image, question))
        cells = [c.replace("|", "\\|").replace("\n", " ") for c in cells]
        rows.append("| " + " | ".join(cells) + " |")

    header = "| Image | Page's alt text | BLIP caption |" + (f" {question} |" if question else "")
    divider = "|---|---|---|" + ("---|" if question else "")
    table = "\n".join([header, divider, *rows])
    if skipped:
        table += f"\n\n_Skipped {len(skipped)} image(s): too small, unsupported format or failed to download._"
    return gallery, table


def example_rows():
    if not EXAMPLES_DIR.is_dir():
        return None
    images = sorted(p for p in EXAMPLES_DIR.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    return [[str(p), "What is in the picture?"] for p in images] or None


with gr.Blocks(title="BLIP Image Captioning & VQA") as demo:
    gr.Markdown(
        "# BLIP Image Captioning & Visual Question Answering\n"
        "Caption images and ask questions about them. "
        "Powered by [Salesforce BLIP](https://huggingface.co/Salesforce/blip-image-captioning-base)."
    )

    with gr.Tab("Image"):
        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="pil", label="Image")
                question_in = gr.Textbox(label="Question (optional)", placeholder="What color is the car?")
                submit = gr.Button("Run", variant="primary")
            with gr.Column():
                caption_out = gr.Textbox(label="Caption")
                answer_out = gr.Textbox(label="Answer")

        examples = example_rows()
        if examples:
            gr.Examples(examples=examples, inputs=[image_in, question_in])

        submit.click(run, inputs=[image_in, question_in], outputs=[caption_out, answer_out])
        question_in.submit(run, inputs=[image_in, question_in], outputs=[caption_out, answer_out])

    with gr.Tab("Webpage"):
        gr.Markdown(
            "Enter a URL: the page's images are found with BeautifulSoup and captioned. "
            "Comparing captions with the page's alt text is a quick accessibility check."
        )
        with gr.Row():
            url_in = gr.Textbox(label="Webpage URL", placeholder="https://example.com/article", scale=3)
            max_in = gr.Slider(1, 30, value=10, step=1, label="Max images", scale=1)
        web_question_in = gr.Textbox(label="Question for every image (optional)")
        web_submit = gr.Button("Caption page images", variant="primary")
        gallery_out = gr.Gallery(label="Images", columns=4, height="auto")
        table_out = gr.Markdown()

        web_inputs = [url_in, web_question_in, max_in]
        web_submit.click(run_webpage, inputs=web_inputs, outputs=[gallery_out, table_out])
        url_in.submit(run_webpage, inputs=web_inputs, outputs=[gallery_out, table_out])


if __name__ == "__main__":
    in_docker = bool(os.environ.get("IN_DOCKER"))
    if in_docker:
        print("Open http://localhost:7860 in your browser.")
    # A container has no browser to open; locally, open the demo automatically.
    demo.launch(inbrowser=not in_docker)
