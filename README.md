# BLIP Image Captioning & Visual Question Answering

Generate captions for images and ask questions about them in plain English, using
Salesforce's [BLIP](https://arxiv.org/abs/2201.12086) vision-language models from
Hugging Face. Comes with a web UI (Gradio) and a command-line tool.

![Web demo: a photo of a yellow car is captioned, and the question "What color is the car?" is answered "yellow"](docs/demo.png)

<!-- If you deploy to Hugging Face Spaces, link it here:
**[▶ Try the live demo](https://huggingface.co/spaces/<your-username>/blip-captioning)**
-->

## Features

- **Image captioning**: describe any image in one sentence
- **Visual question answering (VQA)**: "What color is the car?" → "blue"
- **Conditional captioning**: start the caption with a prefix and let BLIP finish it
- **Webpage mode**: give it a URL and it finds every image on the page with
  BeautifulSoup and captions them, next to the page's own alt text
  (a quick accessibility check for missing or poor alt text)
- Runs on CPU or GPU (CUDA is used automatically when available)
- Models are loaded once and reused across requests

## Example results

<!-- Generated with: python cli.py examples/<image> --prompt "a photography of" -q "<question>" -->
| Image | Caption | Question | Answer |
|---|---|---|---|
| <img src="examples/broadway.jpg" width="200"> | a photography of a man standing in front of a neon sign that says ' dear way ' | What does the sign say? | broadway |
| <img src="examples/yellow-car.jpg" width="200"> | a photography of a lamb and a lamb car parked in front of a flower shop | What color is the car? | yellow |

BLIP describes scenes well but has clear limits: it isn't an OCR model, so the
caption misreads the sign's lettering (asking about the sign directly gets it
right), and brand names get mangled ("Lamborghini" becomes "lamb").

## Quick start (Docker)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine with Compose).

```bash
git clone https://github.com/geovannilei/blip-image-captioning.git
cd blip-image-captioning
docker compose up --build
```

Open http://localhost:7860. In the **Image** tab, upload an image and optionally
type a question. In the **Webpage** tab, enter a URL to caption every image on
that page.

The BLIP models (~1 GB each) download on first start and are kept in a Docker
volume, so later starts are fast. Images you put in `examples/` show up in the
demo without rebuilding. Stop with `Ctrl+C`, or run in the background with
`docker compose up -d` and stop with `docker compose down`.

The command-line tool runs in the same container:

```bash
docker compose run --rm blip python cli.py                        # images in examples/
docker compose run --rm blip python cli.py https://example.com -n 5
```

## Running without Docker

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py    # opens http://127.0.0.1:7860 in your browser
```

### Command line

```bash
python cli.py                                   # caption every image in examples/
python cli.py path/to/folder                    # every image in another folder
python cli.py examples/photo.jpg -q "What color is the car?" -q "Is it indoors?"
python cli.py examples/photo.jpg --prompt "a photography of"
python cli.py https://example.com/article       # every image on a webpage
python cli.py https://example.com/article -n 5  # at most 5 images
python cli.py --markdown > results.md           # results table for this README
```

For a URL, the page is downloaded and parsed with BeautifulSoup. Images come
from `<img>` tags (including `srcset` and lazy-loading `data-src` attributes),
`<picture>` sources, and the page's `og:image` share image. SVGs, icons and
images smaller than 64 px are skipped. Some sites block automated requests or
load their images with JavaScript; those images won't be found.

Each image gets a caption plus answers to your `-q` questions
(default: "What is in the picture?").

### As a library

```python
import blip

print(blip.caption("examples/photo.jpg"))
print(blip.answer("examples/photo.jpg", "How many people are there?"))
```

## How it works

BLIP (Bootstrapping Language-Image Pre-training) pairs a Vision Transformer image
encoder with a text decoder. This project uses two fine-tuned checkpoints:

| Task | Model | Class |
|------|-------|-------|
| Captioning | [`Salesforce/blip-image-captioning-base`](https://huggingface.co/Salesforce/blip-image-captioning-base) | `BlipForConditionalGeneration` |
| VQA | [`Salesforce/blip-vqa-base`](https://huggingface.co/Salesforce/blip-vqa-base) | `BlipForQuestionAnswering` |

The image is resized and normalized by `BlipProcessor`, encoded by the vision
model, and the decoder generates text token by token. For VQA, the question is
encoded alongside the image so the generated text is conditioned on both.

## Project structure

```
├── app.py            # Gradio web demo
├── blip.py           # caption() and answer() functions
├── cli.py            # command-line interface
├── webpage.py        # finds and downloads a webpage's images (BeautifulSoup)
├── examples/         # sample images shown in the web demo
├── Dockerfile        # CPU-only image that runs the web demo
├── compose.yaml      # port 7860, model cache volume, examples mount
└── requirements.txt
```

## Credits

- [BLIP paper](https://arxiv.org/abs/2201.12086): Li et al., Salesforce Research, 2022
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Gradio](https://www.gradio.app/)

## License

MIT. See [LICENSE](LICENSE). The BLIP model weights are released by Salesforce
under the BSD-3-Clause license.
