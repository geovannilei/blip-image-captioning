"""Find and download the images on a webpage, using BeautifulSoup.

Only the standard library is used for HTTP (urllib), plus BeautifulSoup with
Python's built-in "html.parser".
"""

from dataclasses import dataclass
from io import BytesIO
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup
from PIL import Image

USER_AGENT = "Mozilla/5.0 (compatible; blip-image-captioning-demo)"
TIMEOUT = 15                       # seconds per request
MAX_PAGE_BYTES = 5 * 1024 * 1024   # 5 MB of HTML
MAX_IMAGE_BYTES = 15 * 1024 * 1024 # 15 MB per image
MIN_SIDE = 64                      # skip icons, spacers and tracking pixels
SKIP_EXTENSIONS = {".svg", ".ico"} # formats PIL can't open (or not worth captioning)

# Attributes that lazy-loading scripts use instead of "src".
LAZY_ATTRS = ("data-src", "data-lazy-src", "data-original", "data-url")


@dataclass
class WebImage:
    url: str
    alt: str
    image: Image.Image


def _check_url(url):
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"Only http(s) URLs are supported: {url}")


def _fetch(url, limit):
    _check_url(url)
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=TIMEOUT) as response:
        data = response.read(limit + 1)
        final_url = response.geturl()
        content_type = response.headers.get("Content-Type", "")
    if len(data) > limit:
        raise ValueError(f"Response larger than {limit // (1024 * 1024)} MB: {url}")
    return data, final_url, content_type


def _largest_from_srcset(srcset):
    """Pick the last (normally the largest) candidate from a srcset attribute."""
    candidates = [part.strip().split()[0] for part in srcset.split(",") if part.strip()]
    return candidates[-1] if candidates else None


def find_image_urls(html, base_url):
    """Return [(absolute_url, alt_text)] for the images in an HTML document."""
    soup = BeautifulSoup(html, "html.parser")
    found = {}

    def add(src, alt=""):
        if not src or src.startswith("data:"):
            return
        url = urljoin(base_url, src.strip())
        path = urlparse(url).path.lower()
        if any(path.endswith(ext) for ext in SKIP_EXTENSIONS):
            return
        if urlparse(url).scheme in ("http", "https") and url not in found:
            found[url] = alt.strip()

    # The page's share image is usually its most representative picture.
    for prop in ("og:image", "twitter:image"):
        tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
        if tag and tag.get("content"):
            add(tag["content"], "")

    for img in soup.find_all("img"):
        src = next((img.get(a) for a in LAZY_ATTRS if img.get(a)), None)
        if not src and img.get("srcset"):
            src = _largest_from_srcset(img["srcset"])
        add(src or img.get("src"), img.get("alt", ""))

    # <picture><source srcset=...> without a usable <img src>
    for source in soup.select("picture source[srcset]"):
        add(_largest_from_srcset(source["srcset"]))

    return list(found.items())


def _fingerprint(image):
    """Average hash: the same picture at different sizes gets the same value."""
    small = image.convert("L").resize((8, 8), Image.Resampling.BILINEAR)
    pixels = list(small.getdata())
    mean = sum(pixels) / len(pixels)
    return sum(1 << i for i, p in enumerate(pixels) if p > mean)


def scrape_images(page_url, max_images=10):
    """Download up to `max_images` usable images from a webpage.

    Returns (images, skipped) where `images` is a list of WebImage and
    `skipped` lists (url, reason) for images that couldn't be used.
    """
    html, final_url, content_type = _fetch(page_url, MAX_PAGE_BYTES)
    if "html" not in content_type.lower():
        raise ValueError(f"Not an HTML page (Content-Type: {content_type or 'unknown'})")

    images, skipped, seen = [], [], set()
    for url, alt in find_image_urls(html, final_url):
        if len(images) >= max_images:
            break
        try:
            data, _, _ = _fetch(url, MAX_IMAGE_BYTES)
            image = Image.open(BytesIO(data))
            image.load()
        except Exception as exc:  # network errors, unsupported formats, ...
            skipped.append((url, str(exc) or type(exc).__name__))
            continue
        if min(image.size) < MIN_SIDE:
            skipped.append((url, f"too small ({image.width}x{image.height})"))
            continue
        image = image.convert("RGB")
        fingerprint = _fingerprint(image)
        if fingerprint in seen:
            skipped.append((url, "duplicate of an earlier image"))
            continue
        seen.add(fingerprint)
        images.append(WebImage(url=url, alt=alt, image=image))
    return images, skipped
