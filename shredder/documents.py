"""Generate realistic-looking sample documents to shred.

Each document is printed on its own paper tint (white, cream, light blue),
the way a real stack of mixed papers looks. The text is fictional.
"""
from __future__ import annotations

import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAGE_SIZE = (800, 1000)  # width, height in pixels

SAMPLE_DOCS = [
    {
        "paper": (250, 250, 248),
        "accent": (30, 60, 140),
        "title": "OFFER LETTER",
        "org": "Nimbus Robotics Pvt. Ltd.",
        "body": (
            "Dear Candidate, we are pleased to offer you the position of Software "
            "Engineer in our Bengaluru office. Your annual compensation will be "
            "eighteen lakh rupees, including a joining bonus. Your first day will be "
            "the third of February. Please sign and return this letter within seven "
            "days. We look forward to building intelligent machines together. "
            "This letter is confidential and must not be shared with anyone outside "
            "the hiring team. Welcome aboard, and congratulations on your selection."
        ),
    },
    {
        "paper": (246, 239, 218),
        "accent": (150, 70, 20),
        "title": "BANK STATEMENT",
        "org": "Sunrise Cooperative Bank",
        "body": (
            "Account summary for the month of November. Opening balance carried "
            "forward from the previous month. Salary credited on the first working "
            "day. Rent paid by standing instruction on the fifth. Electricity bill "
            "paid online on the twelfth. Grocery purchases at the local market on "
            "several dates. Closing balance shown at the bottom of this statement. "
            "If you notice any transaction you do not recognise, contact your branch "
            "immediately. Never share your card number or one time password."
        ),
    },
    {
        "paper": (229, 238, 248),
        "accent": (95, 40, 125),
        "title": "MEDICAL REPORT",
        "org": "Greenleaf Diagnostics",
        "body": (
            "Patient visited the clinic for a routine annual checkup. Blood pressure "
            "and heart rate were within the normal range. The doctor recommended "
            "regular exercise, eight hours of sleep and drinking more water. A follow "
            "up visit is suggested after six months. All test samples were processed "
            "in our certified laboratory. Results are valid only with the signature "
            "of the consulting physician. Please carry this report on your next "
            "visit along with any previous prescriptions."
        ),
    },
]


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = ["DejaVuSans-Bold.ttf", "Arial Bold.ttf"] if bold else ["DejaVuSans.ttf", "Arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def make_document(spec: dict, seed: int = 0) -> Image.Image:
    """Render one document page as an RGB image."""
    rng = np.random.default_rng(seed)
    w, h = PAGE_SIZE
    page = Image.new("RGB", (w, h), spec["paper"])
    d = ImageDraw.Draw(page)

    # Letterhead band and title
    d.rectangle([0, 0, w, 90], fill=spec["accent"])
    d.text((40, 22), spec["org"], fill=(255, 255, 255), font=_font(34, bold=True))
    d.text((40, 130), spec["title"], fill=spec["accent"], font=_font(40, bold=True))
    d.line([40, 190, w - 40, 190], fill=spec["accent"], width=3)

    # Body paragraphs
    body_font = _font(24)
    y = 220
    for line in textwrap.wrap(spec["body"], width=52):
        d.text((40, y), line, fill=(25, 25, 25), font=body_font)
        y += 38

    # A small table so some strips carry lines and numbers
    y += 30
    rows = [("Item", "Ref", "Amount"), ("A-101", "2026/11", "12,450"),
            ("B-207", "2026/11", "3,980"), ("C-330", "2026/12", "27,115")]
    col_x = [40, 330, 580]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            d.text((col_x[c] + 10, y + 8), cell, fill=(25, 25, 25),
                   font=_font(24, bold=(r == 0)))
        d.line([40, y, w - 40, y], fill=(90, 90, 90), width=2)
        y += 46
    d.line([40, y, w - 40, y], fill=(90, 90, 90), width=2)

    # Signature-like scribble at the bottom
    xs = np.linspace(470, 740, 60)
    ys = h - 120 + 18 * np.sin(xs / 11.0) + rng.normal(0, 2, xs.size)
    d.line(list(zip(xs.tolist(), ys.tolist())), fill=(20, 30, 90), width=3)
    d.text((470, h - 80), "Authorised Signatory", fill=(60, 60, 60), font=_font(20))

    # Light paper grain so strips are not perfectly clean
    arr = np.asarray(page).astype(np.int16)
    arr += rng.normal(0, 2.0, arr.shape).astype(np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_samples(count: int = 3, seed: int = 0) -> list[Image.Image]:
    if not 1 <= count <= len(SAMPLE_DOCS):
        raise ValueError(f"count must be between 1 and {len(SAMPLE_DOCS)}")
    return [make_document(SAMPLE_DOCS[i], seed=seed + i) for i in range(count)]
