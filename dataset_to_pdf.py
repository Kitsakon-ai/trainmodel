"""
Normalise every image in dataset/ to the guttifer reference size, then export
one PDF per class plus a combined PDF of all classes.

Outputs:
    dataset_same_size/<class>/*.png   resized copies (491x368)
    dataset_png_pages/<class>/*.png   the PDF pages as standalone images
    dataset_pdf/<class>.pdf           one page per image, filename caption
    dataset_pdf/dataset_all.pdf       all classes, in class order
"""

import os

from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None

SRC = "dataset"
RESIZED_DIR = "dataset_same_size"
PAGES_DIR = "dataset_png_pages"
PDF_DIR = "dataset_pdf"
REF_CLASS = "guttifer"          # every class is resized to match this one
CAPTION_H = 26                  # strip under each image holding the filename
PDF_DPI = 150

IMG_EXT = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


def classes():
    return sorted(d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d)))


def images_in(cls):
    d = os.path.join(SRC, cls)
    return sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))


def reference_size():
    """Size of the guttifer images -- the target every class is resized to."""
    first = images_in(REF_CLASS)[0]
    with Image.open(os.path.join(SRC, REF_CLASS, first)) as im:
        return im.size


def caption_font():
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, 14)
        except OSError:
            continue
    return ImageFont.load_default()


FONT = caption_font()


def page_from(img, label, size):
    """White page: the image on top, its filename printed underneath."""
    w, h = size
    page = Image.new("RGB", (w, h + CAPTION_H), "white")
    page.paste(img, (0, 0))
    draw = ImageDraw.Draw(page)
    text = label
    while draw.textlength(text, font=FONT) > w - 8 and len(text) > 4:
        text = text[:-5] + "..."
    draw.text((4, h + 5), text, fill="black", font=FONT)
    return page


def main():
    target = reference_size()
    print(f"reference class : {REF_CLASS}")
    print(f"target size     : {target[0]} x {target[1]}")

    os.makedirs(PDF_DIR, exist_ok=True)
    all_pages = []

    for cls in classes():
        out_dir = os.path.join(RESIZED_DIR, cls)
        page_dir = os.path.join(PAGES_DIR, cls)
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(page_dir, exist_ok=True)

        pages = []
        files = images_in(cls)
        for fname in files:
            stem = os.path.splitext(fname)[0]
            with Image.open(os.path.join(SRC, cls, fname)) as im:
                im = im.convert("RGB")
                if im.size != target:
                    im = im.resize(target, Image.LANCZOS)
                im.save(os.path.join(out_dir, stem + ".png"))
                page = page_from(im, fname, target)
                page.save(os.path.join(page_dir, stem + ".png"))
                pages.append(page)

        pdf_path = os.path.join(PDF_DIR, f"{cls}.pdf")
        pages[0].save(
            pdf_path,
            save_all=True,
            append_images=pages[1:],
            resolution=PDF_DPI,
        )
        print(f"{cls:<24} {len(files):>3} images -> {pdf_path} + {page_dir}/")
        all_pages.extend(pages)

    combined = os.path.join(PDF_DIR, "dataset_all.pdf")
    all_pages[0].save(
        combined,
        save_all=True,
        append_images=all_pages[1:],
        resolution=PDF_DPI,
    )
    print(f"{'ALL':<24} {len(all_pages):>3} images -> {combined}")


if __name__ == "__main__":
    main()
