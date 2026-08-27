"""
Export every image in dataset/ as JPEG at the full 4X capture size, 4912x3684.

Sources the original .tif files, never the downscaled copies, so the two
classes that were shot at 4912x3684 keep their real detail. guttifer and
peregrinus only exist at 491x368, so those are upscaled 10x and will be soft --
see the UPSCALED warning in the output.

Output:
    dataset_jpg/<class>/*.jpg
"""

import os

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

SRC = "dataset"
OUT = "dataset_jpg"
TARGET = (4912, 3684)
QUALITY = 95

IMG_EXT = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


def classes():
    return sorted(d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d)))


def images_in(cls):
    d = os.path.join(SRC, cls)
    return sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))


def main():
    print(f"target size : {TARGET[0]} x {TARGET[1]}   jpeg quality {QUALITY}")
    grand_bytes = 0

    for cls in classes():
        out_dir = os.path.join(OUT, cls)
        os.makedirs(out_dir, exist_ok=True)

        files = images_in(cls)
        src_size = None
        written = 0

        for fname in files:
            with Image.open(os.path.join(SRC, cls, fname)) as im:
                src_size = im.size
                im = im.convert("RGB")
                if im.size != TARGET:
                    im = im.resize(TARGET, Image.LANCZOS)
                path = os.path.join(out_dir, os.path.splitext(fname)[0] + ".jpg")
                im.save(path, "JPEG", quality=QUALITY, subsampling=0, dpi=(300, 300))
                written += os.path.getsize(path)

        grand_bytes += written
        note = ""
        if src_size and (src_size[0] < TARGET[0] or src_size[1] < TARGET[1]):
            factor = TARGET[0] / src_size[0]
            note = f"  [UPSCALED {factor:.0f}x from {src_size[0]}x{src_size[1]}]"
        print(f"{cls:<24} {len(files):>3} files  {written / 1e6:>7.0f} MB{note}")

    print(f"{'TOTAL':<24} {'':>3}        {grand_bytes / 1e6:>7.0f} MB -> {OUT}/")


if __name__ == "__main__":
    main()
