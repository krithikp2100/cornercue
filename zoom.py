"""Lens length of a photo relative to the rendered camera."""
import sys
from PIL import Image


def zoom_of(path):
    """lens length relative to the rendered camera (25 mm on a 36 mm wide frame), from the photo's 35 mm-equivalent focal length. That number is
    defined on the diagonal of the 4:3 sensor (43.27 mm <-> 4:3 frame, 34.6 mm wide); 16:9 phone photos keep the full sensor width."""
    f35 = Image.open(path).getexif().get_ifd(0x8769).get(0xA405)
    if not f35:
        sys.exit(f"{path}: no 35 mm-equivalent focal length in the photo; pass --zoom (1.0 = 25 mm equivalent)")
    return (f35 / (43.27 * 0.8)) / (25.0 / 36.0)
