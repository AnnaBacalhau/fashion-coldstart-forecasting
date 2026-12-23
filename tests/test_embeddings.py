"""The CLIP input must show the garment on WHITE, not on black (transparent PNGs)."""

from PIL import Image

from fashion_coldstart.embeddings import load_on_white


def test_transparent_background_becomes_white(tmp_path):
    im = Image.new("RGBA", (10, 10), (0, 0, 0, 0))  # fully transparent, like Visuelle
    im.putpixel((5, 5), (255, 0, 0, 255))  # one opaque red "garment" pixel
    path = tmp_path / "garment.png"
    im.save(path)
    out = load_on_white(path)
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (255, 255, 255)  # background: white, not black
    assert out.getpixel((5, 5)) == (255, 0, 0)  # garment unchanged
