import io
import unittest

from PIL import Image

from app.vision import KeyframeFilter


def jpeg(shade):
    out = io.BytesIO()
    Image.new("RGB", (640, 480), (shade,) * 3).save(out, "JPEG")
    return out.getvalue()


class KeyframeTests(unittest.TestCase):
    def test_keeps_only_changes_and_refreshes(self):
        f = KeyframeFilter(threshold=12, max_age=5)
        self.assertTrue(f.add(jpeg(100), now=0))     # first frame
        self.assertFalse(f.add(jpeg(101), now=0.5))  # same scene
        self.assertTrue(f.add(jpeg(180), now=1))     # scene changed
        self.assertTrue(f.add(jpeg(180), now=7))     # too old, refresh
        self.assertFalse(f.add(b"not a jpeg", now=8))


if __name__ == "__main__":
    unittest.main()
