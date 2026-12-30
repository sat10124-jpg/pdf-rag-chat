import unittest
from upload_validation import validate_pdf, MAX_BYTES

class UploadTest(unittest.TestCase):
    def test_filename_for_display_only(self):
        self.assertEqual(validate_pdf("../../test.pdf", b"%PDF-1.7"), "test.pdf")
        self.assertEqual(validate_pdf(r"C:\\temp\\test.pdf", b"%PDF-1.7"), "test.pdf")

    def test_reject_non_pdf(self):
        with self.assertRaises(ValueError):
            validate_pdf("test.pdf", b"not a pdf")
        with self.assertRaises(ValueError):
            validate_pdf("test.exe", b"%PDF-1.7")

    def test_size(self):
        with self.assertRaises(ValueError):
            validate_pdf("test.pdf", b"%PDF-" + b"x" * MAX_BYTES)

if __name__ == "__main__":
    unittest.main()
