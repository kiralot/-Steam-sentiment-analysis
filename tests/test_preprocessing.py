import unittest
from src.data_preprocessing import load_data, clean_text, split_data

class TestDataPreprocessing(unittest.TestCase):

    def test_load_data(self):
        data = load_data('data/raw/reviews.csv')
        self.assertIsNotNone(data)
        self.assertGreater(len(data), 0)

    def test_clean_text(self):
        raw_text = "This is a sample review! It has punctuation."
        cleaned_text = clean_text(raw_text)
        self.assertEqual(cleaned_text, "this is a sample review it has punctuation")

    def test_split_data(self):
        data = load_data('data/raw/reviews.csv')
        train_data, test_data = split_data(data, test_size=0.2)
        self.assertEqual(len(train_data) + len(test_data), len(data))
        self.assertGreater(len(train_data), 0)
        self.assertGreater(len(test_data), 0)

if __name__ == '__main__':
    unittest.main()