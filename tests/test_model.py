import unittest
from src.sentiment_classifier import SentimentClassifier

class TestSentimentClassifier(unittest.TestCase):

    def setUp(self):
        self.classifier = SentimentClassifier()

    def test_train_model(self):
        # Assuming we have a method to generate dummy training data
        X_train, y_train = self.classifier.generate_dummy_data()
        self.classifier.train_model(X_train, y_train)
        self.assertIsNotNone(self.classifier.model)

    def test_evaluate_model(self):
        # Assuming we have a method to generate dummy test data
        X_test, y_test = self.classifier.generate_dummy_data(test=True)
        self.classifier.train_model(X_test, y_test)
        accuracy = self.classifier.evaluate_model(X_test, y_test)
        self.assertGreaterEqual(accuracy, 0.5)  # Assuming 50% is the minimum acceptable accuracy

    def test_predict_sentiment(self):
        sample_text = "This game is fantastic!"
        prediction = self.classifier.predict_sentiment(sample_text)
        self.assertIn(prediction, ['positive', 'negative', 'neutral'])

if __name__ == '__main__':
    unittest.main()