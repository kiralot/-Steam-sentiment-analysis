class SentimentClassifier:
    def __init__(self, model):
        self.model = model

    def train_model(self, X_train, y_train, epochs=10, batch_size=32):
        self.model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size)

    def evaluate_model(self, X_test, y_test):
        loss, accuracy = self.model.evaluate(X_test, y_test)
        return loss, accuracy

    def predict_sentiment(self, new_messages):
        predictions = self.model.predict(new_messages)
        return predictions.argmax(axis=1)  # Assuming the model outputs probabilities for each class