# Steam Sentiment Analysis

This project aims to perform sentiment analysis on the Steam reviews dataset. The goal is to classify reviews as positive, negative, or neutral using machine learning techniques.

## Project Structure

```
steam-sentiment-analysis
├── src
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── sentiment_classifier.py
│   └── utils.py
├── data
│   ├── raw
│   └── processed
├── models
├── notebooks
│   └── exploratory_analysis.ipynb
├── tests
│   ├── __init__.py
│   ├── test_preprocessing.py
│   └── test_model.py
├── requirements.txt
├── setup.py
└── README.md
```

## Installation

To set up the project, clone the repository and install the required dependencies:

```bash
git clone <repository-url>
cd steam-sentiment-analysis
pip install -r requirements.txt
```

## Usage

1. **Data Preprocessing**: Use the `data_preprocessing.py` script to load and preprocess the Steam reviews dataset. This includes cleaning the text data and splitting it into training and testing sets.

2. **Model Training**: Train the sentiment analysis model using the `model_training.py` script. This script defines the model architecture and fits it to the training data.

3. **Sentiment Classification**: Use the `sentiment_classifier.py` to create an instance of the `SentimentClassifier` class. You can train the model, evaluate its performance, and predict sentiments for new reviews.

4. **Exploratory Analysis**: The Jupyter notebook `exploratory_analysis.ipynb` provides a platform for visualizing and analyzing the dataset.

## Testing

Unit tests are provided in the `tests` directory to ensure the functionality of the preprocessing and model training scripts. Run the tests using:

```bash
pytest tests/
```

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any improvements or bug fixes.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.