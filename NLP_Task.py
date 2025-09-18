import nltk
import spacy
from textblob import TextBlob
from nltk.sentiment import SentimentIntensityAnalyzer

# Step 1: Download VADER lexicon for NLTK
nltk.download('vader_lexicon')

# Step 2: Load SpaCy's small English model
nlp = spacy.load("en_core_web_sm")

# Step 3: Initialize SentimentIntensityAnalyzer for NLTK
sia = SentimentIntensityAnalyzer()


def analyze_sentiment_nltk(text):
    """Performs sentiment analysis using NLTK VADER"""
    sentiment_score = sia.polarity_scores(text)
    return sentiment_score


def analyze_sentiment_spacy(text):
    """Performs sentiment analysis using TextBlob integrated with SpaCy"""
    blob = TextBlob(text)
    return blob.sentiment


def print_sentiment_results(nltk_results, spacy_results):
    """Prints the sentiment results from both NLTK and SpaCy"""

    # NLTK results
    print("\n[NLTK Sentiment Analysis Results]")
    print(f"Negative: {nltk_results['neg'] * 100:.2f}%")
    print(f"Neutral: {nltk_results['neu'] * 100:.2f}%")
    print(f"Positive: {nltk_results['pos'] * 100:.2f}%")
    print(f"Compound Score: {nltk_results['compound']:.2f} (Overall Sentiment)")

    # SpaCy + TextBlob results
    print("\n[SpaCy + TextBlob Sentiment Analysis Results]")
    print(f"Polarity: {spacy_results.polarity:.2f} (Ranges from -1 to 1)")
    print(f"Subjectivity: {spacy_results.subjectivity:.2f} (Ranges from 0 to 1)")


def main():
    print("Welcome to Sentiment Analysis Program!")
    text_input = input("Please enter the text you want to analyze:\n")

    # Step 4: Analyze sentiment using NLTK (VADER)
    nltk_results = analyze_sentiment_nltk(text_input)

    # Step 5: Analyze sentiment using SpaCy + TextBlob
    spacy_results = analyze_sentiment_spacy(text_input)

    # Step 6: Print the results
    print_sentiment_results(nltk_results, spacy_results)


if __name__ == "__main__":
    main()
