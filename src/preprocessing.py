"""
Text Preprocessing Pipeline for Hospitality Reviews
=====================================================
NLP preprocessing tailored for hospitality domain text.
Handles common patterns in hotel/restaurant reviews.

Author: Diego Farango Lopez
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import pandas as pd
import numpy as np

# Download required NLTK data
def setup_nltk():
    """Download required NLTK resources."""
    resources = ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'omw-1.4']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass

setup_nltk()


# Custom stopwords — keep sentiment-bearing words
KEEP_WORDS = {
    'not', 'no', 'never', 'neither', 'nobody', 'nothing', 'nowhere',
    'nor', "n't", 'very', 'too', 'most', 'more', 'only', 'just',
    'don', 'doesn', 'didn', 'won', 'wouldn', 'shouldn', 'couldn',
    'against', 'above', 'below', 'but', 'however'
}

# Hospitality domain stopwords to add
HOSPITALITY_STOPS = {
    'hotel', 'resort', 'restaurant', 'room', 'stay', 'stayed',
    'night', 'nights', 'day', 'days', 'visit', 'visited',
    'place', 'time', 'one', 'two', 'also', 'would', 'could',
    'really', 'quite', 'got', 'get', 'went', 'go', 'came', 'come',
    'us', 'said', 'told', 'asked', 'like', 'even', 'back',
    'much', 'well', 'make', 'made', 'thing', 'things'
}


class HospitalityTextPreprocessor:
    """
    Text preprocessing pipeline specifically designed for 
    hospitality review sentiment analysis.
    """
    
    def __init__(self, remove_stopwords=True, lemmatize=True, 
                 min_word_length=2, keep_negations=True):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.min_word_length = min_word_length
        self.keep_negations = keep_negations
        self.lemmatizer = WordNetLemmatizer()
        
        # Build stopword set
        self.stop_words = set(stopwords.words('english'))
        self.stop_words.update(HOSPITALITY_STOPS)
        
        if keep_negations:
            self.stop_words -= KEEP_WORDS
    
    def clean_text(self, text: str) -> str:
        """Basic text cleaning."""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Handle contractions
        contractions = {
            "won't": "will not", "can't": "cannot", "n't": " not",
            "'re": " are", "'s": " is", "'d": " would",
            "'ll": " will", "'ve": " have", "'m": " am"
        }
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)
        
        # Remove emojis and special characters
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Remove star ratings like "⭐⭐⭐"
        text = re.sub(r'⭐+', '', text)
        
        # Remove numbers (but keep words with numbers like '5-star')
        text = re.sub(r'\b\d+\b', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text: str) -> list:
        """Tokenize text into words."""
        try:
            return word_tokenize(text)
        except LookupError:
            # Fallback if punkt not available
            return text.split()
    
    def remove_stops(self, tokens: list) -> list:
        """Remove stopwords while preserving negations."""
        return [t for t in tokens if t not in self.stop_words 
                and len(t) >= self.min_word_length]
    
    def lemmatize_tokens(self, tokens: list) -> list:
        """Lemmatize tokens."""
        return [self.lemmatizer.lemmatize(t) for t in tokens]
    
    def preprocess(self, text: str) -> str:
        """
        Full preprocessing pipeline.
        
        Steps:
        1. Clean text (lowercase, remove URLs, special chars)
        2. Tokenize
        3. Remove stopwords (preserving negations)
        4. Lemmatize
        5. Rejoin into string
        """
        # Clean
        text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(text)
        
        # Remove stopwords
        if self.remove_stopwords:
            tokens = self.remove_stops(tokens)
        
        # Lemmatize
        if self.lemmatize:
            tokens = self.lemmatize_tokens(tokens)
        
        return ' '.join(tokens)
    
    def preprocess_dataframe(self, df: pd.DataFrame, 
                              text_column: str = 'review_text',
                              new_column: str = 'cleaned_text') -> pd.DataFrame:
        """
        Apply preprocessing to an entire DataFrame.
        
        Parameters:
        -----------
        df : pandas DataFrame
        text_column : column containing raw text
        new_column : name for the preprocessed text column
        
        Returns:
        --------
        DataFrame with additional preprocessed text column
        """
        df = df.copy()
        df[new_column] = df[text_column].apply(self.preprocess)
        
        # Add text statistics
        df['word_count'] = df[new_column].apply(lambda x: len(x.split()))
        df['char_count'] = df[new_column].apply(len)
        
        return df
    
    def get_vocabulary_stats(self, df: pd.DataFrame, 
                              text_column: str = 'cleaned_text') -> dict:
        """Get vocabulary statistics from preprocessed text."""
        all_words = ' '.join(df[text_column].values).split()
        unique_words = set(all_words)
        
        from collections import Counter
        word_freq = Counter(all_words)
        
        return {
            'total_words': len(all_words),
            'unique_words': len(unique_words),
            'vocabulary_richness': len(unique_words) / len(all_words) if all_words else 0,
            'top_20_words': word_freq.most_common(20),
            'avg_words_per_review': np.mean([len(text.split()) for text in df[text_column]]),
        }


def extract_features(df: pd.DataFrame, text_column: str = 'review_text') -> pd.DataFrame:
    """
    Extract additional features from review text.
    
    Features:
    - exclamation_count: Number of exclamation marks
    - question_count: Number of question marks
    - uppercase_ratio: Ratio of uppercase characters
    - has_negation: Whether review contains negation words
    - sentence_count: Number of sentences
    """
    df = df.copy()
    
    df['exclamation_count'] = df[text_column].apply(lambda x: x.count('!'))
    df['question_count'] = df[text_column].apply(lambda x: x.count('?'))
    df['uppercase_ratio'] = df[text_column].apply(
        lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1)
    )
    
    negation_words = {'not', 'no', 'never', 'neither', "n't", 'nothing', 'nowhere', 'nobody'}
    df['has_negation'] = df[text_column].apply(
        lambda x: any(word in x.lower().split() for word in negation_words)
    )
    
    df['sentence_count'] = df[text_column].apply(
        lambda x: len(re.split(r'[.!?]+', x)) - 1
    )
    
    return df


if __name__ == "__main__":
    # Demo preprocessing
    sample_reviews = [
        "AMAZING hotel!!! The views were absolutely STUNNING! 🌟🌟🌟",
        "Terrible experience. Room wasn't clean and staff didn't care at all.",
        "It was okay. Nothing special but nothing terrible either.",
    ]
    
    preprocessor = HospitalityTextPreprocessor()
    
    print("🔧 Text Preprocessing Demo")
    print("=" * 50)
    for review in sample_reviews:
        cleaned = preprocessor.preprocess(review)
        print(f"\n📝 Original: {review}")
        print(f"✨ Cleaned:  {cleaned}")
