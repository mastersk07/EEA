# Methods related to converting text into numeric representation go here.
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from Config import Config


def get_tfidf_embd(df):
    """
    Convert textual data (Ticket Summary + Interaction Content) into
    TF-IDF numeric representation.

    Returns:
        X: numpy array of TF-IDF features
    """
    # Combine ticket summary and interaction content for richer features
    text_data = df[Config.TICKET_SUMMARY].astype(str) + ' ' + \
                df[Config.INTERACTION_CONTENT].astype(str)

    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=1000,    # Limit features to avoid overfitting on small data
        stop_words='english', # Remove common English words
        min_df=2,             # Word must appear in at least 2 documents
        max_df=0.95           # Ignore words that appear in >95% of documents
    )

    X = vectorizer.fit_transform(text_data).toarray()
    print(f"TF-IDF embeddings created: shape {X.shape}")

    return X
