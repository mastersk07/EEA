import numpy as np
import pandas as pd
from model.base import BaseModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import random

seed = 0
np.random.seed(seed)
random.seed(seed)


class RandomForest(BaseModel):
    """
    RandomForest classifier implementation.
    Inherits from BaseModel and implements all abstract methods.
    """

    def __init__(self, model_name: str, embeddings: np.ndarray, y: np.ndarray) -> None:
        super(RandomForest, self).__init__()
        self.model_name = model_name
        self.embeddings = embeddings
        self.y = y
        self.mdl = RandomForestClassifier(
            n_estimators=1000,
            random_state=seed,
            class_weight='balanced_subsample'
        )
        self.predictions = None
        self.data_transform()

    def train(self, data) -> None:
        """Train the RandomForest model on training data."""
        self.mdl = self.mdl.fit(data.X_train, data.y_train)

    def predict(self, X_test):
        """Make predictions on test data."""
        predictions = self.mdl.predict(X_test)
        self.predictions = predictions

    def print_results(self, data):
        """Print classification report showing precision, recall, F1, and accuracy."""
        print(f"\n{'='*60}")
        print(f"Classification Report for: {self.model_name}")
        print(f"{'='*60}")
        print(classification_report(data.y_test, self.predictions, zero_division=0))

        # Also print overall accuracy
        acc = accuracy_score(data.y_test, self.predictions)
        print(f"Overall Accuracy: {acc:.4f} ({acc*100:.2f}%)")
        print(f"{'='*60}\n")

    def data_transform(self) -> None:
        """No special data transformation needed for RandomForest."""
        ...
