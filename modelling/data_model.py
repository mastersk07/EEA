import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from Config import Config
from utils import remove_low_frequency_classes
import random

seed = 0
random.seed(seed)
np.random.seed(seed)


class Data():
    """
    Data encapsulation class.
    Encapsulates X_train, X_test, y_train, y_test into a single object
    that can be passed to any ML model consistently.

    This ensures that if we add new models in the future,
    we don't need to change the data format - just pass the Data object.
    """

    def __init__(self, X: np.ndarray, df: pd.DataFrame, target_col: str = None) -> None:
        """
        Create a Data object with train/test split.

        :param X: Feature matrix (TF-IDF embeddings)
        :param df: DataFrame containing target labels
        :param target_col: Name of the target column to use as y.
                          If None, defaults to Config.TYPE_2 for backward compatibility.
        """
        self.embeddings = X

        if target_col is None:
            target_col = Config.TYPE_2

        # Get the target variable
        self.y = df[target_col].values

        # Remove classes with very few instances (to avoid issues with stratified split)
        valid_mask = pd.Series(self.y).isin(
            pd.Series(self.y).value_counts()[
                pd.Series(self.y).value_counts() >= Config.MIN_CLASS_COUNT
            ].index
        ).values

        X_filtered = X[valid_mask]
        y_filtered = self.y[valid_mask]

        removed = len(self.y) - len(y_filtered)
        if removed > 0:
            print(f"  Data: removed {removed} rows with rare classes in '{target_col}'")

        # Perform train/test split with stratification
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_filtered, y_filtered,
            test_size=0.2,
            random_state=seed,
            stratify=y_filtered
        )

        print(f"  Data split for '{target_col}': train={len(self.y_train)}, test={len(self.y_test)}")

    def get_type(self):
        return self.y

    def get_X_train(self):
        return self.X_train

    def get_X_test(self):
        return self.X_test

    def get_type_y_train(self):
        return self.y_train

    def get_type_y_test(self):
        return self.y_test

    def get_embeddings(self):
        return self.embeddings
