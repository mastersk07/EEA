from abc import ABC, abstractmethod
import pandas as pd
import numpy as np


class BaseModel(ABC):
    """
    Abstract base class for all ML models.
    All models MUST implement these methods, ensuring a consistent interface.
    This is the abstraction layer that hides model-specific differences
    from the controller (modelling.py).
    """

    def __init__(self) -> None:
        ...

    @abstractmethod
    def train(self, data) -> None:
        """
        Train the model using the provided Data object.
        :param data: Data object containing X_train, y_train
        """
        ...

    @abstractmethod
    def predict(self, X_test) -> None:
        """
        Make predictions on test data.
        :param X_test: Test feature matrix
        """
        ...

    @abstractmethod
    def print_results(self, data) -> None:
        """
        Print classification results (precision, recall, F1, accuracy).
        :param data: Data object containing y_test for comparison
        """
        ...

    @abstractmethod
    def data_transform(self) -> None:
        """
        Any model-specific data transformations.
        """
        return
