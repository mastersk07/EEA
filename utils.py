# Any extra functionality that needs to be reused across components goes here.
import pandas as pd
import numpy as np


def remove_low_frequency_classes(df, column, min_count=2):
    """
    Remove rows where the class in the given column has fewer than min_count instances.
    This helps avoid issues with train/test split where a class might only appear once.
    """
    class_counts = df[column].value_counts()
    valid_classes = class_counts[class_counts >= min_count].index
    filtered_df = df[df[column].isin(valid_classes)]
    removed = len(df) - len(filtered_df)
    if removed > 0:
        print(f"  Removed {removed} rows with rare classes in '{column}'")
    return filtered_df


def combine_labels(df, columns):
    """
    Combine multiple type columns into a single chained label.
    E.g., ['Type 2', 'Type 3'] -> "Suggestion + Payment"
    """
    combined = df[columns[0]].astype(str)
    for col in columns[1:]:
        combined = combined + ' + ' + df[col].astype(str)
    return combined
