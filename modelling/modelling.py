from model.randomforest import RandomForest
from modelling.data_model import Data
from Config import Config
from utils import combine_labels
import numpy as np
import pandas as pd


def model_predict(data_unused, df, X, name):
  
    print("\n" + "=" * 70)
    print("DESIGN CHOICE 1: CHAINED MULTI-OUTPUT CLASSIFICATION")
    print("=" * 70)

    chaining_levels = [
        {
            'name': 'Level 1: Type 2 only',
            'columns': [Config.TYPE_2],
            'target_name': 'chained_level_1'
        },
        {
            'name': 'Level 2: Type 2 + Type 3',
            'columns': [Config.TYPE_2, Config.TYPE_3],
            'target_name': 'chained_level_2'
        },
        {
            'name': 'Level 3: Type 2 + Type 3 + Type 4',
            'columns': [Config.TYPE_2, Config.TYPE_3, Config.TYPE_4],
            'target_name': 'chained_level_3'
        },
    ]

    for level in chaining_levels:
        print(f"\n{'─' * 60}")
        print(f"Processing {level['name']}")
        print(f"Columns being chained: {level['columns']}")
        print(f"{'─' * 60}")


        df_copy = df.copy()
        df_copy[level['target_name']] = combine_labels(df_copy, level['columns'])


        print(f"  Example combined labels:")
        for val in df_copy[level['target_name']].unique()[:5]:
            count = (df_copy[level['target_name']] == val).sum()
            print(f"    '{val}' ({count} instances)")


        data = Data(X, df_copy, target_col=level['target_name'])


        model = RandomForest(
            model_name=level['name'],
            embeddings=X,
            y=df_copy[level['target_name']].values
        )

        # Train the model
        model.train(data)

        # Make predictions
        model.predict(data.X_test)

        # Print results
        model.print_results(data)


def model_evaluate(model, data):
    """Print evaluation results for a model."""
    model.print_results(data)
