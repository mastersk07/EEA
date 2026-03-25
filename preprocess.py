import pandas as pd
import numpy as np
import re
import os
from Config import Config


def get_input_data():
    
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    all_dfs = []

    for filename in os.listdir(data_dir):
        if filename.endswith('.csv'):
            filepath = os.path.join(data_dir, filename)
            df = pd.read_csv(filepath)
            print(f"Loaded {filename}: {df.shape[0]} rows")
            all_dfs.append(df)

    if len(all_dfs) == 0:
        raise FileNotFoundError("No CSV files found in directory")

    combined_df = pd.concat(all_dfs, ignore_index=True)
    print(f"Total combined data: {combined_df.shape[0]} rows")

    # Keep only the columns we need
    cols_to_keep = [Config.TICKET_SUMMARY, Config.INTERACTION_CONTENT,
                    Config.TYPE_2, Config.TYPE_3, Config.TYPE_4]
    # Only keep columns that exist
    cols_to_keep = [c for c in cols_to_keep if c in combined_df.columns]
    combined_df = combined_df[cols_to_keep]

    return combined_df


def de_duplication(df):
    
    initial_count = len(df)
    df = df.drop_duplicates()
    removed = initial_count - len(df)
    print(f"De-duplication: removed {removed} duplicate rows. Remaining: {len(df)}")
    return df.reset_index(drop=True)


def noise_remover(df):
   
    for col in [Config.TICKET_SUMMARY, Config.INTERACTION_CONTENT]:
        if col in df.columns:
            df[col] = df[col].fillna('').astype(str)
            df[col] = df[col].apply(lambda x: re.sub(r'\S+@\S+', '', x))
            df[col] = df[col].apply(lambda x: re.sub(r'http\S+|www\.\S+', '', x))
            df[col] = df[col].apply(lambda x: re.sub(r'\*+\([A-Z]+\)', '', x))
            df[col] = df[col].apply(lambda x: re.sub(r'&\w+;', ' ', x))
            df[col] = df[col].apply(lambda x: re.sub(r'\s+', ' ', x).strip())

    print(f"Noise removal complete. Rows: {len(df)}")
    return df


def translate_to_en(text_list):
    
    print("Translation step: using text as-is (placeholder)")
    return text_list


def drop_na_types(df):
   
    initial_count = len(df)
    type_cols = [c for c in Config.TYPE_COLS if c in df.columns]
    df = df.dropna(subset=type_cols)
    removed = initial_count - len(df)
    print(f"Dropped {removed} rows with missing type labels. Remaining: {len(df)}")
    return df.reset_index(drop=True)
