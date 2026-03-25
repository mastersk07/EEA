from preprocess import *
from embeddings import *
from modelling.modelling import *
from modelling.data_model import *
from Config import Config
import random
import numpy as np

seed = 0
random.seed(seed)
np.random.seed(seed)


def load_data():
    """Load the input data from CSV files."""
    df = get_input_data()
    return df


def preprocess_data(df):


    df = de_duplication(df)

    df = noise_remover(df)

    df[Config.TICKET_SUMMARY] = translate_to_en(df[Config.TICKET_SUMMARY].tolist())

    df = drop_na_types(df)
    return df


def get_embeddings(df: pd.DataFrame):

    X = get_tfidf_embd(df)
    return X, df


def perform_modelling(X: np.ndarray, df: pd.DataFrame, name):

    model_predict(None, df, X, name)


if __name__ == '__main__':
    print("=" * 70)
    print("CHAINED MULTI-OUTPUT ARCHITECTURE")
    print("Chained Multi-Output Classification")
    print("=" * 70)

#loading data
    df = load_data()

#data preprocessing
    df = preprocess_data(df)


    df[Config.INTERACTION_CONTENT] = df[Config.INTERACTION_CONTENT].values.astype('U')
    df[Config.TICKET_SUMMARY] = df[Config.TICKET_SUMMARY].values.astype('U')

 #Creating TF-IDF embeddings
    X, group_df = get_embeddings(df)


    print("\n>>> STEP 4: Running chained multi-output classification...")
    perform_modelling(X, df, 'RandomForest_Chained')

    print("\n>>> DONE! All chaining levels evaluated.")
