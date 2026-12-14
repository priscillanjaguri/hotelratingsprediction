import pandas as pd


def split_cuisines(text):
    if pd.isna(text):
        return []
    return [c.strip() for c in text.split(',')]