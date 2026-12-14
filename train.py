import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from common import split_cuisines
from tracking import fit_and_track

# load
df = pd.read_csv('zomato.csv', encoding='latin-1')

# clean
df = df[df['Aggregate rating'] > 0]
df = df[df['Country Code'] == 1]
four_cities = ['New Delhi', 'Gurgaon', 'Noida', 'Faridabad']
df = df[df['City'].isin(four_cities)].copy()

df['Cuisines'] = df['Cuisines'].fillna('')
df['Latitude'] = df['Latitude'].replace(0, np.nan)
df['Longitude'] = df['Longitude'].replace(0, np.nan)
df['Has Table booking'] = df['Has Table booking'].map({'Yes': 1, 'No': 0})
df['Has Online delivery'] = df['Has Online delivery'].map({'Yes': 1, 'No': 0})
df['log_cost'] = np.log1p(df['Average Cost for two'])
df['log_votes'] = np.log1p(df['Votes'])

# features and target
base_cols = ['City', 'Locality', 'Cuisines', 'log_cost', 'Price range',
             'Has Table booking', 'Has Online delivery',
             'Latitude', 'Longitude']
votes_cols = base_cols + ['log_votes']

y = df['Aggregate rating']

# one split for both models, so the test rows are the same
train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42)


def make_prep(extra_numeric):
    numeric = ['log_cost', 'Price range', 'Has Table booking',
               'Has Online delivery', 'Latitude', 'Longitude'] + extra_numeric
    return ColumnTransformer(
        transformers=[
            ('city', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['City']),
            ('locality', OneHotEncoder(handle_unknown='infrequent_if_exist',
                                       min_frequency=10, sparse_output=False), ['Locality']),
            ('cuisines', CountVectorizer(tokenizer=split_cuisines, token_pattern=None,
                                         lowercase=False, min_df=20, binary=True), 'Cuisines'),
            ('num', 'passthrough', numeric),
        ],
        remainder='drop',
    )


def train_and_save(cols, extra_numeric, filename, label):
    model = Pipeline([
        ('prep', make_prep(extra_numeric)),
        ('model', HistGradientBoostingRegressor(random_state=42)),
    ])
    predictions = fit_and_track(
        f"App - {label}", model, df.loc[train_idx, cols], y[train_idx],
        df.loc[test_idx, cols], y[test_idx],
    )
    mae = mean_absolute_error(y[test_idx], predictions)
    print(label)
    print('  MAE:', round(mae, 4))
    print('  RMSE:', round(root_mean_squared_error(y[test_idx], predictions), 4))
    print('  R2:', round(r2_score(y[test_idx], predictions), 4))

    joblib.dump(model, filename)
    return mae


# train both models
mae_no_votes = train_and_save(base_cols, [], 'model.joblib', 'No votes')
mae_votes = train_and_save(votes_cols, ['log_votes'], 'model_votes.joblib', 'With votes')

# dropdown lists for the app
all_cuisines = set()
for text in df['Cuisines']:
    for c in split_cuisines(text):
        all_cuisines.add(c)

locality_info = {}
for city in four_cities:
    city_data = df[df['City'] == city]
    localities = {}
    for locality, group in city_data.groupby('Locality'):
        localities[locality] = {
            'lat': group['Latitude'].mean(),
            'lon': group['Longitude'].mean(),
        }
    locality_info[city] = localities

lookup = {
    'cities': four_cities,
    'cuisines': sorted(all_cuisines),
    'localities': locality_info,
    'mae_no_votes': float(mae_no_votes),
    'mae_votes': float(mae_votes),
}
joblib.dump(lookup, 'lookup.joblib')
print('Saved model.joblib, model_votes.joblib and lookup.joblib')
