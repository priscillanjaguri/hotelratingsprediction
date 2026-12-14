# Dilli ka Zaika

**How closely can we estimate a restaurant's rating before it has a single vote?**

**Dilli ka Zaika** (दिल्ली का ज़ायका) means “The Taste of Delhi” in Hindi. It’s a restaurant rating predictor for Delhi and the surrounding National Capital Region (NCR).

[![Dilli ka Zaika's restaurant rating form with New Delhi selected, a budget of ₹800 for two and an optional vote count](docs/preview.png)](https://dilli-ka-zaika.onrender.com/)

[Try the live demo](https://dilli-ka-zaika.onrender.com/) · If the app is asleep, it may take about a minute to open.

I built Dilli ka Zaika to explore that question using Zomato data from New Delhi,
Gurgaon, Noida and Faridabad. The app estimates a rating out of five from a
restaurant's location, menu, prices and services. If you know the vote count,
you can see a second estimate alongside the first.

## Tech stack

| Tool | How I used it |
| --- | --- |
| Python 3.12, JupyterLab, pandas and NumPy | Explored the data, cleaned restaurant records and prepared features for training. |
| scikit-learn | Compared regression models and combined preprocessing and prediction in a single pipeline for each model. |
| MLflow | Recorded model parameters, test metrics and fitted models so I could compare experiments locally. |
| joblib | Saved the two pipelines and the lookup tables the app uses for its dropdowns, map and error estimates. |
| Streamlit | Built the interactive form, side-by-side estimates and neighbourhood map. |
| uv, Docker and Docker Compose | Locked Python dependencies and packaged the web app separately from the local training, notebook and tracking tools. |
| Render and GitHub Actions | Render hosts the Docker image. A scheduled GitHub Actions workflow checks the app's health every ten minutes. |

## From restaurant data to predictions

In [train.py](train.py), I kept restaurants with a recorded rating above zero
in the four cities. This avoids treating an unrated restaurant as a zero-star
review. I used the same 80/20 train/test split for both models so they were
evaluated on the same restaurants.

I encoded cities and localities as categories and split cuisine lists into
individual indicators. A restaurant serving both North Indian and Chinese food,
for example, can have both cuisines represented. I also applied a log transform
to cost for two and vote count to reduce the influence of very large values.

### Choosing a model

I started with a baseline that always predicts the training-set average.
I then compared Ridge regression, random forest and histogram-based gradient
boosting. The table shows **mean absolute error (MAE)** in rating points from
the initial notebook experiments, before adding coordinates. Lower is better.

| Model | Without votes | With votes |
| --- | ---: | ---: |
| Mean baseline (`DummyRegressor`) | 0.389 | — |
| Ridge regression | 0.300 | 0.260 |
| Random forest | 0.305 | 0.255 |
| Histogram-based gradient boosting | **0.295** | **0.250** |

Gradient boosting had the lowest MAE in both comparisons. I used scikit-learn's
`HistGradientBoostingRegressor` for both deployed pipelines and added latitude
and longitude to capture location differences within a city.

### What the deployed models predict

| Estimate | Inputs | Saved pipeline | Test MAE |
| --- | --- | --- | ---: |
| New restaurant | City, locality, coordinates, cuisines, cost for two, price range, reservations and delivery | `model.joblib` | 0.287 |
| Established restaurant | The same inputs plus vote count | `model_votes.joblib` | 0.242 |

Including vote count reduced average error by **about 16%** on the held-out
restaurants. This tells us that vote count helped prediction in this dataset.
It doesn't mean that collecting more votes will raise a restaurant's rating.

Both models learned from rated restaurants. The new-restaurant estimate
simulates having no vote information. The [app](app.py) uses average coordinates
for the selected locality because users don't enter an exact address. The
displayed range is the prediction plus or minus one test MAE, a rough guide
to typical error rather than a statistical confidence interval.

## Experiment tracking and testing

[tracking.py](tracking.py) logs each run to the **Restaurant ratings** MLflow
experiment. Alongside MAE, it records root mean squared error (RMSE), which
gives larger misses more weight, and R², which measures how much variation
in ratings the model explains.

During each web image build, [smoke_test.py](smoke_test.py) runs the Streamlit
app, enables the vote-count option and checks that both estimates appear.

## Public demo

[Try Dilli ka Zaika on Render](https://dilli-ka-zaika.onrender.com)

Choose a locality, select cuisines and enter a budget for two in rupees.
Select **Predict rating**, then enable the vote-count option and predict
again to compare the two models.

To host your own copy, [deploy the Render Blueprint](https://render.com/deploy?repo=https://github.com/priscillanjaguri/hotelratingsprediction).

## Run locally with Docker Compose

Run `docker compose up --build web` and open http://localhost:8501.
Stop with Ctrl+C and run `docker compose down`.

## Optional local tools

These commands mount the project folder. The original CSV and notebooks stay
local. Supply your own zomato.csv before training. Back up the three joblib
files first because training replaces them.

- `docker compose run --rm train` retrains both pipelines. Rebuild web afterwards.
- `docker compose up mlflow` serves http://localhost:5000.
- `docker compose up notebook` starts JupyterLab on localhost port 8888.
  Use the token printed in the terminal.

The tools share mlflow.db in the project folder. Existing Windows runs may
reference Windows-only artifact paths. The public app does not need MLflow.
