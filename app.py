import base64
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import streamlit as st

from common import split_cuisines  # needed to load the models

st.set_page_config(page_title='Restaurant rating predictor', layout='wide')


def image_to_base64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode()


cuisine_b64 = image_to_base64('images/cuisine.jpg')
jaali_b64 = image_to_base64('images/jaali.svg')
rosette_b64 = image_to_base64('images/rosette.svg')
vine_svg = Path('images/bel.svg').read_text(encoding='utf-8')
vine_b64 = base64.b64encode(vine_svg.encode()).decode()
# Rotate the same tile so the flowers follow the vertical edges.
side_svg = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 120" width="32" height="120">'
    f'<g transform="translate(32 0) rotate(90)">{vine_svg}</g></svg>'
)
side_b64 = base64.b64encode(side_svg.encode()).decode()
oil_b64 = image_to_base64('images/golden-oil.svg')


# styling
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Fraunces:opsz,wght@9..144,500&display=swap');

[data-testid="stApp"] {{
    background: #102e29;
}}
[data-testid="stHeader"] {{ background: #102e29; }}
[data-testid="stApp"] :is(p, input, button, [data-baseweb="select"], .intro) {{
    font-family: 'DM Sans', system-ui, sans-serif;
}}
[data-testid="stMain"] .block-container {{
    --gutter: max(clamp(1.1rem, 5vw, 5rem), (100% - 76rem) / 2);
    width: 100%;
    max-width: none;
    box-sizing: border-box;
    padding: 4rem 0 0;
}}
[data-testid="stMain"] .st-key-restaurant {{
    --trim: clamp(6px, 0.8vw, 12px);
    --side-vine: url("data:image/svg+xml;base64,{side_b64}");
    box-sizing: border-box;
    padding: 2rem var(--gutter) 3rem;
    margin-top: -1rem;
    background:
        url("data:image/svg+xml;base64,{vine_b64}") center bottom / auto var(--trim) repeat-x,
        var(--side-vine) left top / var(--trim) auto repeat-y,
        var(--side-vine) right top / var(--trim) auto repeat-y;
}}
/* Position the oil highlights without framing the form. */
.st-key-restaurant .st-key-prediction-form {{
    --oil: url("data:image/svg+xml;base64,{oil_b64}");
    position: relative;
    isolation: isolate;
}}
.st-key-prediction-form::before {{
    content: "";
    position: absolute;
    inset: 0;
    z-index: -1;
    pointer-events: none;
    background:
        var(--oil) 97% 91% / 3rem auto no-repeat,
        var(--oil) 91% 84% / 1.1rem auto no-repeat,
        var(--oil) 86% 98% / 1.6rem auto no-repeat,
        var(--oil) 44% 4% / 1.2rem auto no-repeat;
    opacity: .52;
}}
@media (max-width: 700px) {{
    .st-key-prediction-form::before {{
        background: var(--oil) right 1rem bottom .7rem / 1.5rem auto no-repeat,
                    var(--oil) right 3rem bottom 1rem / .75rem auto no-repeat;
    }}
}}
.intro {{
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    gap: 1rem;
    align-items: center;
    --rosette: url("data:image/svg+xml;base64,{rosette_b64}");
    background:
        var(--rosette) right -8rem top -5rem / 21rem auto no-repeat,
        var(--rosette) left -9rem bottom -7rem / 18rem auto no-repeat,
        radial-gradient(ellipse 40% 80% at 23% 47%, #102e29 5%, transparent),
        url("data:image/svg+xml;base64,{jaali_b64}") center / 4.5rem repeat,
        #102e29;
    padding: clamp(1.5rem, 4vw, 3rem) var(--gutter) 1.65rem;
    position: relative;
    margin-bottom: 0;
}}
.intro-copy {{ padding-bottom: 2rem; }}
.arch {{
    align-self: stretch;
    min-height: 15rem;
    background: url("data:image/jpeg;base64,{cuisine_b64}") center 46% / cover;
    border-radius: 50% 50% 0 0 / 9rem 9rem 0 0;
    border: 2px solid #edbd77;
    border-bottom: none;
    box-shadow: 0 0 0 6px #102e29, 0 0 0 7px #bb8d51;
}}
.intro::after {{
    content: "";
    position: absolute;
    inset: auto 0 0;
    background: url("data:image/svg+xml;base64,{vine_b64}") center / auto 100% repeat-x;
    height: 1.65rem;
}}
.intro h1 {{
    font: 500 clamp(2.2rem, 4.5vw, 3.7rem)/1.08 'Fraunces', Georgia, serif;
    color: #fff2da;
    letter-spacing: -0.035em;
    padding: 0.65rem 0;
    margin: 0;
    text-wrap: balance;
}}
.hindi {{ font: 500 1.35rem/1.6 'Nirmala UI', 'Noto Sans Devanagari', sans-serif; color: #ffc365; }}
.menu-heading {{
    display: flex;
    align-items: center;
    gap: .85rem;
    font: 500 1.5rem/1.3 'Fraunces', Georgia, serif;
    color: #ffdaa0;
}}
.menu-heading::after {{ content: ""; flex: 1; border-top: 1px solid #d7965059; }}
.intro p {{ color: #ecdbc7; max-width: 36ch; margin: 0; line-height: 1.5; }}
.region {{ color: #edbd77; font-size: .78rem; font-weight: 700; letter-spacing: .16em; }}
@media (max-width: 700px) {{
    .intro {{
        grid-template-columns: 1fr;
        text-align: center;
        background-size: 14rem auto, 14rem auto, cover, 3.5rem, cover;
    }}
    .intro-copy {{ padding-bottom: .5rem; }}
    .intro p {{ margin: auto; }}
    .arch {{ min-height: 9rem; width: min(95%, 22rem); justify-self: center; border-radius: 50% 50% 0 0 / 6rem 6rem 0 0; }}
    .intro h1 {{ font-size: clamp(1.8rem, 8vw, 2.6rem); }}
}}
.st-key-prediction-form :is([data-testid="stWidgetLabel"], [data-testid="stCheckbox"] label) p {{
    color: #ffcf82;
    font-weight: 600;
    font-size: 1.05rem;
    line-height: 1.4;
}}
.st-key-restaurant :is(div[data-baseweb="select"] > div, [data-testid="stNumberInputContainer"]) {{
    width: 100%;
    min-height: 2.9rem;
    border-radius: 2px;
    border: 1px solid #ecdbc766;
    background: #102e29;
}}
.st-key-restaurant :is(div[data-baseweb="select"] > div, [data-testid="stNumberInputContainer"]):focus-within {{
    border-color: #edbd77;
    box-shadow: 0 0 0 3px #edbd7726;
}}
.stButton > button {{
    background: linear-gradient(#ffda95, #e6ab58);
    border: 1px solid #ffdb97;
    color: #251508;
    padding: .65rem 2rem;
    border-radius: 2px;
}}
.stButton > button p {{ font-weight: 700; }}
.stButton > button:hover {{ background: #ffdc9f; color: #251508; }}
.divider {{ height: 1px; background: #edbd7733; margin: 1rem 0; }}

/* result card */
.card {{
    border-top: 1px solid #edbd7755;
    padding: 1.4rem 0;
    margin-bottom: 1rem;
    animation: rise 0.8s ease both;
    transition: transform 0.25s ease, border-color 0.25s ease;
}}
.card:hover {{ transform: translateY(-4px); border-color: #C9A47A; }}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(24px); }} to {{ opacity: 1; transform: none; }} }}

.card-label {{ font-size: 0.7rem; letter-spacing: 0.25em; text-transform: uppercase; color: #C9A47A; }}
.card-score {{ font-family: 'Fraunces', serif; font-size: 3rem; color: #E7D7BE; margin: 0.2rem 0; }}
.card-score span {{ font-size: 1.2rem; color: #C9A47A; }}
.badge {{ display: inline-block; padding: 0.2rem 0.9rem; border-radius: 0; font-size: 0.8rem;
         font-weight: 600; color: #0D0D0F; margin-right: 0.6rem; }}
.card-range {{ font-size: 0.85rem; color: #E7D7BE; opacity: 0.8; margin-top: 0.5rem; }}
.card-delta {{ font-size: 0.85rem; color: #C9A47A; margin-top: 0.3rem; }}

/* star row */
.stars {{ font-size: 1.4rem; letter-spacing: 0.15em; margin-top: 0.4rem; }}
.stars .on {{ color: #C9A47A; }}
.stars .off {{ color: #4a2a2f; }}

/* score bar */
.bar {{ height: 8px; background: #2B050A; border-radius: 0; margin-top: 0.9rem; overflow: hidden; }}
.bar-fill {{ height: 100%; background: linear-gradient(90deg, #5B0F1A, #C9A47A); border-radius: 0;
            animation: grow 1.4s ease both; }}
@keyframes grow {{ from {{ width: 0; }} }}

</style>

<div class="intro">
<div class="intro-copy">
<div class="region">DELHI NCR · RESTAURANT RATINGS</div>
<h1>Dilli ka Zaika</h1>
<div class="hindi" lang="hi">दिल्ली का ज़ायका</div>
<p>Choose a neighbourhood, cuisines and a budget to predict a rating out of five.</p>
</div>
<div class="arch" aria-hidden="true"></div>
</div>

""", unsafe_allow_html=True)


@st.cache_resource
def load_files():
    model = joblib.load('model.joblib')
    model_votes = joblib.load('model_votes.joblib')
    lookup = joblib.load('lookup.joblib')
    return model, model_votes, lookup


model, model_votes, lookup = load_files()

BAND_COLORS = {
    'Excellent': '#C9A47A',
    'Very good': '#A8B58A',
    'Good': '#E7D7BE',
    'Average': '#D08A4E',
    'Below average': '#B5404F',
}


def rating_band(score):
    if score >= 4.0:
        return 'Excellent'
    if score >= 3.5:
        return 'Very good'
    if score >= 3.0:
        return 'Good'
    if score >= 2.5:
        return 'Average'
    return 'Below average'


def star_row(score):
    full = int(round(score))
    return ('<span class="on">' + '★' * full + '</span>'
            '<span class="off">' + '★' * (5 - full) + '</span>')


def result_card(label, score, mae, delta=None):
    band = rating_band(score)
    low = max(score - mae, 0)
    high = min(score + mae, 5)
    delta_html = f'<div class="card-delta">{delta:+.2f} vs no votes</div>' if delta is not None else ''
    return (
        f'<div class="card">'
        f'<div class="card-label">{label}</div>'
        f'<div class="card-score">{score:.2f}<span> / 5</span></div>'
        f'<div class="stars">{star_row(score)}</div>'
        f'<span class="badge" style="background:{BAND_COLORS[band]}">{band}</span>'
        f'<div class="card-range">Likely range: {low:.1f} to {high:.1f}</div>'
        f'{delta_html}'
        f'<div class="bar"><div class="bar-fill" style="width:{score / 5 * 100:.0f}%"></div></div>'
    f'</div>'
    )

with st.container(key='restaurant'):
    with st.container(key='prediction-form'):
        # inputs in two columns
        left, right = st.columns(2)

        with left:
            st.markdown('<div class="menu-heading">Location &amp; cuisine</div>', unsafe_allow_html=True)
            city = st.selectbox('City', lookup['cities'])
            locality = st.selectbox('Locality', sorted(lookup['localities'][city].keys()))
            cuisines = st.multiselect('Cuisines', lookup['cuisines'])

        with right:
            st.markdown('<div class="menu-heading">Prices &amp; service</div>', unsafe_allow_html=True)
            cost = st.number_input('Cost for two (₹)', min_value=50,
                                   max_value=10000, value=800, step=50)
            price_range = st.selectbox('Price range', [1, 2, 3, 4],
                                       format_func=lambda n: ['Budget', 'Moderate', 'Expensive', 'Very expensive'][n - 1])
            table_booking = st.checkbox('Takes reservations')
            online_delivery = st.checkbox('Offers delivery')

        # optional votes
        has_votes = st.checkbox('Include an existing restaurant’s vote count')
        votes = 0
        if has_votes:
            votes = st.number_input('Number of votes', min_value=0, max_value=20000,
                                    value=100, step=10)

        # predict
        predict = st.button('Predict rating')

    if predict:
        with st.spinner('Estimating rating…'):
            lat = lookup['localities'][city][locality]['lat']
            lon = lookup['localities'][city][locality]['lon']

            new_restaurant = pd.DataFrame([{
                'City': city,
                'Locality': locality,
                'Cuisines': ', '.join(cuisines),
                'log_cost': np.log1p(cost),
                'Price range': price_range,
                'Has Table booking': int(table_booking),
                'Has Online delivery': int(online_delivery),
                'Latitude': lat,
                'Longitude': lon,
                'log_votes': np.log1p(votes),
            }])

            pred_no_votes = min(max(model.predict(new_restaurant)[0], 0), 5)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        result_col, map_col = st.columns(2)

        with result_col:
            html = result_card('New restaurant estimate', pred_no_votes,
                               lookup['mae_no_votes'])

            if has_votes:
                pred_votes = min(max(model_votes.predict(new_restaurant)[0], 0), 5)
                html += result_card('Established restaurant estimate', pred_votes,
                                    lookup['mae_votes'],
                                    delta=pred_votes - pred_no_votes)

            st.markdown(f'<div class="results-wrap">{html}</div>', unsafe_allow_html=True)

        with map_col:
            if pd.notna(lat) and pd.notna(lon):
                st.map(pd.DataFrame({'lat': [lat], 'lon': [lon]}), zoom=12)
            else:
                st.write('No map coordinates for this locality.')

    with st.expander('About the estimates'):
        artwork, details = st.columns([1, 4])
        artwork.image('images/zomato_logo.jpg', width=128)
        details.write('The first estimate uses restaurant details alone. Add a vote count '
                      'to compare it with a second estimate for an established restaurant.')
        details.write(f"Average absolute error on the test data was "
                      f"{lookup['mae_no_votes']:.2f} stars without votes and "
                      f"{lookup['mae_votes']:.2f} stars with votes.")
