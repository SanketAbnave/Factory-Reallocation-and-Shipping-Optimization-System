# Nassau Candy: Factory Reallocation and Shipping Optimization

Predicts shipping lead time, simulates every product at all five factories and ranks reassignments.

## Run
    python -m venv venv
    venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
    pip install -r requirements.txt
    python run_analysis.py           # figures and tables in outputs/
    python -m pytest                 # 5 checks
    streamlit run app.py             # dashboard

## Layout
| Path | Contents |
|---|---|
| data/ | Order data |
| src/core.py | Cleaning, models, clustering, simulation, recommendations |
| src/geo.py | Approximate centre of each state and province |
| run_analysis.py | EDA figures, result tables, sensitivity test |
| app.py | Streamlit dashboard |
| tests/ | Automated checks |

## Assumptions (state these in any submission)
1. Lead time = (Ship Date - Order Date - 904) mod 365. The raw values (904 to 1,642 days) are not usable.
2. Customers are placed at the centre of their state or province.
3. 800 km equals one transit day; freight is $0.05 per unit per 1,000 km.
4. The data has no factory capacity or factory-specific production cost.

## Deploy
Push this folder to GitHub, then create an app on https://share.streamlit.io with `app.py` as the main file.
Check that the data may be made public first.
