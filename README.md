# Nassau Candy: Factory Reallocation and Shipping Optimization Recommendation System

A decision-support project that predicts shipping lead time, simulates moving each product to each of five factories, and recommends the best reassignments. It balances delivery speed against profit and is delivered as a Streamlit dashboard.

## Table of contents
1. [Problem](#problem)
2. [Key findings](#key-findings)
3. [Dataset](#dataset)
4. [Method](#method)
5. [Dashboard](#dashboard)
6. [Project structure](#project-structure)
7. [Setup and run](#setup-and-run)
8. [Assumptions and limitations](#assumptions-and-limitations)
9. [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
10. [Tech stack](#tech-stack)
11. [Future work](#future-work)

## Problem
Nassau Candy assigns each product to a factory using fixed rules. This leads to long shipping distances, slow delivery in some regions and lower margins. There was no way to test a change before making it. This project answers: **what should we change to improve performance?**

## Key findings
- Five Wonka chocolate bars earn 95% of the $93,443 gross profit.
- Moving them to **Secret Factory** is estimated to cut their lead time by 11-16% and raise gross profit by 0.9-1.3%.
- The profit gain disappears if production at Secret Factory costs 1.7-3.2% more per unit (the "break-even cost rise").
- Every well-supported move (30 or more orders) points to Secret Factory across all tested assumptions.
- Seven smaller products also show gains, but each has 10 or fewer orders, so they are flagged "Low data".

| Product | From | To | Lead time cut | Profit change |
| --- | --- | --- | --- | --- |
| Nutty Crunch Surprise | Lot's O' Nuts | Secret Factory | 15.6% | +1.3% |
| Fudge Mallows | Lot's O' Nuts | Secret Factory | 16.5% | +1.3% |
| Scrumdiddlyumptious | Lot's O' Nuts | Secret Factory | 15.6% | +1.2% |
| Triple Dazzle Caramel | Wicked Choccy's | Secret Factory | 11.5% | +0.9% |
| Milk Chocolate | Wicked Choccy's | Secret Factory | 11.3% | +1.0% |

These are estimates under stated assumptions, not measured results. See [Assumptions and limitations](#assumptions-and-limitations).

## Dataset
`data/Nassau_Candy_Distributor.csv` has 10,194 order lines for 15 products, ordered between January 2024 and December 2025, with customers in the US and Canada.

| Field | Meaning |
| --- | --- |
| Row ID, Order ID, Customer ID | Identifiers |
| Order Date, Ship Date | Dates in day-month-year format |
| Ship Mode | Same Day, First Class, Second Class, Standard Class |
| Country/Region, State/Province, City, Postal Code, Region | Customer location |
| Division, Product ID, Product Name | Product |
| Sales, Units, Gross Profit, Cost | Order values |

Factory coordinates and the product-to-factory mapping come from the project brief and are in `src/core.py`.

## Method
1. **Preparation.** Parse dates, correct lead time, attach each product's factory, place each customer at the centre of their state or province, and compute haversine distance to the factory. Categories are one-hot encoded and numbers standardised. 137 extreme orders (Units or Cost above Q3 + 3 x IQR) are excluded from model training only.
2. **Prediction.** Linear Regression, Random Forest and Gradient Boosting predict lead time from product, factory, region, ship mode, distance and units, tested on a random 20% of orders.
3. **Clustering.** K-means (4 clusters) groups 96 factory-to-state routes with at least 10 orders by volume, average days, late share and distance. The code also finds routes in the slowest quarter every year and high-volume region-product pairs that are slower than average.
4. **Simulation.** For each order and each alternative factory:

   `new days = actual days + (new distance km - current distance km) / 800`

   Profit changes by the extra freight, `extra km / 1000 x units x $0.05`, plus any assumed production cost difference.
5. **Recommendation.** Each alternative is scored as `speed weight x average(time saved %, late-order reduction) + (1 - speed weight) x profit change %`. The best option per product is kept, products with fewer than 30 orders are ranked last, and each gets a risk label (Low data, Profit drop, Thin margin of safety, OK).

### Model results
| Model | RMSE (days) | MAE (days) | R2 |
| --- | --- | --- | --- |
| Linear Regression | 1.11 | 0.92 | 0.64 |
| Random Forest | 1.10 | 0.91 | 0.65 |
| Gradient Boosting | 1.10 | 0.92 | 0.65 |

Linear Regression is chosen because it is as accurate as the others and easiest to interpret. Most of its accuracy comes from ship mode.

### KPIs
| KPI | Measure |
| --- | --- |
| Lead Time Reduction (%) | `time_saved_%` |
| Profit Impact Stability | `profit_change_%` and `breakeven_cost_rise_%`, checked across freight rates |
| Scenario Confidence Score | Share of orders that get closer to the factory, scaled down below 200 orders (0-100) |
| Recommendation Coverage | Products with a beneficial move / all products (12 of 15, 80%) |

## Dashboard
Run `streamlit run app.py`. Sidebar controls: product, region, ship mode, speed-versus-profit slider, top-N, assumed km per day, assumed freight rate and assumed production cost index per factory.

| Tab | What it shows |
| --- | --- |
| Simulator | Predicted performance of the selected product at every factory |
| What-if | Current versus proposed factory: days, distance, late orders, profit |
| Recommendations | Ranked reassignments with expected gains, coverage and CSV download |
| Risk and impact | Profit alerts, high-risk warnings and model accuracy |
| Routes | Route clusters, consistently slow routes, congested pairs, factory map |

## Project structure
```
nassau_candy/
|-- app.py                 Streamlit dashboard
|-- run_analysis.py        Creates all figures and tables
|-- requirements.txt
|-- README.md
|-- data/
|   `-- Nassau_Candy_Distributor.csv
|-- src/
|   |-- core.py            Cleaning, models, clustering, simulation, recommendations
|   `-- geo.py             Approximate centre of each state and province
|-- tests/
|   `-- test_core.py       5 automated checks
`-- outputs/
    |-- figures/           PNG charts
    `-- tables/            CSV results (scores, clusters, recommendations, sensitivity)
```

## Setup and run
Requires Python 3.11 or newer.

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate            # Windows
source venv/bin/activate         # Mac / Linux

# 2. Install libraries
pip install -r requirements.txt

# 3. Regenerate figures and result tables (outputs/)
python run_analysis.py

# 4. Run the tests (should show 5 passed)
python -m pytest

# 5. Start the dashboard at http://localhost:8501
streamlit run app.py
```

Start the dashboard with `streamlit run app.py`, not an editor's Run button. If `streamlit` is not found, use `python -m streamlit run app.py`. Run all commands from the `nassau_candy` folder.

## Assumptions and limitations
1. **Lead time is corrected.** Raw `Ship Date - Order Date` is 904 to 1,642 days, in three blocks about a year apart. Lead time is taken as `(raw days - 904) mod 365`, giving 0-11 days. This is an assumption and should be confirmed with the data owner.
2. **Distance rule.** In the data, distance and corrected lead time are almost uncorrelated (0.01). The 800 km per day rule is assumed, so lead-time gains are estimates, not observed effects.
3. **Freight cost** of $0.05 per unit per 1,000 km is assumed. The data has no freight cost.
4. **Customer location** is the centre of the state or province, not the exact address.
5. **Unknown factory data.** Capacity, production cost and whether Secret Factory can make chocolate are not in the data. The production cost index in the dashboard defaults to 1.0 (no difference).
6. **Repeated rows.** 313 rows match another row in every field except Row ID; they were kept.
7. **Concentration risk.** All top recommendations move to one factory. Treat them as a shortlist and pilot one product before any wider change.

## Deploy on Streamlit Community Cloud
1. Push this folder, including `data/`, to a GitHub repository. Check first that the data may be made public.
2. Sign in at https://share.streamlit.io with GitHub.
3. Choose **Create app**, select the repository and set the main file to `app.py`.
4. live link : `[https://<your-app>.streamlit.app](https://sanketabnave-factory-reallocation-shipping-optimizat-app-9vga9d.streamlit.app/)`

## Tech stack
Python, pandas, NumPy, scikit-learn, matplotlib, Streamlit, pytest.

## Future work
- Obtain true shipping dates, freight cost, capacity and unit production cost per factory, then retrain on measured data.
- Pilot one product at Secret Factory and compare measured lead time with the estimate.
- Use exact customer coordinates instead of state centres.
- Add capacity limits so the optimiser can split volume across factories.

## Author
Sanket Abnave
