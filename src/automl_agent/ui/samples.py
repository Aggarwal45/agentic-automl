"""Sample datasets for the Start screen. Nothing is stored in Git: each sample is made
when it is chosen.

- Customer churn (yes/no) and delivery time (a number): MADE-UP demo data, written by
  this file with a fixed seed. No real people or orders.
- Wine (3 classes): the UCI Wine data, from the copy that ships inside scikit-learn.
  Licence CC BY 4.0, so the credit (WINE_CREDIT) is shown wherever the sample is offered.
"""

import io
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 7
WINE_CREDIT = (
    "Wine data: Aeberhard, S. & Forina, M. (1992). Wine [Dataset]. UCI Machine Learning "
    "Repository. https://doi.org/10.24432/C5PC7J. Licence: CC BY 4.0 "
    "(https://creativecommons.org/licenses/by/4.0/). Loaded from the copy in scikit-learn; "
    "the class column was renamed to 'cultivar' and its values to 'cultivar 1' to "
    "'cultivar 3'."
)


@dataclass(frozen=True)
class Sample:
    title: str
    file_name: str
    goal: str
    about: str
    made_up: bool
    credit: str | None
    make: Callable[[], pd.DataFrame]

    def csv_bytes(self) -> bytes:
        return self.make().to_csv(index=False).encode("utf-8")

    def file(self) -> io.BytesIO:
        return io.BytesIO(self.csv_bytes())


def churn(rows: int = 1000, seed: int = SEED) -> pd.DataFrame:
    """Made-up customers of a phone company. Some values are messy on purpose (Male, male,
    M; fees stored as text like "₹1,299"; extra spaces), so the cleaning step has work to
    do. No column is known only after the customer left, so nothing leaks the answer."""
    rng = np.random.default_rng(seed)
    months = rng.integers(1, 72, rows)
    plan = rng.choice(["Basic", "Standard", "Premium"], rows, p=[0.5, 0.3, 0.2])
    fee = np.round(
        np.select([plan == "Basic", plan == "Standard"], [299, 599], 999)
        * (1 + rng.normal(0, 0.15, rows))
    )
    calls = rng.poisson(1.5, rows)
    late = rng.poisson(0.6, rows)
    age = rng.integers(18, 80, rows).astype(float)
    age[rng.random(rows) < 0.05] = np.nan  # a few unknown ages
    chance = 1 / (1 + np.exp(-(-1.2 - 0.04 * months + 0.45 * calls + 0.6 * late + 0.0008 * fee)))
    left = rng.random(rows) < chance
    return pd.DataFrame(
        {
            "customer_id": [f"C{n:05d}" for n in range(1, rows + 1)],
            "gender": rng.choice(["Male", "male", "M", "Female", "female", "F"], rows),
            "age": age,
            "city": rng.choice(["Pune", "pune", " Pune ", "Delhi", "DELHI", "Chennai"], rows),
            "plan": plan,
            "months_as_customer": months,
            "monthly_fee": [f"₹{value:,.0f}" for value in fee],
            "support_calls_last_3_months": calls,
            "late_payments": late,
            "left_company": np.where(left, "yes", "no"),
        }
    )


def delivery(rows: int = 800, seed: int = SEED) -> pd.DataFrame:
    """Made-up food deliveries: how many minutes each one took."""
    rng = np.random.default_rng(seed + 1)
    distance = np.round(rng.gamma(2.0, 2.2, rows), 1)
    items = rng.integers(1, 9, rows)
    weather = rng.choice(["sunny", "cloudy", "rainy", "stormy"], rows, p=[0.45, 0.3, 0.2, 0.05])
    hour = rng.integers(10, 24, rows)
    weekend = rng.random(rows) < 2 / 7
    kitchen = rng.choice(["pizza", "burger", "biryani", "salad", "sushi"], rows)
    experience = np.round(rng.uniform(0, 6, rows), 1)
    slow_weather = pd.Series(weather).map({"sunny": 0, "cloudy": 2, "rainy": 7, "stormy": 15})
    rush = ((hour >= 12) & (hour <= 14)) | ((hour >= 19) & (hour <= 21))
    cooking = pd.Series(kitchen).map(
        {"pizza": 12, "burger": 8, "biryani": 15, "salad": 5, "sushi": 14}
    )
    minutes = (
        5
        + 3.2 * distance
        + 1.1 * items
        + slow_weather.to_numpy()
        + 6 * rush
        + 3 * weekend
        + cooking.to_numpy()
        - 0.8 * experience
        + rng.normal(0, 4, rows)
    )
    return pd.DataFrame(
        {
            "order_id": np.arange(1, rows + 1),
            "distance_km": distance,
            "items": items,
            "kitchen": kitchen,
            "weather": weather,
            "hour_of_day": hour,
            "weekend": np.where(weekend, "yes", "no"),
            "courier_experience_years": experience,
            "delivery_minutes": np.round(np.maximum(minutes, 8)),
        }
    )


def wine() -> pd.DataFrame:
    from sklearn.datasets import load_wine

    loaded = load_wine(as_frame=True)
    table = loaded.data.copy()
    table["cultivar"] = [f"cultivar {code + 1}" for code in loaded.target]
    return table


SAMPLES: dict[str, Sample] = {
    "churn": Sample(
        title="Customer churn: made-up demo data (yes/no question)",
        file_name="made_up_customer_churn.csv",
        goal="Predict left_company for each customer, to find who will leave.",
        about="1,000 made-up customers of a phone company. Some values are messy on purpose, "
        "so you can see the cleaning step at work.",
        made_up=True,
        credit=None,
        make=churn,
    ),
    "wine": Sample(
        title="Wine: real data (one of several answers)",
        file_name="wine.csv",
        goal="Predict the cultivar of each wine from its chemical analysis.",
        about="178 Italian wines from 3 grape cultivars, with 13 chemical measurements.",
        made_up=False,
        credit=WINE_CREDIT,
        make=wine,
    ),
    "delivery": Sample(
        title="Delivery time: made-up demo data (a number)",
        file_name="made_up_delivery_times.csv",
        goal="Predict delivery_minutes for each order.",
        about="800 made-up food deliveries with distance, weather and time of day.",
        made_up=True,
        credit=None,
        make=delivery,
    ),
}
