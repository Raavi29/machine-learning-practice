"""
Synthetic datasets for the Machine Learning course.

The three Tutedude datasets (Food_Delivery_Time_Prediction.csv,
Global_Pollution_Analysis.csv, deforestation_dataset.csv) are provided inside
the course on Google Drive. They are Tutedude's material, so this repo does NOT
redistribute them. Instead each generator below produces data with the SAME
column names and realistic ranges, using a fixed seed, so every script runs and
every test passes offline.

To use the REAL data: download the CSV from the link in the course, drop it in
machine-learning/data/, and call pandas.read_csv(...) instead of the generator.
The columns line up, so nothing else changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Food delivery  (target: Delivery_Time; binary target: Delayed)
# --------------------------------------------------------------------------- #
def food_delivery(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    weather = rng.choice(["Sunny", "Cloudy", "Rainy", "Foggy"], n,
                          p=[0.4, 0.3, 0.2, 0.1])
    traffic = rng.choice(["Low", "Medium", "High"], n, p=[0.35, 0.4, 0.25])
    priority = rng.choice(["Low", "Medium", "High"], n)
    order_time = rng.choice(["Morning", "Afternoon", "Evening", "Night"], n)
    vehicle = rng.choice(["Bike", "Scooter", "Car"], n, p=[0.5, 0.3, 0.2])
    distance = rng.uniform(0.5, 25, n)
    experience = rng.integers(1, 10, n)
    rest_rating = rng.uniform(3.0, 5.0, n).round(1)
    cust_rating = rng.uniform(2.5, 5.0, n).round(1)
    order_cost = rng.uniform(100, 1500, n).round(2)

    # Delivery time grows with distance, traffic and bad weather; experience
    # shaves a little off. Plus noise.
    traffic_penalty = np.select(
        [traffic == "Low", traffic == "Medium", traffic == "High"],
        [0, 8, 18])
    weather_penalty = np.select(
        [weather == "Sunny", weather == "Cloudy", weather == "Rainy", weather == "Foggy"],
        [0, 3, 10, 14])
    delivery_time = (
        8 + 1.6 * distance + traffic_penalty + weather_penalty
        - 0.8 * experience + rng.normal(0, 4, n)
    ).clip(5, None).round(2)

    tip = (order_cost * 0.05 + rng.normal(0, 10, n)).clip(0, None).round(2)

    df = pd.DataFrame({
        "Order_ID": [f"ORD{i:04d}" for i in range(1, n + 1)],
        "Distance": distance.round(2),
        "Weather_Conditions": weather,
        "Traffic_Conditions": traffic,
        "Delivery_Person_Experience": experience,
        "Order_Priority": priority,
        "Order_Time": order_time,
        "Vehicle_Type": vehicle,
        "Restaurant_Rating": rest_rating,
        "Customer_Rating": cust_rating,
        "Delivery_Time": delivery_time,
        "Order_Cost": order_cost,
        "Tip_Amount": tip,
    })
    # "Delayed" (1) if slower than the median delivery, else "Fast" (0).
    df["Delayed"] = (df["Delivery_Time"] > df["Delivery_Time"].median()).astype(int)
    return df


# --------------------------------------------------------------------------- #
# Global pollution  (target: Energy_Recovered; class target: Severity)
# --------------------------------------------------------------------------- #
def global_pollution(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    air = rng.uniform(20, 300, n)
    water = rng.uniform(20, 200, n)
    soil = rng.uniform(20, 200, n)
    industrial_waste = rng.uniform(1000, 100000, n)
    co2 = rng.uniform(1, 12, n)
    renewable = rng.uniform(5, 60, n)
    plastic = rng.uniform(5000, 50000, n)
    energy_per_capita = rng.uniform(2, 20, n)
    population = rng.uniform(1, 150, n)
    gdp_per_capita = rng.uniform(1000, 60000, n)
    year = rng.integers(2000, 2021, n)

    # Energy recovered rises with industrial waste and renewable share.
    energy_recovered = (
        0.002 * industrial_waste + 5 * renewable + 10 * co2 + rng.normal(0, 30, n)
    ).clip(0, None).round(2)

    df = pd.DataFrame({
        "Country": rng.choice(["India", "USA", "China", "Brazil", "Germany",
                               "Japan", "Nigeria", "Canada"], n),
        "Year": year,
        "Air_Pollution_Index": air.round(2),
        "Water_Pollution_Index": water.round(2),
        "Soil_Pollution_Index": soil.round(2),
        "Industrial_Waste_tons": industrial_waste.round(2),
        "Energy_Recovered_GWh": energy_recovered,
        "CO2_Emissions_MT": co2.round(2),
        "Renewable_Energy_pct": renewable.round(2),
        "Plastic_Waste_tons": plastic.round(2),
        "Energy_Consumption_Per_Capita_MWh": energy_per_capita.round(2),
        "Population_millions": population.round(2),
        "GDP_Per_Capita_USD": gdp_per_capita.round(2),
    })
    # Severity comes from a COMPOSITE of several pollution indices (air, water,
    # soil, CO2), not just one column. That way a classifier can still recover
    # it from the other features even when we drop the air index, which makes
    # it a meaningful classification exercise rather than reading one column back.
    def _z(x):
        return (x - x.mean()) / x.std()
    score = (_z(df["Air_Pollution_Index"]) + _z(df["Water_Pollution_Index"])
             + _z(df["Soil_Pollution_Index"]) + _z(df["CO2_Emissions_MT"]))
    df["Severity"] = pd.qcut(score, q=3, labels=["Low", "Medium", "High"])
    return df


# --------------------------------------------------------------------------- #
# Deforestation  (target: Forest_Loss_Area_km2)  -- used for SVM
# --------------------------------------------------------------------------- #
def deforestation(n: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    co2 = rng.uniform(50, 500, n)
    rainfall = rng.uniform(500, 3000, n)
    population = rng.uniform(1e6, 1.2e8, n)
    gdp = rng.uniform(50, 3000, n)
    agri = rng.uniform(10, 70, n)
    policy = rng.integers(1, 6, n)              # strictness 1..5
    corruption = rng.uniform(1, 10, n)
    aid = rng.uniform(10, 500, n)
    illegal = rng.integers(10, 500, n)
    protected = rng.uniform(1, 30, n)

    # More agriculture, population, CO2 and illegal lumbering -> more loss;
    # stricter policy and more protected area -> less loss.
    forest_loss = (
        3 * agri + 0.00001 * population + 1.5 * co2 / 10
        + 2 * illegal / 10 - 120 * policy - 10 * protected
        + rng.normal(0, 50, n)
    ).clip(0, None).round(0)

    return pd.DataFrame({
        "Country": rng.choice(["Brazil", "Indonesia", "Congo", "Peru", "India"], n),
        "Year": rng.integers(1990, 2021, n),
        "Forest_Loss_Area_km2": forest_loss,
        "Tree_Cover_Loss_percent": rng.uniform(1, 15, n).round(2),
        "CO2_Emission_mt": co2.round(0),
        "Rainfall_mm": rainfall.round(1),
        "Population": population.round(0),
        "GDP_Billion_USD": gdp.round(1),
        "Agriculture_Land_Percent": agri.round(2),
        "Deforestation_Policy_Strictness": policy,
        "Corruption_Index": corruption.round(2),
        "International_Aid_Million_USD": aid.round(0),
        "Illegal_Lumbering_Incidents": illegal,
        "Protected_Areas_Percent": protected.round(2),
    })
