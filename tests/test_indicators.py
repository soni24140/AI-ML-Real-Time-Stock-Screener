import pandas as pd
from src.indicators import smma, crossover

def test_smma_seed_and_recursive_value():
    s=smma(pd.Series([1.,2.,3.,4.]), 3)
    assert s.iloc[2] == 2
    assert s.iloc[3] == 8/3

def test_crossovers():
    assert crossover(1, 2, 3, 2) == "BUY"
    assert crossover(3, 2, 1, 2) == "SELL"
