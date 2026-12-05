# Exercise 2.A (planted error): removing duplicate orders
# An assistant wrote this code to remove duplicate orders. Run it from the chapter
# folder (python3 exercises/ex_2_A_dedup.py), then decide whether the result can be trusted.
import pandas as pd

orders = pd.read_csv("exercises/data/orders_ex_A.csv")
orders_dedup = orders.drop_duplicates(subset=["customer_id", "order_date", "order_total"])
print(len(orders_dedup))
print(round(orders_dedup["order_total"].sum(), 2))
