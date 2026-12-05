# Exercise 2.B (planted error): revenue by channel
# An assistant wrote this code to report revenue by channel. Run it from the chapter
# folder (python3 exercises/ex_2_B_revenue_by_channel.py), then decide whether the
# result can be trusted.
import pandas as pd

orders = pd.read_csv("data/orders_clean.csv")
lines = pd.read_csv("data/order_lines.csv")
order_detail = lines.merge(orders, on="order_id", how="left")
print(order_detail.groupby("channel")["order_total"].sum().round(2))
