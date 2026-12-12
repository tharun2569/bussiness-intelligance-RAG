
import pandas as pd

from database import load_sales


def load_sales_data():
    """Load sales data from the SQLite database."""
    return load_sales()


def calculate_total_revenue():
    """Calculate total sales revenue."""
    df = load_sales_data()

    df["revenue"] = df["quantity"] * df["unit_price"]

    return df["revenue"].sum()


def calculate_total_orders():
    """Count total orders."""
    df = load_sales_data()

    return df["order_id"].nunique()


def calculate_total_quantity():
    """Calculate total quantity sold."""
    df = load_sales_data()

    return df["quantity"].sum()
