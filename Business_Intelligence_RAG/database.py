import sqlite3
from pathlib import Path

import pandas as pd

DATABASE_PATH = Path("data/business.db")


def get_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DATABASE_PATH)


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS sales (
                order_id INTEGER PRIMARY KEY,
                product TEXT NOT NULL,
                category TEXT,
                quantity INTEGER NOT NULL,
                unit_price REAL NOT NULL,
                region TEXT
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS inventory (
                product TEXT PRIMARY KEY,
                category TEXT,
                stock_quantity INTEGER NOT NULL,
                reorder_level INTEGER NOT NULL,
                supplier TEXT
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS business_knowledge (
                id INTEGER PRIMARY KEY,
                topic TEXT NOT NULL,
                content TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS uploaded_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                uploaded_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)


def migrate_csv_data():
    initialize_database()

    sales = pd.read_csv("data/clean_sales.csv")
    inventory = pd.read_csv("data/inventory.csv")
    knowledge = pd.read_csv("data/business_knowledge.csv")

    with get_connection() as connection:
        sales.to_sql("sales", connection, if_exists="replace", index=False)
        inventory.to_sql("inventory", connection, if_exists="replace", index=False)
        knowledge_reset = knowledge.reset_index(drop=True).reset_index(names="id")
        knowledge_reset.to_sql("business_knowledge", connection, if_exists="replace", index=False)


def load_sales():
    initialize_database()
    with get_connection() as connection:
        return pd.read_sql_query("SELECT * FROM sales", connection)


def load_inventory():
    initialize_database()
    with get_connection() as connection:
        return pd.read_sql_query("SELECT * FROM inventory", connection)


def load_business_knowledge():
    initialize_database()
    with get_connection() as connection:
        return pd.read_sql_query("SELECT topic, content FROM business_knowledge", connection)


def save_uploaded_file(file_name, file_type, file_size, file_path):
    initialize_database()
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO uploaded_files
                (file_name, file_type, file_size, file_path)
            VALUES (?, ?, ?, ?)
            """,
            (file_name, file_type, file_size, file_path)
        )


def load_uploaded_files():
    initialize_database()
    with get_connection() as connection:
        return pd.read_sql_query(
            "SELECT * FROM uploaded_files ORDER BY uploaded_at DESC",
            connection
        )
