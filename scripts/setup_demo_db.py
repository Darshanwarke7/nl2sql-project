"""
setup_demo_db.py

Creates app/demo.db from data/schema.sql and populates it with realistic
sample data so generated SQL queries have real results to run against.

Usage:
    python setup_demo_db.py
"""

import sqlite3
import random
from pathlib import Path
from datetime import date, timedelta

ROOT = Path(__file__).parent.parent
SCHEMA_PATH = ROOT / "data" / "schema.sql"
DB_PATH = ROOT / "app" / "demo.db"

random.seed(42)

CITIES = ["Mumbai", "Pune", "Bengaluru", "Delhi", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad"]
FIRST_NAMES = ["Rohan", "Aisha", "Kabir", "Sneha", "Arjun", "Priya", "Vikram", "Neha",
               "Aditya", "Kresha", "Rahul", "Ananya", "Karan", "Divya", "Sameer"]
LAST_NAMES = ["Mehta", "Shah", "Verma", "Iyer", "Reddy", "Kapoor", "Nair", "Joshi", "Rao", "Warke"]

CATEGORIES = ["Electronics", "Home & Kitchen", "Fashion", "Books", "Sports", "Beauty"]

PRODUCTS_BY_CATEGORY = {
    "Electronics": ["Wireless Earbuds", "Smart Watch", "Bluetooth Speaker", "Power Bank 20000mAh", "USB-C Hub"],
    "Home & Kitchen": ["Air Fryer", "Non-stick Pan Set", "Vacuum Flask", "LED Desk Lamp", "Ceramic Dinner Set"],
    "Fashion": ["Cotton Kurta", "Running Shoes", "Denim Jacket", "Leather Wallet", "Sunglasses"],
    "Books": ["Atomic Habits", "Deep Work", "The Alchemist", "Sapiens", "Ikigai"],
    "Sports": ["Yoga Mat", "Cricket Bat", "Resistance Bands", "Badminton Racket", "Football"],
    "Beauty": ["Face Serum", "Sunscreen SPF50", "Lip Balm Pack", "Hair Dryer", "Face Wash"],
}

STATUSES = ["placed", "shipped", "delivered", "cancelled"]


def random_date(start_year=2022, end_year=2025):
    start = date(start_year, 1, 1)
    end = date(end_year, 12, 31)
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, delta))


def build_db():
    ROOT.joinpath("app").mkdir(exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript(SCHEMA_PATH.read_text())

    # Categories
    for i, cat in enumerate(CATEGORIES, start=1):
        cur.execute("INSERT INTO categories (category_id, category_name) VALUES (?, ?)", (i, cat))

    # Products
    product_id = 1
    product_ids_by_category = {}
    for cat_id, cat in enumerate(CATEGORIES, start=1):
        product_ids_by_category[cat_id] = []
        for name in PRODUCTS_BY_CATEGORY[cat]:
            price = round(random.uniform(199, 4999), 2)
            stock = random.randint(0, 200)
            cur.execute(
                "INSERT INTO products (product_id, product_name, category_id, price, stock_qty) VALUES (?, ?, ?, ?, ?)",
                (product_id, name, cat_id, price, stock),
            )
            product_ids_by_category[cat_id].append(product_id)
            product_id += 1

    all_product_ids = [pid for ids in product_ids_by_category.values() for pid in ids]

    # Customers
    num_customers = 60
    for cid in range(1, num_customers + 1):
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        email = name.lower().replace(" ", ".") + f"{cid}@example.com"
        city = random.choice(CITIES)
        signup = random_date(2022, 2024)
        cur.execute(
            "INSERT INTO customers (customer_id, full_name, email, city, signup_date) VALUES (?, ?, ?, ?, ?)",
            (cid, name, email, city, signup.isoformat()),
        )

    # Orders + order_items
    order_id = 1
    order_item_id = 1
    for cid in range(1, num_customers + 1):
        num_orders = random.randint(0, 6)
        for _ in range(num_orders):
            odate = random_date(2023, 2025)
            status = random.choices(STATUSES, weights=[0.15, 0.2, 0.55, 0.1])[0]
            cur.execute(
                "INSERT INTO orders (order_id, customer_id, order_date, status) VALUES (?, ?, ?, ?)",
                (order_id, cid, odate.isoformat(), status),
            )
            num_items = random.randint(1, 5)
            chosen_products = random.sample(all_product_ids, num_items)
            for pid in chosen_products:
                cur.execute("SELECT price FROM products WHERE product_id = ?", (pid,))
                price = cur.fetchone()[0]
                qty = random.randint(1, 4)
                cur.execute(
                    "INSERT INTO order_items (order_item_id, order_id, product_id, quantity, unit_price) VALUES (?, ?, ?, ?, ?)",
                    (order_item_id, order_id, pid, qty, price),
                )
                order_item_id += 1
            order_id += 1

    # Reviews
    review_id = 1
    review_texts = [
        "Great quality, exceeded expectations.",
        "Decent for the price, does the job.",
        "Not what I expected, quality could be better.",
        "Absolutely love it, would buy again.",
        "Average product, delivery was fast though.",
        "Poor packaging, item arrived damaged.",
        "Works well, good value for money.",
    ]
    for _ in range(250):
        pid = random.choice(all_product_ids)
        cid = random.randint(1, num_customers)
        rating = random.choices([1, 2, 3, 4, 5], weights=[0.05, 0.1, 0.2, 0.35, 0.3])[0]
        rdate = random_date(2023, 2025)
        text = random.choice(review_texts)
        cur.execute(
            "INSERT INTO reviews (review_id, product_id, customer_id, rating, review_text, review_date) VALUES (?, ?, ?, ?, ?, ?)",
            (review_id, pid, cid, rating, text, rdate.isoformat()),
        )
        review_id += 1

    conn.commit()
    conn.close()
    print(f"Demo database built at {DB_PATH}")
    print(f"  {num_customers} customers, {len(all_product_ids)} products, "
          f"{order_id - 1} orders, {order_item_id - 1} order items, {review_id - 1} reviews")


if __name__ == "__main__":
    build_db()
