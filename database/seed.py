"""Create and seed the demo database.

Seeding uses a fixed RNG seed so the data - and therefore benchmark gold answers - are
reproducible across machines.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

from sqlalchemy.orm import Session

from database.engine import get_admin_engine
from database.models import Base, Customer, Department, Employee, Order, OrderItem, Product

SEED = 42

FIRST_NAMES = [
    "Aarav", "Maya", "Liam", "Sofia", "Noah", "Priya", "Ethan", "Chloe", "Lucas", "Aisha",
    "Mateo", "Hana", "Oliver", "Zara", "James", "Mei", "Arjun", "Emma", "Leo", "Fatima",
]
LAST_NAMES = [
    "Sharma", "Chen", "Garcia", "Smith", "Kim", "Patel", "Müller", "Rossi", "Nguyen", "Brown",
    "Khan", "Silva", "Tanaka", "Johnson", "Reddy", "Lopez", "Ivanova", "Wilson", "Ali", "Cohen",
]
COMPANY_WORDS = [
    "Apex", "Blue", "Nova", "Summit", "Bright", "Iron", "Green", "Pixel", "Quantum", "Silver",
    "Harbor", "Atlas", "Cedar", "Vertex", "Orbit",
]
COMPANY_SUFFIXES = ["Labs", "Retail", "Systems", "Trading", "Group", "Partners", "Goods", "Co"]
LOCATIONS = [
    ("New York", "USA"), ("San Francisco", "USA"), ("London", "UK"), ("Tokyo", "Japan"),
    ("Berlin", "Germany"), ("Sydney", "Australia"), ("Toronto", "Canada"), ("Mumbai", "India"),
    ("Hyderabad", "India"),
]
PRODUCTS = {
    "Electronics": ["Wireless Earbuds", "4K Monitor", "Smartwatch", "Bluetooth Speaker",
                    "USB-C Hub", "Webcam HD"],
    "Clothing": ["Running Shoes", "Rain Jacket", "Wool Sweater", "Denim Jeans", "Cotton T-Shirt"],
    "Books": ["Designing Data Systems", "SQL Cookbook", "Clean Architecture", "The Pragmatic Coder",
              "Deep Learning Basics"],
    "Software": ["Cloud Backup (1yr)", "Antivirus Pro", "Photo Editor", "Project Planner"],
    "Hardware": ["Mechanical Keyboard", "Ergonomic Mouse", "NVMe SSD 1TB", "Laptop Stand",
                 "Docking Station"],
    "Food": ["Organic Coffee Beans", "Green Tea Box", "Protein Bars", "Dark Chocolate"],
}
DEPARTMENTS = [
    ("Engineering", "San Francisco", 5_000_000),
    ("Sales", "New York", 3_000_000),
    ("Marketing", "London", 2_000_000),
    ("HR", "New York", 1_000_000),
    ("Finance", "Toronto", 1_500_000),
]
TITLES = {
    "Engineering": ["Software Engineer", "Senior Engineer", "Engineering Manager", "Data Engineer"],
    "Sales": ["Account Executive", "Sales Manager", "Sales Representative"],
    "Marketing": ["Marketing Specialist", "Content Lead", "Marketing Manager"],
    "HR": ["HR Generalist", "Recruiter", "HR Manager"],
    "Finance": ["Financial Analyst", "Accountant", "Finance Director"],
}
ORDER_STATUSES = ["pending", "shipped", "delivered", "cancelled"]
STATUS_WEIGHTS = [0.15, 0.25, 0.5, 0.1]


def create_tables() -> None:
    Base.metadata.create_all(get_admin_engine())


def drop_tables() -> None:
    Base.metadata.drop_all(get_admin_engine())


def seed_database(reset: bool = False) -> bool:
    """Create the schema and load demo data. Returns True if data was inserted."""
    if reset:
        drop_tables()
    create_tables()
    rng = random.Random(SEED)

    with Session(get_admin_engine()) as session:
        if session.query(Department).count() > 0:
            return False

        departments = [
            Department(department_name=n, location=loc, budget=float(b))
            for n, loc, b in DEPARTMENTS
        ]
        session.add_all(departments)
        session.flush()

        employees = []
        for i in range(50):
            dept = rng.choice(departments)
            first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
            employees.append(Employee(
                first_name=first,
                last_name=last,
                email=f"{first.lower()}.{last.lower()}{i}@company.com",
                department_id=dept.department_id,
                hire_date=date(2018, 1, 1) + timedelta(days=rng.randint(0, 2400)),
                salary=float(rng.randrange(55_000, 180_000, 500)),
                job_title=rng.choice(TITLES[dept.department_name]),
            ))
        session.add_all(employees)
        session.flush()

        customers = []
        for i in range(100):
            city, country = rng.choice(LOCATIONS)
            name = f"{rng.choice(COMPANY_WORDS)} {rng.choice(COMPANY_SUFFIXES)} {i + 1}"
            customers.append(Customer(
                customer_name=name,
                email=f"contact{i + 1}@customer{i + 1}.example.com",
                phone=f"+1-555-{rng.randint(1000, 9999)}",
                city=city,
                country=country,
                registration_date=date(2021, 1, 1) + timedelta(days=rng.randint(0, 1100)),
            ))
        session.add_all(customers)
        session.flush()

        products = []
        for category, names in PRODUCTS.items():
            for name in names:
                products.append(Product(
                    product_name=name,
                    category=category,
                    price=round(rng.uniform(8.0, 650.0), 2),
                    stock_quantity=rng.randint(0, 500),
                ))
        session.add_all(products)
        session.flush()

        # Leave a few products unordered so "never ordered" questions have an answer.
        orderable = products[:-3]
        sales_staff = [e for e in employees if e.department_id == departments[1].department_id]
        orders = []
        for _ in range(200):
            orders.append(Order(
                customer_id=rng.choice(customers).customer_id,
                employee_id=rng.choice(sales_staff or employees).employee_id,
                order_date=date(2023, 1, 1) + timedelta(days=rng.randint(0, 729)),
                total_amount=0.0,
                status=rng.choices(ORDER_STATUSES, weights=STATUS_WEIGHTS)[0],
            ))
        session.add_all(orders)
        session.flush()

        for order in orders:
            total = 0.0
            for prod in rng.sample(orderable, rng.randint(1, 5)):
                qty = rng.randint(1, 10)
                discount = rng.choice([0.0, 0.0, 0.05, 0.1, 0.15, 0.2])
                total += qty * prod.price * (1 - discount)
                session.add(OrderItem(
                    order_id=order.order_id,
                    product_id=prod.product_id,
                    quantity=qty,
                    unit_price=prod.price,
                    discount=discount,
                ))
            order.total_amount = round(total, 2)

        session.commit()
    return True
