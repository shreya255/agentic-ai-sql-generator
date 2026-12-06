"""Business-level descriptions of the schema (a lightweight "semantic layer").

Raw column names are often not enough for an LLM to write the right SQL: it has to know
that *revenue* means line totals net of discount, or that cancelled orders should usually
be excluded. These descriptions are merged into the schema context sent to the model.
In a real deployment this would live next to the warehouse (dbt docs, a data catalog...).
"""

from __future__ import annotations

TABLE_DESCRIPTIONS: dict[str, str] = {
    "departments": "Company departments with location and annual budget.",
    "employees": "Staff members. Each belongs to one department.",
    "customers": "Companies that buy products.",
    "products": "Product catalog. `category` is a free-text category name.",
    "orders": "One row per customer order. Linked to the customer and the sales employee.",
    "order_items": "Order line items: product, quantity, unit price and discount fraction.",
}

COLUMN_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "departments": {"budget": "Annual budget in USD."},
    "employees": {"salary": "Annual salary in USD.", "hire_date": "ISO date (YYYY-MM-DD)."},
    "customers": {"registration_date": "ISO date the customer signed up."},
    "orders": {
        "order_date": "ISO date (YYYY-MM-DD). In SQLite use strftime('%Y', order_date) "
                      "for the year.",
        "total_amount": "Order total in USD, already net of line discounts.",
        "status": "Order lifecycle state.",
        "employee_id": "Sales employee who handled the order.",
    },
    "order_items": {
        "discount": "Fraction between 0 and 0.2 (0.1 = 10% off).",
        "unit_price": "Price per unit at time of order, before discount.",
    },
}

GLOSSARY: dict[str, str] = {
    "revenue": "Exclude cancelled orders (orders.status != 'cancelled'). Order level: "
               "SUM(orders.total_amount). Line level (e.g. per product/category): "
               "SUM(order_items.quantity * order_items.unit_price * (1 - order_items.discount)).",
    "discount given": "SUM(quantity * unit_price * discount) over order_items.",
    "order value": "orders.total_amount.",
    "sales employee": "employees linked to orders through orders.employee_id.",
}
