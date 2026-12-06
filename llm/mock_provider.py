"""Deterministic, offline stand-in for an LLM.

Used for the demo, unit tests and CI, so the whole pipeline runs without an API key and
gives the same output every time. It is **not** a model: it routes on the ``purpose`` of
each call and uses hand-written rules for the demo schema. Accuracy numbers obtained with
it measure the harness, not a model - use ``LLM_PROVIDER=openai`` for real evaluation.

To make the self-correction loop observable offline, one rule (revenue by category)
deliberately emits a wrong column name on the first attempt. The recovery step then fixes
it with a generic "closest existing identifier" repair, the same way a real model would
use the error message.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

from llm.base import LLMProvider, LLMResponse

_YEAR_RE = re.compile(r"\b(20\d\d)\b")
_DATE_RE = re.compile(r"\b(20\d\d-\d\d-\d\d)\b")
_NUM_RE = re.compile(r"\b(\d[\d,]*)\b")
_TOP_RE = re.compile(r"\b(?:top|first|best)\s+(\d+)\b")

TABLE_WORDS = {
    "departments": ["department", "dept"],
    "employees": ["employee", "staff", "salary", "salaries", "hired", "worker"],
    "customers": ["customer", "client", "country", "countries"],
    "products": ["product", "category", "categories", "price", "item"],
    "orders": ["order", "revenue", "sales", "status"],
    "order_items": ["quantity", "discount", "line item", "units", "sold"],
}
METRIC_WORDS = ["how many", "count", "number", "total", "sum", "average", "avg", "mean",
                "revenue", "top", "most", "least", "max", "min", "list", "show", "which", "find"]


def _has(q: str, *words: str) -> bool:
    return any(w in q for w in words)


def _top_n(q: str, default: int) -> int:
    m = _TOP_RE.search(q)
    return int(m.group(1)) if m else default


@dataclass
class Rule:
    name: str
    match: Callable[[str], bool]
    sql: Callable[[str], str]
    first_attempt_sql: Optional[Callable[[str], str]] = None  # deliberate mistake (demo)


REVENUE_FILTER = "o.status <> 'cancelled'"

RULES: list[Rule] = [
    Rule(
        "revenue_by_category",
        lambda q: "revenue" in q and _has(q, "categor"),
        lambda q: (
            "SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) "
            "AS revenue FROM order_items oi JOIN products p ON p.product_id = oi.product_id "
            f"JOIN orders o ON o.order_id = oi.order_id WHERE {REVENUE_FILTER} "
            "GROUP BY p.category ORDER BY revenue DESC"
        ),
        first_attempt_sql=lambda q: (
            "SELECT p.category_name, "
            "ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue "
            "FROM order_items oi JOIN products p ON p.product_id = oi.product_id "
            f"JOIN orders o ON o.order_id = oi.order_id WHERE {REVENUE_FILTER} "
            "GROUP BY p.category_name ORDER BY revenue DESC"
        ),
    ),
    Rule(
        "monthly_revenue",
        lambda q: "revenue" in q and _has(q, "month"),
        lambda q: (
            "SELECT strftime('%Y-%m', o.order_date) AS month, ROUND(SUM(o.total_amount), 2) "
            f"AS revenue FROM orders o WHERE {REVENUE_FILTER}"
            + (f" AND strftime('%Y', o.order_date) = '{_YEAR_RE.search(q).group(1)}'"
               if _YEAR_RE.search(q) else "")
            + " GROUP BY month ORDER BY month"
        ),
    ),
    Rule(
        "avg_order_value_by_country",
        lambda q: _has(q, "average order value", "avg order value") and _has(q, "countr"),
        lambda q: (
            "SELECT c.country, ROUND(AVG(o.total_amount), 2) AS avg_order_value "
            "FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
            "GROUP BY c.country ORDER BY avg_order_value DESC"
        ),
    ),
    Rule(
        "total_revenue",
        lambda q: "revenue" in q,
        lambda q: (
            f"SELECT ROUND(SUM(o.total_amount), 2) AS total_revenue FROM orders o "
            f"WHERE {REVENUE_FILTER}"
        ),
    ),
    Rule(
        "employees_per_department",
        lambda q: _has(q, "employee", "staff", "headcount") and _has(q, "department")
        and _has(q, "how many", "count", "number", "headcount"),
        lambda q: (
            "SELECT d.department_name, COUNT(e.employee_id) AS employee_count "
            "FROM departments d LEFT JOIN employees e ON e.department_id = d.department_id "
            "GROUP BY d.department_name ORDER BY employee_count DESC"
        ),
    ),
    Rule(
        "avg_salary_per_department",
        lambda q: "salar" in q and _has(q, "average", "avg", "mean") and "department" in q,
        lambda q: (
            "SELECT d.department_name, ROUND(AVG(e.salary), 2) AS avg_salary "
            "FROM employees e JOIN departments d ON d.department_id = e.department_id "
            "GROUP BY d.department_name ORDER BY avg_salary DESC"
        ),
    ),
    Rule(
        "employees_hired_after_with_salary",
        lambda q: _has(q, "hired after", "joined after") and "salary" in q,
        lambda q: (
            "SELECT e.first_name, e.last_name, e.hire_date, e.salary FROM employees e "
            f"WHERE e.hire_date > '{(_DATE_RE.search(q) or _YEAR_RE.search(q)).group(1)}' "
            f"AND e.salary > {_salary_threshold(q)} ORDER BY e.salary DESC"
        ),
    ),
    Rule(
        "top_employee_by_orders",
        lambda q: _has(q, "employee", "sales rep", "salesperson") and _has(q, "most orders",
                                                                           "handled the most"),
        lambda q: (
            "SELECT e.first_name, e.last_name, COUNT(o.order_id) AS orders_handled "
            "FROM employees e JOIN orders o ON o.employee_id = e.employee_id "
            "GROUP BY e.employee_id, e.first_name, e.last_name "
            f"ORDER BY orders_handled DESC, e.employee_id LIMIT {_top_n(q, 1)}"
        ),
    ),
    Rule(
        "top_customers_by_order_count",
        lambda q: "customer" in q and _has(q, "top", "most") and _has(q, "order"),
        lambda q: (
            "SELECT c.customer_name, COUNT(o.order_id) AS order_count FROM customers c "
            "JOIN orders o ON o.customer_id = c.customer_id "
            "GROUP BY c.customer_id, c.customer_name "
            f"ORDER BY order_count DESC, c.customer_name LIMIT {_top_n(q, 5)}"
        ),
    ),
    Rule(
        "orders_per_customer",
        lambda q: _has(q, "orders") and _has(q, "each customer", "per customer"),
        lambda q: (
            "SELECT c.customer_name, COUNT(o.order_id) AS order_count FROM customers c "
            "LEFT JOIN orders o ON o.customer_id = c.customer_id "
            "GROUP BY c.customer_id, c.customer_name ORDER BY order_count DESC"
        ),
    ),
    Rule(
        "orders_in_year",
        lambda q: "order" in q and bool(_YEAR_RE.search(q)) and _has(q, "how many", "count",
                                                                       "number"),
        lambda q: (
            "SELECT COUNT(*) AS order_count FROM orders "
            f"WHERE strftime('%Y', order_date) = '{_YEAR_RE.search(q).group(1)}'"
        ),
    ),
    Rule(
        "orders_by_status",
        lambda q: "order" in q and "status" in q,
        lambda q: (
            "SELECT status, COUNT(*) AS order_count FROM orders GROUP BY status "
            "ORDER BY order_count DESC"
        ),
    ),
    Rule(
        "never_ordered_products",
        lambda q: "product" in q and _has(q, "never", "not been", "no orders"),
        lambda q: (
            "SELECT p.product_name FROM products p WHERE NOT EXISTS "
            "(SELECT 1 FROM order_items oi WHERE oi.product_id = p.product_id) "
            "ORDER BY p.product_name"
        ),
    ),
    Rule(
        "top_products_by_quantity",
        lambda q: "product" in q and _has(q, "quantity", "units", "sold", "best-selling",
                                          "best selling"),
        lambda q: (
            "SELECT p.product_name, SUM(oi.quantity) AS units_sold FROM order_items oi "
            "JOIN products p ON p.product_id = oi.product_id GROUP BY p.product_id, p.product_name "
            f"ORDER BY units_sold DESC, p.product_name LIMIT {_top_n(q, 5)}"
        ),
    ),
    Rule(
        "total_discount",
        lambda q: "discount" in q,
        lambda q: (
            "SELECT ROUND(SUM(oi.quantity * oi.unit_price * oi.discount), 2) AS total_discount "
            "FROM order_items oi"
        ),
    ),
    Rule(
        "avg_price_by_category",
        lambda q: _has(q, "categor") and "price" in q,
        lambda q: (
            "SELECT category, COUNT(*) AS product_count, ROUND(AVG(price), 2) AS avg_price "
            "FROM products GROUP BY category ORDER BY avg_price DESC"
        ),
    ),
    Rule(
        "country_most_customers",
        lambda q: "countr" in q and "customer" in q,
        lambda q: (
            "SELECT country, COUNT(*) AS customer_count FROM customers GROUP BY country "
            "ORDER BY customer_count DESC, country"
            + (" LIMIT 1" if _has(q, "most", "which country") else "")
        ),
    ),
    Rule(
        "count_customers",
        lambda q: "customer" in q and _has(q, "how many", "count", "number of"),
        lambda q: "SELECT COUNT(*) AS customer_count FROM customers",
    ),
    Rule(
        "count_employees",
        lambda q: "employee" in q and _has(q, "how many", "count", "number of"),
        lambda q: "SELECT COUNT(*) AS employee_count FROM employees",
    ),
    Rule(
        "count_orders",
        lambda q: "order" in q and _has(q, "how many", "count", "number of"),
        lambda q: "SELECT COUNT(*) AS order_count FROM orders",
    ),
    Rule(
        "average_salary",
        lambda q: "salar" in q and _has(q, "average", "avg", "mean"),
        lambda q: "SELECT ROUND(AVG(salary), 2) AS avg_salary FROM employees",
    ),
]


def _salary_threshold(q: str) -> int:
    after = q.split("salary", 1)[1] if "salary" in q else q
    m = _NUM_RE.search(after)
    return int(m.group(1).replace(",", "")) if m else 0


def _question(prompt: str) -> str:
    matches = re.findall(r"^Question:\s*(.+)$", prompt, re.MULTILINE)
    return matches[-1].strip() if matches else prompt.strip()


def _entities(q: str) -> list[str]:
    return [t for t, words in TABLE_WORDS.items() if any(w in q for w in words)]


def _schema_tables(prompt: str) -> dict[str, list[str]]:
    """Parse the rendered schema (``TABLE x`` / ``  col TYPE``) out of a prompt."""
    tables: dict[str, list[str]] = {}
    current: Optional[str] = None
    for line in prompt.splitlines():
        if line.startswith("TABLE "):
            current = line.split()[1]
            tables[current] = []
        elif current and line.startswith("  ") and line.strip():
            tables[current].append(line.split()[0])
        elif not line.strip():
            current = None
    return tables


class MockLLMProvider(LLMProvider):
    def name(self) -> str:
        return "mock"

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        purpose = kwargs.get("purpose", "")
        handler = getattr(self, f"_{purpose}", None)
        payload = handler(prompt) if handler else {"result": "ok"}
        content = json.dumps(payload, default=str)
        # Rough token estimate (~4 chars/token) so usage accounting is exercised offline.
        return LLMResponse(
            content=content,
            model="mock",
            prompt_tokens=(len(prompt) + len(system_prompt or "")) // 4,
            completion_tokens=len(content) // 4,
        )

    # --- one handler per agent role -------------------------------------------------

    def _intent(self, prompt: str) -> dict[str, Any]:
        q = _question(prompt).lower()
        entities = _entities(q)
        metrics = [w for w in METRIC_WORDS if w in q]
        has_history = "Earlier questions" in prompt
        ambiguous = not entities and not has_history
        return {
            "entities": entities,
            "metrics": metrics,
            "filters": [],
            "aggregations": [a for a in ("COUNT", "SUM", "AVG") if a.lower() in q],
            "time_constraints": _YEAR_RE.findall(q),
            "join_hints": [],
            "is_ambiguous": ambiguous,
            "ambiguity_reasons": ["No known business entity mentioned"] if ambiguous else [],
            "clarification_questions": (
                ["Which data are you interested in (employees, customers, orders, products)?",
                 "Which metric should I compute?"] if ambiguous else []
            ),
        }

    def _plan(self, prompt: str) -> dict[str, Any]:
        q = _question(prompt).lower()
        return {
            "strategy": "single_query",
            "sub_plans": [{"description": "Answer with one SQL query",
                           "tables_involved": _entities(q), "depends_on": []}],
            "reasoning": "The question can be answered with joins and aggregation.",
            "estimated_complexity": "medium" if len(_entities(q)) > 1 else "low",
        }

    def _generate(self, prompt: str) -> dict[str, Any]:
        q = _question(prompt).lower()
        is_retry = "Previous attempts that FAILED" in prompt
        for rule in RULES:
            if rule.match(q):
                builder = rule.first_attempt_sql if (rule.first_attempt_sql and not is_retry) \
                    else rule.sql
                return {"sql": builder(q), "reasoning": f"mock rule: {rule.name}"}
        entities = _entities(q)
        if entities:
            return {"sql": f"SELECT * FROM {entities[0]} LIMIT 10",
                    "reasoning": "mock fallback: preview of the most relevant table"}
        return {"sql": None, "reasoning": "mock cannot answer this question"}

    def _validate(self, prompt: str) -> dict[str, Any]:
        return {"is_valid": True, "issues": [], "corrected_sql": None}

    def _verify(self, prompt: str) -> dict[str, Any]:
        m = re.search(r"Result: (\d+) rows", prompt)
        rows = int(m.group(1)) if m else 0
        return {"is_verified": True, "confidence": 0.9 if rows else 0.7, "issues": []}

    def _recover(self, prompt: str) -> dict[str, Any]:
        sql_m = re.search(r"Failed SQL:\n(.*?)\n\nError", prompt, re.DOTALL)
        err_m = re.search(r"\nError \([^)]*\): (.*?)\n\nSchema:", prompt, re.DOTALL)
        if not sql_m or not err_m:
            return {"root_cause": "unparseable", "corrected_sql": None, "explanation": ""}
        sql, error = sql_m.group(1).strip(), err_m.group(1)
        schema = _schema_tables(prompt)
        bad = re.search(
            r"(?:Unknown column:|no such column:|Column ')\s*(?:\w+\.)?([A-Za-z_]\w*)", error
        )
        if bad:
            name = bad.group(1)
            columns = sorted({c for cols in schema.values() for c in cols})
            match = difflib.get_close_matches(name, columns, n=1, cutoff=0.5)
            if match:
                fixed = re.sub(rf"\b{re.escape(name)}\b", match[0], sql)
                return {"root_cause": f"Column '{name}' does not exist; closest is '{match[0]}'",
                        "corrected_sql": fixed, "explanation": "Replaced unknown column"}
        bad_table = re.search(r"(?:Unknown table:|no such table:)\s*(\w+)", error)
        if bad_table:
            match = difflib.get_close_matches(bad_table.group(1), list(schema), n=1, cutoff=0.5)
            if match:
                fixed = re.sub(rf"\b{re.escape(bad_table.group(1))}\b", match[0], sql)
                return {"root_cause": f"Table '{bad_table.group(1)}' does not exist",
                        "corrected_sql": fixed, "explanation": "Replaced unknown table"}
        return {"root_cause": f"Could not repair: {error}", "corrected_sql": None,
                "explanation": ""}

    def _synthesize(self, prompt: str) -> dict[str, Any]:
        m = re.search(r"Results[^:]*: (\[.*\])\s*$", prompt, re.DOTALL)
        rows = json.loads(m.group(1)) if m else []
        return {"answer": _describe_rows(rows), "confidence": 0.85, "caveats": []}


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:,.2f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _describe_rows(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No matching rows were found."
    def row_text(r: dict[str, Any]) -> str:
        return ", ".join(f"{k.replace('_', ' ')} {_fmt(v)}" for k, v in r.items())
    if len(rows) == 1:
        text = row_text(rows[0])
        return text[:1].upper() + text[1:] + "."
    head = "; ".join(row_text(r) for r in rows[:3])
    more = f" (and {len(rows) - 3} more)" if len(rows) > 3 else ""
    return f"Found {len(rows)} results. Top: {head}{more}."
