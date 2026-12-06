from agents.schema_agent import discover_schema, link_schema, render_schema
from state.memory import schema_cache


def _table(name: str, cols: list[str], fks: list[str] | None = None) -> dict:
    return {
        "table": name,
        "description": "",
        "columns": [{"name": c, "type": "TEXT"} for c in cols],
        "foreign_keys": [{"columns": [f"{r}_id"], "referred_table": r,
                          "references": f"{r}(id)"} for r in (fks or [])],
    }


def test_discover_schema_uses_cache() -> None:
    schema_cache.invalidate()
    first, hit1 = discover_schema()
    second, hit2 = discover_schema()
    assert (hit1, hit2) == (False, True)
    assert first == second and "orders" in first


def test_small_schemas_send_every_table() -> None:
    schema, _ = discover_schema()
    assert link_schema("anything", schema, max_tables=8) == sorted(schema)


def test_linking_picks_relevant_tables_and_fk_neighbours() -> None:
    schema = {f"noise_{i}": _table(f"noise_{i}", ["foo", "bar"]) for i in range(20)}
    schema["invoices"] = _table("invoices", ["invoice_id", "amount", "vendor_id"], ["vendors"])
    schema["vendors"] = _table("vendors", ["vendor_id", "name"])
    linked = link_schema("total invoice amount", schema, max_tables=4)
    assert "invoices" in linked
    assert "vendors" in linked  # pulled in through the foreign key
    assert not any(t.startswith("noise") for t in linked)


def test_render_schema_is_compact_and_annotated() -> None:
    schema, _ = discover_schema()
    text = render_schema(schema, ["orders"])
    assert text.startswith("TABLE orders")
    assert "customer_id INTEGER -> customers(customer_id)" in text
    assert "'cancelled'" in text  # low-cardinality values are listed
    assert "employees" not in text.split("\n")[0]
