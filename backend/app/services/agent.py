"""Agent service — exposes the user's financial data to the LLM as tools."""

from modules.agent import run_agent
from modules.insight_generator import DEFAULT_MODEL
from . import analytics, chat, forecast


# ── OpenAI-style tool schemas ────────────────────────────────────────────────
def _tool(name, description, properties=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object",
                       "properties": properties or {},
                       "required": required or []}}}

_YEARS = {"years": {"type": "array", "items": {"type": "integer"},
                    "description": "Optional list of years to scope to."}}

TOOLS = [
    _tool("get_metrics",
          "Totals for the user's finances: income, expenses, net savings, savings "
          "rate, top expense category, transaction count, anomaly count.", _YEARS),
    _tool("get_anomalies",
          "List the transactions flagged as anomalous (unusual spending).", _YEARS),
    _tool("filter_transactions",
          "Look up transactions, optionally filtered by category and amount range.",
          {"category": {"type": "string"},
           "min_amount": {"type": "number"},
           "max_amount": {"type": "number"},
           "limit": {"type": "integer", "description": "Max rows (default 20)."},
           **_YEARS}),
    _tool("compare_periods",
          "Compare total income/expenses/savings between two years.",
          {"year_a": {"type": "integer"}, "year_b": {"type": "integer"}},
          ["year_a", "year_b"]),
    _tool("forecast",
          "Forecast expenses for the next months (trend + seasonal average).",
          {"horizon": {"type": "integer", "description": "Months ahead (default 3)."},
           **_YEARS}),
]


def answer(user_id, question, model, txn_repo, dismissal_repo, years=None) -> dict:
    """Run the tool-calling agent; fall back to RAG chat on any failure.
    Returns {"answer": str, "mode": str, "tools_used": list[str]} — mode is
    'tool_call' | 'direct' | 'fallback'. See modules.agent.run_agent."""

    def _metrics(yr):
        return analytics.metrics_for_user(user_id, txn_repo, dismissal_repo, yr)

    def dispatch(name, args):
        yr = args.get("years") or years
        if name == "get_metrics":
            return _metrics(yr)
        if name == "get_anomalies":
            return analytics.anomalies_for_user(user_id, txn_repo, dismissal_repo, yr)[:15]
        if name == "forecast":
            return forecast.forecast_for_user(user_id, txn_repo, yr,
                                              int(args.get("horizon", 3)))
        if name == "compare_periods":
            a, b = int(args["year_a"]), int(args["year_b"])
            ma, mb = _metrics([a]), _metrics([b])
            return {
                "year_a": a, "year_b": b,
                "income_change": ma["total_income"] - mb["total_income"],
                "expense_change": ma["total_expenses"] - mb["total_expenses"],
                "savings_rate_a": ma["savings_rate"], "savings_rate_b": mb["savings_rate"],
                "year_a_metrics": ma, "year_b_metrics": mb,
            }
        if name == "filter_transactions":
            df = txn_repo.load_df(user_id, args.get("years") or years)
            if df.empty:
                return []
            df = df.copy()
            df["abs_amount"] = df["amount"].abs()
            if args.get("category"):
                df = df[df["category"].str.lower() == str(args["category"]).lower()]
            if args.get("min_amount") is not None:
                df = df[df["abs_amount"] >= float(args["min_amount"])]
            if args.get("max_amount") is not None:
                df = df[df["abs_amount"] <= float(args["max_amount"])]
            df = df.sort_values("abs_amount", ascending=False).head(int(args.get("limit", 20)))
            return [{"date": str(r.date)[:10], "category": r.category,
                     "amount": float(r.abs_amount), "type": r.transaction_type}
                    for r in df.itertuples()]
        return {"error": f"unknown tool {name}"}

    def rag_fallback(q):
        return chat.answer(user_id, q, model, txn_repo, dismissal_repo, years)

    return run_agent(
        question=question, tools=TOOLS, dispatch=dispatch,
        model=model or DEFAULT_MODEL, rag_fallback=rag_fallback,
    )
