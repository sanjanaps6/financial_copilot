"""FastAPI backend integration tests (TestClient + temp SQLite, no network)."""

import io

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.db import Base, get_db
from backend.app.main import app


# ── fixtures ─────────────────────────────────────────────────────────────────
@pytest.fixture()
def client(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path/'api.db'}", connect_args={"check_same_thread": False}
    )
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)

    def _override_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db

    # no network: stub the LLM call and disable RAG embeddings
    from modules import insight_generator, rag_store
    monkeypatch.setattr(insight_generator, "_call_ollama", lambda p, m, max_tokens=400: "STUB ANSWER")
    monkeypatch.setattr(rag_store, "embeddings_available", lambda: False)

    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def _csv(expenses=30, outlier=True) -> bytes:
    lines = ["Date,Category,Amount,Type", "2021-01-01,Salary,80000,Income"]
    cats = ["Food", "Transport", "Groceries", "Utilities"]
    for i in range(expenses):
        amt = 200 + (i % 5) * 60
        lines.append(f"2021-01-{(i % 27)+1:02d},{cats[i % len(cats)]},{amt},Expense")
    if outlier:
        lines.append("2021-01-15,Electronics,55000,Expense")  # clear outlier
    return ("\n".join(lines)).encode()


def _auth(client, username="alice", password="pw123456"):
    client.post("/auth/register", json={"username": username, "password": password})
    tok = client.post(
        "/auth/login", data={"username": username, "password": password}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def _upload(client, headers, data: bytes, name="jan.csv"):
    return client.post(
        "/uploads", headers=headers,
        files=[("files", (name, io.BytesIO(data), "text/csv"))],
    )


# ── tests ────────────────────────────────────────────────────────────────────
def test_register_login_me(client):
    r = client.post("/auth/register", json={"username": "bob", "password": "secret12"})
    assert r.status_code == 201
    # duplicate username rejected
    assert client.post("/auth/register", json={"username": "bob", "password": "x"}).status_code == 400
    # wrong password rejected
    assert client.post("/auth/login", data={"username": "bob", "password": "nope"}).status_code == 401
    tok = client.post("/auth/login", data={"username": "bob", "password": "secret12"}).json()["access_token"]
    me = client.get("/auth/me", headers={"Authorization": f"Bearer {tok}"})
    assert me.status_code == 200 and me.json()["username"] == "bob"


def test_auth_required(client):
    for path in ("/metrics", "/transactions", "/anomalies", "/uploads"):
        assert client.get(path).status_code == 401


def test_upload_persists_accumulates_and_dedups(client):
    h = _auth(client)

    r1 = _upload(client, h, _csv(expenses=30), "jan.csv")
    assert r1.status_code == 201
    total_after_1 = r1.json()["total"]
    assert total_after_1 == 32  # 30 expenses + 1 income + 1 outlier

    # a *different* second file accumulates on top (tracked over time)
    r2 = _upload(client, h, _csv(expenses=20, outlier=False).replace(b"2021-01", b"2021-02"), "feb.csv")
    assert r2.status_code == 201
    assert r2.json()["total"] > total_after_1
    assert r2.json()["added"] == 21  # 20 expenses + 1 income

    # re-uploading the first file adds nothing (dedup by content hash)
    r3 = _upload(client, h, _csv(expenses=30), "jan_again.csv")
    assert r3.json()["added"] == 0

    # metrics reflect the full accumulated history
    m = client.get("/metrics", headers=h).json()
    assert m["num_transactions"] == r2.json()["total"]
    assert m["total_income"] > 0

    # upload history has 3 entries
    hist = client.get("/uploads", headers=h).json()
    assert len(hist) == 3


def test_anomaly_dismiss_flow(client):
    h = _auth(client)
    _upload(client, h, _csv(expenses=30), "jan.csv")

    anoms = client.get("/anomalies", headers=h).json()
    assert len(anoms) >= 1
    before = client.get("/metrics", headers=h).json()["anomaly_count"]

    victim = anoms[0]["txn_id"]
    assert client.post(f"/anomalies/{victim}/dismiss", headers=h).status_code == 204

    after = client.get("/metrics", headers=h).json()["anomaly_count"]
    assert after == before - 1
    assert victim not in {a["txn_id"] for a in client.get("/anomalies", headers=h).json()}

    # undismiss restores it
    assert client.delete(f"/anomalies/{victim}/dismiss", headers=h).status_code == 204
    assert client.get("/metrics", headers=h).json()["anomaly_count"] == before


def test_isolation_between_users(client):
    ha = _auth(client, "user_a", "pwpwpwpw")
    hb = _auth(client, "user_b", "pwpwpwpw")
    _upload(client, ha, _csv(expenses=30), "a.csv")
    # user_b has uploaded nothing
    assert client.get("/metrics", headers=hb).json()["num_transactions"] == 0
    assert client.get("/transactions", headers=hb).json() == []


def test_upload_real_xlsx(client):
    """Uploading a real .xlsx must parse (guards the SpooledTemporaryFile fix)."""
    import pathlib
    xlsx = pathlib.Path(__file__).resolve().parents[1] / "personal finance data.xlsx"
    if not xlsx.exists():
        import pytest
        pytest.skip("dataset not present")
    h = _auth(client, "xlsxuser", "pwpwpwpw")
    r = client.post(
        "/uploads", headers=h,
        files=[("files", ("data.xlsx", xlsx.read_bytes(),
                          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"))],
    )
    assert r.status_code == 201, r.text
    assert r.json()["added"] == 225
    m = client.get("/metrics", headers=h).json()
    assert m["num_transactions"] == 225 and m["total_income"] > 0


def test_scoped_by_year_vs_combined(client):
    """Statements from different years must be viewable per-year and combined,
    regardless of how/when they were uploaded (fixes the dedup-ownership bug)."""
    h = _auth(client, "scopeuser", "pwpwpwpw")

    _upload(client, h, _csv(expenses=30), "y2021.csv")                       # 2021 data
    r2 = _upload(client, h, _csv(expenses=20).replace(b"2021", b"2022"), "y2022.csv")  # 2022 data

    years = client.get("/years", headers=h).json()
    assert set(years) == {2021, 2022}

    m_all = client.get("/metrics", headers=h).json()
    m_2021 = client.get("/metrics", headers=h, params={"years": [2021]}).json()
    m_2022 = client.get("/metrics", headers=h, params={"years": [2022]}).json()

    # each year is a proper subset, and the two years sum to the combined total
    assert m_2021["num_transactions"] < m_all["num_transactions"]
    assert m_2021["num_transactions"] + m_2022["num_transactions"] == m_all["num_transactions"]

    # multi-year selection == combined
    m_both = client.get("/metrics", headers=h, params={"years": [2021, 2022]}).json()
    assert m_both["num_transactions"] == m_all["num_transactions"]

    tx_2021 = client.get("/transactions", headers=h, params={"years": [2021]}).json()
    assert all(t["date"][:4] == "2021" for t in tx_2021)


def test_delete_all_data(client):
    h = _auth(client, "wipeuser", "pwpwpwpw")
    _upload(client, h, _csv(expenses=30), "jan.csv")
    assert client.get("/metrics", headers=h).json()["num_transactions"] > 0
    assert client.delete("/uploads/all", headers=h).status_code == 204
    assert client.get("/metrics", headers=h).json()["num_transactions"] == 0
    assert client.get("/uploads", headers=h).json() == []


def test_chat_history_persists(client):
    h = _auth(client, "histuser", "pwpwpwpw")
    _upload(client, h, _csv(expenses=30), "jan.csv")
    client.post("/chat", headers=h, json={"question": "what is my biggest expense?"})
    client.post("/chat", headers=h, json={"question": "and my savings rate?"})

    hist = client.get("/messages", headers=h).json()
    assert len(hist) == 4                                   # 2 user + 2 assistant
    assert hist[0]["role"] == "user" and hist[1]["role"] == "assistant"

    assert client.delete("/messages", headers=h).status_code == 204
    assert client.get("/messages", headers=h).json() == []


def test_forecast_endpoint(client):
    h = _auth(client, "fcuser", "pwpwpwpw")
    # 12 months of data so the forecaster has a real series
    import io as _io
    lines = ["Date,Category,Amount,Type"]
    for m in range(1, 13):
        lines.append(f"2021-{m:02d}-02,Salary,40000,Income")
        for k in range(6):
            lines.append(f"2021-{m:02d}-{5+k:02d},Food,300,Expense")
    data = ("\n".join(lines)).encode()
    client.post("/uploads", headers=h,
                files=[("files", ("y.csv", _io.BytesIO(data), "text/csv"))])
    fc = client.get("/forecast", headers=h).json()
    assert len(fc["history"]) == 12
    assert len(fc["forecast"]) == 3
    assert fc["next_month_total"] > 0


def test_agent_chat(client, monkeypatch):
    """Agent mode: stub the LLM to call get_metrics, then answer from it.
    The response and the persisted history must both report the tools used."""
    from modules import agent as agent_mod
    state = {"n": 0}
    def fake_ollama(messages, tools, model):
        state["n"] += 1
        if state["n"] == 1:
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"function": {"name": "get_metrics", "arguments": {}}}]}
        return {"role": "assistant", "content": "Based on the tools, income is positive."}
    monkeypatch.setattr(agent_mod, "ollama_chat", fake_ollama)

    h = _auth(client, "agentuser", "pwpwpwpw")
    _upload(client, h, _csv(expenses=30), "jan.csv")
    r = client.post("/chat", headers=h,
                    json={"question": "summarise my finances", "use_agent": True})
    assert r.status_code == 200
    assert "income" in r.json()["answer"].lower()
    assert r.json()["mode"] == "tool_call"
    assert r.json()["tools_used"] == ["get_metrics"]
    assert state["n"] >= 2          # it looped: tool call then final answer

    # persisted history carries the same mode/tools_used
    hist = client.get("/messages", headers=h).json()
    last = hist[-1]
    assert last["mode"] == "tool_call"
    assert last["tools_used"] == "get_metrics"


def test_plain_chat_reports_rag_mode(client):
    """Non-agent chat must be labelled mode='rag' in both the response and history."""
    h = _auth(client, "ragmodeuser", "pwpwpwpw")
    _upload(client, h, _csv(expenses=30), "jan.csv")
    r = client.post("/chat", headers=h, json={"question": "biggest expense?"})
    assert r.status_code == 200
    assert r.json()["mode"] == "rag"
    hist = client.get("/messages", headers=h).json()
    assert hist[-1]["mode"] == "rag"


def test_chat_endpoint(client):
    h = _auth(client)
    _upload(client, h, _csv(expenses=30), "jan.csv")
    r = client.post("/chat", headers=h, json={"question": "what is my biggest expense?"})
    assert r.status_code == 200
    assert r.json()["answer"] == "STUB ANSWER"
    # unauthorised chat blocked
    assert client.post("/chat", json={"question": "hi"}).status_code == 401
