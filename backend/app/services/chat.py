"""Chat service — RAG-backed Q&A over the user's persisted transactions."""

from modules.data_processor import process_data
from modules.insight_generator import chat_with_data, DEFAULT_MODEL
from modules import rag_store


def answer(user_id, question, model, txn_repo, dismissal_repo, years=None) -> str:
    df = txn_repo.load_df(user_id, years)
    if df.empty:
        return "You have no transactions yet. Upload a statement first."

    processed = process_data(df)
    dfp = processed["df"]
    metrics = processed["metrics"]

    # apply this user's dismissals so the anomaly count is correct
    dismissed = dismissal_repo.dismissed_ids(user_id)
    if dismissed:
        dfp.loc[dfp["txn_id"].isin(dismissed), "is_anomaly"] = False
    anomaly_count = int(dfp["is_anomaly"].sum())

    # build a RAG index over the full history (falls back gracefully if the
    # embedding model / vector store is unavailable)
    rag = None
    if rag_store.embeddings_available():
        try:
            rag = rag_store.TransactionRAG().build(dfp)
        except Exception:
            rag = None

    return chat_with_data(
        question=question,
        df=dfp,
        metrics={**metrics, "anomaly_count": anomaly_count},
        model=model or DEFAULT_MODEL,
        rag=rag,
    )
