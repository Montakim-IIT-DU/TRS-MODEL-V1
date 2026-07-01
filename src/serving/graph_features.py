"""
Stage 8 — Customer transaction-graph feature batch job.

out_degree/in_degree/pagerank/betweenness/clustering were always 0 at serving
time because CustomerHistoryCache had no graph topology to draw from — Redis
only stored per-customer rolling counts, not a network view of transactions.
This module builds a directed customer -> counterparty transaction graph from
historical data, computes per-node centrality features, and pushes them into
Redis so CustomerHistoryCache.get() returns real values instead of permanent
zeros (build_single() in src/features/engineer.py already knows how to use
them — it was only ever missing a populated cache to read from).

Run periodically (nightly cron) via training/graph_refresh.py.
"""
import pandas as pd
import networkx as nx
from loguru import logger

HIGH_RISK_COUNTRY_RISK = 0.7

# Exact betweenness centrality is O(V*E) — infeasible on large graphs.
# Above this many nodes, approximate via k-sample (standard NetworkX practice).
APPROX_BETWEENNESS_NODE_THRESHOLD = 2000
APPROX_BETWEENNESS_SAMPLES = 500


def build_transaction_graph(df: pd.DataFrame) -> nx.DiGraph:
    """Build a directed customer -> counterparty graph from transaction rows.
    df must contain customer_id, counterparty_id, and (optionally)
    counterparty_country_risk."""
    graph = nx.DiGraph()
    has_risk = "counterparty_country_risk" in df.columns
    customers = df["customer_id"].astype(str).values
    counterparties = df["counterparty_id"].astype(str).values
    risks = df["counterparty_country_risk"].values if has_risk else None

    for i in range(len(df)):
        cust, cp = customers[i], counterparties[i]
        risk = float(risks[i]) if has_risk else 0.0
        if graph.has_edge(cust, cp):
            graph[cust][cp]["weight"] += 1
            graph[cust][cp]["risk"] = max(graph[cust][cp]["risk"], risk)
        else:
            graph.add_edge(cust, cp, weight=1, risk=risk)
    return graph


def compute_graph_features(graph: nx.DiGraph) -> dict[str, dict]:
    """Compute per-node graph features for every node in the graph."""
    n_nodes = graph.number_of_nodes()
    logger.info(f"Computing graph features for {n_nodes:,} nodes, {graph.number_of_edges():,} edges")
    if n_nodes == 0:
        return {}

    pagerank = nx.pagerank(graph, weight="weight")

    undirected = graph.to_undirected()
    if n_nodes > APPROX_BETWEENNESS_NODE_THRESHOLD:
        betweenness = nx.betweenness_centrality(
            undirected, k=min(APPROX_BETWEENNESS_SAMPLES, n_nodes), normalized=True, seed=42
        )
    else:
        betweenness = nx.betweenness_centrality(undirected, normalized=True)

    clustering = nx.clustering(undirected)

    features: dict[str, dict] = {}
    for node in graph.nodes():
        high_risk_neighbours = sum(
            1 for _, _, data in graph.out_edges(node, data=True)
            if data.get("risk", 0.0) >= HIGH_RISK_COUNTRY_RISK
        )
        features[node] = {
            "out_degree": float(graph.out_degree(node)),
            "in_degree": float(graph.in_degree(node)),
            "pagerank": float(pagerank.get(node, 0.0)),
            "betweenness": float(betweenness.get(node, 0.0)),
            "clustering": float(clustering.get(node, 0.0)),
            "high_risk_neighbours": high_risk_neighbours,
        }
    return features


def refresh_graph_cache(cfg: dict, cache=None) -> int:
    """Rebuild the transaction graph from historical data and push per-customer
    features into Redis. Returns the number of customers updated.

    Source data: the historical labelled dataset (cfg.paths.raw_data). The
    live trs_scores table does not currently store counterparty_id/amount, so
    it cannot be used to rebuild graph topology — once a transaction-level
    feed becomes available this function can be repointed at it without
    changing the cache-write side.
    """
    from src.serving.redis_cache import CustomerHistoryCache

    raw_path = cfg["paths"]["raw_data"]
    logger.info(f"Loading transactions for graph refresh: {raw_path}")
    df = pd.read_parquet(
        raw_path, columns=["customer_id", "counterparty_id", "counterparty_country_risk"]
    )

    graph = build_transaction_graph(df)
    features = compute_graph_features(graph)

    cache = cache or CustomerHistoryCache(cfg)
    for customer_id, feats in features.items():
        cache.set_graph_features(customer_id, feats)

    logger.success(f"Graph feature cache refreshed for {len(features):,} customers")
    return len(features)
