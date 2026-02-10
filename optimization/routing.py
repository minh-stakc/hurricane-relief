"""
Delivery routing engine using NetworkX.

Builds a weighted directed graph from the road-segment table and provides:
  - Shortest-path computation (Dijkstra) respecting road closures
  - Dynamic edge removal / restoration for real-time closure updates
  - Detour detection and cost estimation
  - Multi-stop route optimisation for delivery trucks
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_road_network(
    segments: Sequence[Any],
    weight_attr: str = "travel_time_minutes",
) -> nx.DiGraph:
    """
    Build a directed graph from road-segment ORM objects (or dicts).

    Closed segments are added with infinite weight so the graph stays
    connected for analysis, but Dijkstra will never prefer them.

    Parameters
    ----------
    segments : sequence
        Each element must have attributes (or keys): ``from_node``,
        ``to_node``, ``distance_km``, ``travel_time_minutes``, ``is_closed``.
    weight_attr : str
        Edge attribute to use as the primary weight.
    """
    G = nx.DiGraph()

    for seg in segments:
        if hasattr(seg, "from_node"):
            fn, tn = seg.from_node, seg.to_node
            dist = seg.distance_km
            tt = seg.travel_time_minutes
            closed = seg.is_closed
            cap = getattr(seg, "capacity_vehicles_per_hour", 100)
        else:
            fn, tn = seg["from_node"], seg["to_node"]
            dist = seg["distance_km"]
            tt = seg["travel_time_minutes"]
            closed = seg.get("is_closed", False)
            cap = seg.get("capacity_vehicles_per_hour", 100)

        effective_weight = 1e9 if closed else tt

        G.add_edge(
            fn,
            tn,
            distance_km=dist,
            travel_time_minutes=tt,
            effective_weight=effective_weight,
            capacity=cap,
            is_closed=closed,
        )

    logger.info(
        "Road network built: %d nodes, %d edges (%d closed)",
        G.number_of_nodes(),
        G.number_of_edges(),
        sum(1 for _, _, d in G.edges(data=True) if d.get("is_closed")),
    )
    return G


# ---------------------------------------------------------------------------
# Closure management
# ---------------------------------------------------------------------------

def close_road(G: nx.DiGraph, from_node: str, to_node: str, reason: str = "") -> bool:
    """Mark an edge as closed. Returns True if the edge existed."""
    if G.has_edge(from_node, to_node):
        G[from_node][to_node]["is_closed"] = True
        G[from_node][to_node]["effective_weight"] = 1e9
        G[from_node][to_node]["closure_reason"] = reason
        logger.info("Road closed: %s -> %s (%s)", from_node, to_node, reason)
        return True
    return False


def reopen_road(G: nx.DiGraph, from_node: str, to_node: str) -> bool:
    """Reopen a previously closed edge. Returns True if the edge existed."""
    if G.has_edge(from_node, to_node):
        G[from_node][to_node]["is_closed"] = False
        G[from_node][to_node]["effective_weight"] = G[from_node][to_node]["travel_time_minutes"]
        G[from_node][to_node].pop("closure_reason", None)
        logger.info("Road reopened: %s -> %s", from_node, to_node)
        return True
    return False


def apply_closures(
    G: nx.DiGraph,
    closures: List[Tuple[str, str, str]],
) -> int:
    """
    Batch-apply road closures.

    Parameters
    ----------
    closures : list of (from_node, to_node, reason)

    Returns
    -------
    int : number of edges successfully closed.
    """
    count = 0
    for fn, tn, reason in closures:
        if close_road(G, fn, tn, reason):
            count += 1
    return count


def get_closed_roads(G: nx.DiGraph) -> List[Dict[str, Any]]:
    """Return a list of currently closed road segments."""
    closed = []
    for u, v, data in G.edges(data=True):
        if data.get("is_closed"):
            closed.append({
                "from_node": u,
                "to_node": v,
                "distance_km": data.get("distance_km"),
                "reason": data.get("closure_reason", ""),
            })
    return closed


# ---------------------------------------------------------------------------
# Path finding
# ---------------------------------------------------------------------------

def shortest_path(
    G: nx.DiGraph,
    source: str,
    target: str,
    weight: str = "effective_weight",
) -> Optional[List[str]]:
    """
    Compute the shortest path avoiding closed roads.

    Returns None if no path exists.
    """
    try:
        return nx.shortest_path(G, source, target, weight=weight)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def shortest_path_cost(
    G: nx.DiGraph,
    source: str,
    target: str,
    weight: str = "effective_weight",
) -> Tuple[float, float, bool]:
    """
    Compute cost and travel time for the shortest path.

    Returns
    -------
    (cost, travel_time_hours, route_available)
        If no path exists, returns (1e9, 1e9, False).
    """
    try:
        length = nx.shortest_path_length(G, source, target, weight=weight)
        if length >= 1e8:
            return (1e9, 1e9, False)
        travel_time_h = length / 60.0
        cost = length  # Using travel time as the cost proxy
        return (cost, travel_time_h, True)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return (1e9, 1e9, False)


def find_detour(
    G: nx.DiGraph,
    source: str,
    target: str,
    blocked_edges: List[Tuple[str, str]],
) -> Optional[Tuple[List[str], float]]:
    """
    Find the best detour avoiding specific edges.

    Temporarily closes *blocked_edges*, finds the shortest path, then
    restores the edges.

    Returns (path, total_time_minutes) or None.
    """
    saved_weights = {}
    for u, v in blocked_edges:
        if G.has_edge(u, v):
            saved_weights[(u, v)] = G[u][v]["effective_weight"]
            G[u][v]["effective_weight"] = 1e9

    path = shortest_path(G, source, target)
    total_time = None
    if path is not None:
        total_time = sum(
            G[path[i]][path[i + 1]].get("travel_time_minutes", 0)
            for i in range(len(path) - 1)
            if G.has_edge(path[i], path[i + 1])
        )

    # Restore
    for (u, v), w in saved_weights.items():
        G[u][v]["effective_weight"] = w

    if path is not None and total_time is not None:
        return (path, total_time)
    return None


# ---------------------------------------------------------------------------
# Multi-stop routing
# ---------------------------------------------------------------------------

def multi_stop_route(
    G: nx.DiGraph,
    origin: str,
    stops: List[str],
    return_to_origin: bool = False,
) -> Tuple[List[str], float]:
    """
    Compute a greedy nearest-neighbour multi-stop route.

    This is a heuristic (not optimal TSP) suitable for real-time use.

    Returns (ordered_stops, total_travel_time_minutes).
    """
    if not stops:
        return [origin], 0.0

    remaining = set(stops)
    route = [origin]
    total_time = 0.0
    current = origin

    while remaining:
        best_next = None
        best_cost = float("inf")
        for s in remaining:
            try:
                cost = nx.shortest_path_length(G, current, s, weight="effective_weight")
                if cost < best_cost:
                    best_cost = cost
                    best_next = s
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue

        if best_next is None:
            logger.warning(
                "Cannot reach remaining stops from %s: %s", current, remaining
            )
            break

        route.append(best_next)
        total_time += best_cost
        remaining.discard(best_next)
        current = best_next

    if return_to_origin and current != origin:
        try:
            cost = nx.shortest_path_length(G, current, origin, weight="effective_weight")
            total_time += cost
            route.append(origin)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            logger.warning("Cannot return to origin %s from %s", origin, current)

    return route, total_time


# ---------------------------------------------------------------------------
# Network analytics
# ---------------------------------------------------------------------------

def network_resilience_score(G: nx.DiGraph) -> float:
    """
    Compute a 0-1 resilience score for the road network.

    Score considers the fraction of open edges and average connectivity.
    A fully open, well-connected network scores close to 1.0.
    """
    if G.number_of_edges() == 0:
        return 0.0

    open_fraction = sum(
        1 for _, _, d in G.edges(data=True) if not d.get("is_closed")
    ) / G.number_of_edges()

    # Average out-degree normalised by node count
    avg_degree = np.mean([d for _, d in G.out_degree()]) if G.number_of_nodes() > 0 else 0
    degree_score = min(avg_degree / 5.0, 1.0)  # cap contribution

    return round(0.6 * open_fraction + 0.4 * degree_score, 4)
