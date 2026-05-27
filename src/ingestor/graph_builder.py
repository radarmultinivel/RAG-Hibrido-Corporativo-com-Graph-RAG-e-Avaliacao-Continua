# Desenvolvido por L. A. Leandro Sao Jose dos Campos - SP - 27/05/2026

import re
from collections import Counter
from typing import Any

import networkx as nx


ENTITY_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b[A-Z][a-záéíóúàâêôãõçü]+(?:\s[A-Z][a-záéíóúàâêôãõçü]+)+\b"),
    re.compile(r"\b[A-Z]{2,}(?:\s[A-Z]{2,})+\b"),
    re.compile(r"\b[A-Z][a-záéíóúàâêôãõçü]*[A-Z][a-záéíóúàâêôãõçü]+\b"),
    re.compile(r"\b[A-Z][a-záéíóúàâêôãõçü]{3,}\b"),
    re.compile(r"\b\d{1,3}(?:\.\d{3})*(?:,\d{2})?\b"),
    re.compile(r"\b(?:R\$|US\$|EUR|USD|BRL)\s?\d+(?:[.,]\d+)*\b"),
]


CORPORATE_KEYWORDS: list[re.Pattern] = [
    re.compile(r"(?i)\b(faturamento|receita|lucro|prejuízo|EBITDA|EBIT|margem)\b"),
    re.compile(r"(?i)\b(contrato|cláusula|parágrafo|obrigação|prazo|vigência)\b"),
    re.compile(r"(?i)\b(ação|quotas|sócio|administrador|conselho|diretoria)\b"),
    re.compile(r"(?i)\b(imposto|tributo|IRPJ|CSLL|PIS|COFINS|ICMS|ISS)\b"),
    re.compile(r"(?i)\b(balanço|DRE|demonstração|nota\sexplicativa)\b"),
    re.compile(r"(?i)\b(risco|contingência|passivo|ativo|patrimônio)\b"),
]


def extract_named_entities(text: str) -> list[str]:
    entities: list[str] = []
    for pattern in ENTITY_PATTERNS:
        matches = pattern.findall(text)
        entities.extend(m.strip() for m in matches if len(m.strip()) > 2)
    for pattern in CORPORATE_KEYWORDS:
        matches = pattern.findall(text)
        entities.extend(m.strip().upper() for m in matches)
    return entities


def build_knowledge_graph(
    chunks: list[dict[str, Any]],
    min_entity_freq: int = 2,
) -> nx.Graph:
    G = nx.Graph()

    chunk_entities: list[tuple[str, list[str]]] = []
    for chunk in chunks:
        chunk_id = chunk["id"]
        text = chunk["text"]
        entities = extract_named_entities(text)
        chunk_entities.append((chunk_id, entities))

        G.add_node(
            chunk_id,
            type="chunk",
            text_preview=text[:120],
            source_file=chunk["metadata"]["source_file"],
            page_number=chunk["metadata"]["page_number"],
            parent_section=chunk["metadata"]["parent_section"],
        )
        for entity in entities:
            entity_key = entity.lower().strip()
            if not G.has_node(entity_key):
                G.add_node(entity_key, type="entity", label=entity, frequency=0)
            G.nodes[entity_key]["frequency"] = (
                G.nodes[entity_key].get("frequency", 0) + 1
            )
            G.add_edge(chunk_id, entity_key, relation="contem_entidade")

    entity_freq = Counter(
        entity
        for _, entities in chunk_entities
        for entity in entities
    )

    frequent_entities = {
        e for e, f in entity_freq.items() if f >= min_entity_freq
    }

    for e1 in frequent_entities:
        for e2 in frequent_entities:
            if e1 < e2:
                shared_chunks = {
                    cid
                    for cid, entities in chunk_entities
                    if e1 in entities and e2 in entities
                }
                if len(shared_chunks) > 1:
                    G.add_edge(e1, e2, relation="co_ocorre", weight=len(shared_chunks))
                    G.nodes[e1].setdefault("type", "entity")
                    G.nodes[e2].setdefault("type", "entity")

    return G


def expand_query_with_graph(
    query: str,
    G: nx.Graph,
    max_depth: int = 1,
) -> list[str]:
    query_lower = query.lower()
    related_terms: set[str] = set()
    matched_nodes: list[str] = []

    for node, data in G.nodes(data=True):
        if data.get("type") == "entity":
            label = data.get("label", node).lower()
            if label in query_lower or query_lower in label:
                matched_nodes.append(node)

    for node in matched_nodes:
        for neighbor in nx.single_source_shortest_path_length(
            G, node, cutoff=max_depth
        ):
            if G.nodes[neighbor].get("type") == "entity":
                label = G.nodes[neighbor].get("label", neighbor)
                related_terms.add(label)

    related_terms.discard("")
    return list(related_terms)


def get_context_chunks_from_graph(
    query_terms: list[str],
    G: nx.Graph,
    top_k: int = 5,
) -> list[str]:
    chunk_scores: Counter[str] = Counter()
    for term in query_terms:
        term_lower = term.lower().strip()
        for node in G.nodes:
            if term_lower in node or (
                G.nodes[node].get("label", "").lower() == term_lower
            ):
                for neighbor in G.neighbors(node):
                    if G.nodes[neighbor].get("type") == "chunk":
                        chunk_scores[neighbor] += 1

    return [cid for cid, _ in chunk_scores.most_common(top_k)]
