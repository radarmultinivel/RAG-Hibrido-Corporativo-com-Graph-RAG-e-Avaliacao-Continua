# Desenvolvido por L. A. Leandro Sao Jose dos Campos - SP - 27/05/2026

import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestor.pdf_parser import (
    parse_pdf,
    sanitize_pii,
    compute_chunk_id,
    hierarchical_chunk,
    _split_text,
)
from src.ingestor.graph_builder import (
    build_knowledge_graph,
    extract_named_entities,
    expand_query_with_graph,
)
from src.retrieval.hybrid_engine import HybridSearchEngine
from src.retrieval.evaluator import Evaluator, EvaluationReport


SAMPLE_PDF_CONTENT = """%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]
   /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>
endobj
4 0 obj
<< /Length 44 >>
stream
BT /F1 12 Tf 72 720 Td (Hello World) Tj ET
endstream
endobj
5 0 obj
<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>
endobj
xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000266 00000 n 
0000000362 00000 n 
trailer
<< /Size 6 /Root 1 0 R >>
startxref
444
%%EOF"""


@pytest.fixture
def sample_pdf():
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(SAMPLE_PDF_CONTENT.encode("latin-1"))
        pdf_path = Path(f.name)
    yield pdf_path
    if pdf_path.exists():
        pdf_path.unlink()


def test_sanitize_pii_cpf():
    text = "O CPF do funcionário é 123.456.789-00 e o email é joao@empresa.com."
    result = sanitize_pii(text)
    assert "[REDACTED]" in result
    assert "123.456.789-00" not in result
    assert "joao@empresa.com" not in result


def test_sanitize_pii_clean_text():
    text = "O faturamento foi de R$ 450 milhões."
    result = sanitize_pii(text)
    assert result == text


def test_compute_chunk_id():
    cid = compute_chunk_id("relatorio.pdf", 42, 0)
    assert cid.startswith("chunk_")
    assert len(cid) == 18


def test_split_text():
    text = "Frase um. Frase dois. Frase três. Frase quatro."
    chunks = _split_text(text, chunk_size=15, overlap=3)
    assert len(chunks) > 0
    assert all(isinstance(c, str) and len(c) > 0 for c in chunks)


def test_hierarchical_chunk_basic():
    text = "Capítulo 1 - Introdução\nEste é o conteúdo introdutório do documento."
    chunks = hierarchical_chunk(
        text=text,
        source_file="test.pdf",
        page_number=1,
        parent_section="Documento",
        chunk_size=1024,
        overlap=128,
    )
    assert len(chunks) > 0
    assert chunks[0]["metadata"]["source_file"] == "test.pdf"
    assert chunks[0]["metadata"]["page_number"] == 1


def test_extract_named_entities():
    text = (
        "O faturamento da Empresa XYZ S.A. atingiu R$ 450.000.000,00 "
        "no exercício de 2024, conforme contrato assinado."
    )
    entities = extract_named_entities(text)
    assert len(entities) > 0


def test_build_knowledge_graph():
    chunks = [
        {
            "id": "chunk_001",
            "text": "A Empresa ABC registrou EBITDA de R$ 200 milhões em 2024.",
            "metadata": {
                "source_file": "relatorio.pdf",
                "parent_section": "Capítulo 4",
                "sub_section": "Item 4.2",
                "page_number": 10,
            },
        },
        {
            "id": "chunk_002",
            "text": "O EBITDA da Empresa ABC cresceu 15% em relação a 2023.",
            "metadata": {
                "source_file": "relatorio.pdf",
                "parent_section": "Capítulo 4",
                "sub_section": "Item 4.3",
                "page_number": 11,
            },
        },
    ]
    G = build_knowledge_graph(chunks, min_entity_freq=1)
    assert G.number_of_nodes() > 0
    assert G.number_of_edges() > 0


def test_hybrid_search_engine():
    chunks = [
        {
            "id": "chunk_test_001",
            "text": (
                "O faturamento líquido da organização atingiu "
                "R$ 450 milhões no quarto trimestre."
            ),
            "metadata": {
                "source_file": "financeiro.pdf",
                "parent_section": "Capítulo 4",
                "sub_section": "Item 4.2",
                "page_number": 42,
            },
        },
        {
            "id": "chunk_test_002",
            "text": (
                "A margem EBITDA consolidada foi de 32,5% "
                "no exercício social de 2024."
            ),
            "metadata": {
                "source_file": "financeiro.pdf",
                "parent_section": "Capítulo 4",
                "sub_section": "Item 4.3",
                "page_number": 43,
            },
        },
        {
            "id": "chunk_test_003",
            "text": (
                "O EBITDA ajustado pela administração "
                "totalizou R$ 180 milhões em 2024."
            ),
            "metadata": {
                "source_file": "financeiro.pdf",
                "parent_section": "Capítulo 5",
                "sub_section": "Item 5.1",
                "page_number": 50,
            },
        },
    ]

    tmpdir = tempfile.mkdtemp()
    try:
        engine = HybridSearchEngine(persist_dir=tmpdir)
        engine.index_chunks(chunks)

        assert engine.is_indexed

        results = engine.search("faturamento líquido 450 milhões", top_k=5)
        assert len(results) > 0
        assert any("faturamento" in r["text"].lower() for r in results)

        bm25_results = engine.bm25_search("EBITDA 32,5%", top_k=5)
        assert len(bm25_results) > 0
        assert any("EBITDA" in r["text"] for r in bm25_results)

        vector_results = engine.vector_search("receita operacional", top_k=5)
        assert len(vector_results) > 0

        engine.clear_index()
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_reciprocal_rank_fusion():
    engine = HybridSearchEngine()
    vector_hits = [
        {"id": "A", "text": "texto A", "metadata": {}, "score": 0.9, "source": "vector"},
        {"id": "B", "text": "texto B", "metadata": {}, "score": 0.8, "source": "vector"},
        {"id": "C", "text": "texto C", "metadata": {}, "score": 0.7, "source": "vector"},
    ]
    bm25_hits = [
        {"id": "B", "text": "texto B", "metadata": {}, "score": 10.0, "source": "bm25"},
        {"id": "D", "text": "texto D", "metadata": {}, "score": 8.0, "source": "bm25"},
        {"id": "E", "text": "texto E", "metadata": {}, "score": 6.0, "source": "bm25"},
    ]
    fused = engine.reciprocal_rank_fusion(vector_hits, bm25_hits, top_k=4)
    assert len(fused) >= 3
    assert all("rrf_score" in r for r in fused)
    assert fused[0]["rrf_score"] >= fused[-1]["rrf_score"]


def test_evaluator_simulated():
    evaluator = Evaluator(faithfulness_threshold=0.3)
    report = evaluator.evaluate(
        question="Qual foi o faturamento?",
        answer="O faturamento foi de R$ 450 milhões.",
        contexts=[
            (
                "O faturamento líquido da organização atingiu "
                "R$ 450 milhões no quarto trimestre."
            )
        ],
    )
    assert isinstance(report, EvaluationReport)
    assert report.faithfulness_score > 0
    assert report.answer_relevance > 0


def test_evaluator_low_faithfulness():
    evaluator = Evaluator(faithfulness_threshold=0.8)
    report = evaluator.evaluate(
        question="Qual a cor do céu?",
        answer="O céu é verde com bolinhas rosas.",
        contexts=[
            (
                "O faturamento líquido foi de R$ 450 milhões. "
                "A empresa opera no setor de tecnologia."
            )
        ],
    )
    assert isinstance(report, EvaluationReport)
    assert report.faithfulness_score < 0.8 or not report.passed


def test_graph_term_expansion():
    chunks = [
        {
            "id": "chunk_exp_001",
            "text": (
                "O contrato de prestação de serviços com a "
                "TechSolutions Ltda foi assinado em 2024."
            ),
            "metadata": {
                "source_file": "contrato.pdf",
                "parent_section": "Cláusula 1",
                "sub_section": "Objeto",
                "page_number": 1,
            },
        },
        {
            "id": "chunk_exp_002",
            "text": (
                "A TechSolutions Ltda fornece serviços de "
                "consultoria em TI para a matriz."
            ),
            "metadata": {
                "source_file": "contrato.pdf",
                "parent_section": "Cláusula 2",
                "sub_section": "Escopo",
                "page_number": 2,
            },
        },
    ]
    G = build_knowledge_graph(chunks, min_entity_freq=1)
    terms = expand_query_with_graph("TechSolutions", G)
    assert len(terms) > 0


def test_format_context():
    engine = HybridSearchEngine()
    results = [
        {
            "id": "chk_1",
            "text": "Texto de exemplo para contexto.",
            "metadata": {
                "source_file": "doc.pdf",
                "parent_section": "Seção 1",
                "sub_section": "Sub 1.1",
                "page_number": 5,
            },
            "rrf_score": 0.85,
        }
    ]
    formatted = engine.format_context(results)
    assert "doc.pdf" in formatted
    assert "Seção 1" in formatted
    assert "Sub 1.1" in formatted
    assert "Página: 5" in formatted
    assert "0.85" in formatted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
