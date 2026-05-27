# Desenvolvido por L. A. Leandro Sao Jose dos Campos - SP - 27/05/2026

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.ingestor.pdf_parser import parse_pdf
from src.ingestor.graph_builder import (
    build_knowledge_graph,
    expand_query_with_graph,
)
from src.retrieval.hybrid_engine import HybridSearchEngine
from src.retrieval.evaluator import Evaluator, audit_response

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("main")


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
FAITHFULNESS_THRESHOLD = float(os.getenv("FAITHFULNESS_THRESHOLD", "0.7"))
PDF_INPUT_DIR = os.getenv("PDF_INPUT_DIR", "data/inputs")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")


def ingest_pdfs(pdf_dir: str = PDF_INPUT_DIR) -> tuple[list, object, HybridSearchEngine]:
    pdf_path = Path(pdf_dir)
    pdf_files = list(pdf_path.glob("*.pdf"))
    if not pdf_files:
        logger.error(f"Nenhum arquivo PDF encontrado em {pdf_dir}")
        sys.exit(1)

    all_chunks: list = []
    for pdf_file in pdf_files:
        logger.info(f"Ingerindo: {pdf_file.name}")
        chunks = parse_pdf(pdf_file)
        all_chunks.extend(chunks)
        logger.info(f"  -> {len(chunks)} chunks gerados")

    if not all_chunks:
        logger.error("Nenhum chunk foi gerado a partir dos PDFs.")
        sys.exit(1)

    logger.info(f"Total de chunks: {len(all_chunks)}")

    G = build_knowledge_graph(all_chunks, min_entity_freq=2)
    logger.info(
        f"Grafo construído: {G.number_of_nodes()} nós, "
        f"{G.number_of_edges()} arestas"
    )

    engine = HybridSearchEngine(
        persist_dir=CHROMA_PERSIST_DIR,
    )
    engine.index_chunks(all_chunks)
    logger.info("Indexação vetorial e BM25 concluída.")

    return all_chunks, G, engine


def generate_answer(
    question: str,
    contexts: list[dict],
    engine: HybridSearchEngine,
) -> str:
    if not GEMINI_API_KEY or GEMINI_API_KEY == "sua_chave_aqui":
        logger.warning(
            "GEMINI_API_KEY não configurada. Usando modo de depuração "
            "(resposta extraída do contexto)."
        )
        context_text = "\n".join(c["text"] for c in contexts[:3])
        return (
            f"[MODO DEBUG - Sem LLM configurada]\n"
            f"Com base nos documentos recuperados:\n\n{context_text[:1000]}"
        )

    try:
        import google.generativeai as genai

        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel("gemini-1.5-flash")

        context_str = engine.format_context(contexts)
        prompt = (
            "Você é um assistente corporativo especializado em análise documental. "
            "Responda à pergunta do usuário estritamente com base nos contextos "
            "fornecidos abaixo. Se a resposta não estiver contida nos contextos, "
            "informe que não há informação disponível nos documentos.\n\n"
            f"CONTEXTOS:\n{context_str}\n\n"
            f"PERGUNTA: {question}\n\n"
            "RESPOSTA:"
        )
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        logger.error(f"Erro ao chamar Gemini API: {e}")
        return f"[ERRO NA LLM] Não foi possível gerar resposta: {e}"


def interactive_cli(
    G: object,
    engine: HybridSearchEngine,
    evaluator: Evaluator,
) -> None:
    print("\n" + "=" * 70)
    print("  Graph-RAG Híbrido Corporativo - Consulta Interativa")
    print("  Digite 'sair' para encerrar, 'info' para estatísticas")
    print("=" * 70 + "\n")

    while True:
        try:
            question = input("\n📝 Pergunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando...")
            break

        if not question:
            continue
        if question.lower() in ("sair", "exit", "quit"):
            break
        if question.lower() == "info":
            _print_stats(engine, G)
            continue

        graph_terms = expand_query_with_graph(question, G)
        if graph_terms:
            logger.info(f"Termos expandidos via grafo: {graph_terms}")

        results = engine.search(question, top_k=5)
        if not results:
            print("\nNenhum resultado encontrado nos documentos indexados.")
            continue

        print(f"\n--- Top {len(results)} resultados recuperados ---\n")
        for i, r in enumerate(results, 1):
            meta = r["metadata"]
            print(
                f"  [{i}] {meta['source_file']} | "
                f"{meta['parent_section']} | Pág {meta['page_number']} | "
                f"RRF: {r.get('rrf_score', 0):.4f}"
            )
            print(f"      {r['text'][:150]}...\n")

        answer = generate_answer(question, results, engine)
        print(f"\n{'='*70}")
        print("RESPOSTA GERADA:")
        print(f"{'='*70}\n{answer}\n")

        contexts = [r["text"] for r in results]
        report = audit_response(question, answer, contexts, evaluator)
        print(f"\n--- {report} ---\n")


def _print_stats(engine: HybridSearchEngine, G: object) -> None:
    print("\n--- ESTATÍSTICAS DO SISTEMA ---")
    print(f"  Nós no grafo: {G.number_of_nodes()}")
    print(f"  Arestas no grafo: {G.number_of_edges()}")
    print(f"  Chunks indexados: {len(getattr(engine, '_all_chunks', []))}")
    print(f"  BM25 indexado: {engine._bm25_index is not None}")
    print(f"  ChromaDB collection: {engine.collection is not None}")
    print("--------------------------------\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Graph-RAG Híbrido Corporativo - Sistema de Consulta Inteligente"
    )
    parser.add_argument(
        "--ingest-only",
        action="store_true",
        help="Apenas ingerir PDFs e indexar, sem entrar no modo interativo",
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Executar uma única consulta e exibir resultado",
    )
    parser.add_argument(
        "--pdf-dir",
        type=str,
        default=PDF_INPUT_DIR,
        help=f"Diretório com PDFs (default: {PDF_INPUT_DIR})",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Forçar reconstrução dos índices (limpa dados existentes)",
    )
    args = parser.parse_args()

    logger.info("Iniciando pipeline de ingestão...")
    all_chunks, G, engine = ingest_pdfs(args.pdf_dir)

    if args.ingest_only:
        logger.info("Ingestão concluída. Encerrando.")
        return

    evaluator = Evaluator(faithfulness_threshold=FAITHFULNESS_THRESHOLD)

    if args.query:
        results = engine.search(args.query, top_k=5)
        if not results:
            print("Nenhum resultado encontrado.")
            return
        context_str = engine.format_context(results)
        print(f"\nResultados para: {args.query}\n")
        print(context_str)
        answer = generate_answer(args.query, results, engine)
        print(f"\nRESPOSTA:\n{answer}\n")
        contexts = [r["text"] for r in results]
        report = audit_response(args.query, answer, contexts, evaluator)
        print(f"\n--- {report} ---")
        return

    interactive_cli(G, engine, evaluator)


if __name__ == "__main__":
    main()
