# Graph-RAG Hibrido Corporativo

Sistema de Recuperacao de Informacao Multi-Indice com Avaliacao Continua de Fidelidade Textual para ambientes corporativos.

Python 3 MIT License

---

## Objetivo do Programa

Resolver as limitacoes do RAG tradicional de bloco linear (que quebra tabelas e perde o escopo do documento) atraves de tres pilares:

- **Divisao Hierarquica**: cada bloco de texto retem metadados do capitulo, subsecao e pagina originais
- **Busca Aumentada por Grafos**: termos tecnicos interligados em nos de um grafo de conhecimento para correlacionar informacoes distantes no texto
- **Busca Hibrida Combinada**: busca vetorial (ChromaDB por similaridade de cosseno) em paralelo com busca lexica (BM25 para correspondencia exata de palavras-chave), unificando rankings via Reciprocal Rank Fusion (RRF)

---

## Fluxograma da Arquitetura

```
                              +-------------------+
                              |   PDF Corporativo  |
                              +--------+----------+
                                       |
                                       v
                              +--------+----------+
                              |   pdf_parser.py    |
                              |  Extracao textual  |
                              |  (pdfplumber)      |
                              |  Quebra por        |
                              |  cabecalhos        |
                              |  Sanitizacao PII   |
                              +--------+----------+
                                       |
                       +---------------+---------------+
                       |                               |
                       v                               v
              +--------+----------+         +----------+---------+
              |  ChromaDB (Denso)  |         | BM25 (Esparso)    |
              |  Embeddings por    |         | Tokenizacao       |
              |  Sentence-         |         | por frequency     |
              |  Transformers      |         +--------+----------+
              +--------+----------+                  |
                       |                             |
                       +-------+---------+-----------+
                               |         |
                               v         v
                      +--------+---------+----+
                      |  Reciprocal Rank      |
                      |  Fusion (RRF)         |
                      +--------+-------------+
                               |
                               v
                      +--------+---------+
                      |  Graph Builder    |
                      |  (NetworkX)       |
                      |  Nos: entidades,  |
                      |  Arestas: co-     |
                      |  ocorrencia       |
                      +--------+---------+
                               |
                               v
                      +--------+---------+
                      |  Evaluator        |
                      |  (Ragas)          |
                      |  Faithfulness     |
                      |  Answer Relevancy |
                      +--------+---------+
                               |
                               v
                      +--------+---------+
                      |  main.py (CLI)   |
                      |  Consulta         |
                      |  Interativa       |
                      +------------------+
```

---

## Requisitos

### Funcionais

-   RF01: Ingerir arquivos PDF corporativos com preservacao de coordenadas textuais e tabelas
-   RF02: Segmentar documentos em chunks hierarquicos com herdanca de metadados (capitulo, secao, pagina)
-   RF03: Extrair entidades nomeadas e termos corporativos para construcao de grafo de conhecimento
-   RF04: Indexar chunks em banco vetorial (ChromaDB) para busca por similaridade de cosseno
-   RF05: Indexar chunks em indice BM25 para busca lexica por correspondencia exata de termos
-   RF06: Unificar resultados das duas buscas via Reciprocal Rank Fusion (RRF)
-   RF07: Expandir consultas do usuario utilizando termos relacionados do grafo de conhecimento
-   RF08: Apresentar resposta ao usuario com metadados de origem e score de auditoria
-   RF09: Calcular metricas de Faithfulness e Answer Relevancy via Ragas ou fallback simulado
-   RF10: Mascarar dados sensiveis (CPF, CNPJ, e-mail, telefone, cartao de credito, senhas, chaves de API) antes de enviar a APIs externas
-   RF11: Operar em modo debug sem chave de API configurada

### Nao Funcionais

-   RNF01: Linguagem Python 3.11+
-   RNF02: Armazenamento vetorial local via ChromaDB
-   RNF03: Tolerancia a ausencia de dependencias pesadas (sentence-transformers, torch) com fallback TF-IDF
-   RNF04: Credenciais isoladas em arquivo .env, nunca em codigo-fonte
-   RNF05: Testes automatizados com pytest cobrindo sanitizacao PII, chunking, grafo, busca hibrida, RRF e evaluator

---

## Especificacoes Tecnicas

| Componente | Especificacao |
|---|---|
| Segmentacao de texto | `_split_text` com tamanho de chunk e overlap configuraveis (default 1024/128) |
| Deteccao de secoes | Regex para "Capitulo", "Secao", "Item", "Anexo" e numeracao `X.Y` |
| Padroes PII | CPF, CNPJ, e-mail, telefone, cartao de credito, RG, password, api_key |
| Extraao de entidades | Palavras com inicial maiuscula, acronimos, camelCase, valores monetarios, keywords corporativas |
| Dimensao do embedding | 384 (fallback TF-IDF) ou configurado pelo Sentence-Transformer |
| Funcao RRF | `score = sum(1 / (k + rank))` com k=60 |
| Threshold faithfulness | 0.7 (configuravel via FAITHFULNESS_THRESHOLD) |
| Fallback sem LLM | Resposta extraida do contexto recuperado |

---

## Stacks e Tecnologias

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3.12 |
| Banco vetorial | ChromaDB (persistente local) |
| Busca lexica | rank_bm25 (BM25Okapi) |
| Extracao PDF | pdfplumber |
| Grafo | NetworkX (memoria) |
| Embeddings | Sentence-Transformers / fallback TF-IDF |
| Avaliacao | Ragas (faithfulness, answer_relevancy) |
| LLM | Google Gemini API |
| Variaveis de ambiente | python-dotenv |
| Testes | pytest |

---

## Dependencias

As dependencias estao listadas em `requirements.txt`:

```
chromadb                # Banco vetorial persistente
rank-bm25              # Implementacao BM25
pdfplumber             # Extracao de PDFs com coordenadas
networkx               # Grafo de conhecimento
sentence-transformers  # Modelo de embedding (opcional)
python-dotenv          # Leitura de .env
numpy                  # Operacoes numericas
ragas                  # Framework de avaliacao (opcional)
pytest                 # Testes automatizados
google-generativeai    # API Gemini (opcional)
```

---

## Instalacao

### Pre-requisitos

- Python 3.11 ou superior
- Git
- Acesso a internet

### Passos

```bash
git clone <url-do-repositorio>
cd <diretorio-do-projeto>

python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
```

Edite `.env` com sua chave Google Gemini:

```
GEMINI_API_KEY=sua_chave_aqui
```

Coloque os PDFs em `data/inputs/`.

---

## Manual do Usuario

### Execucao

**Modo interativo:**

```bash
python -m src.main
```

**Consulta unica:**

```bash
python -m src.main --query "Qual foi o EBITDA?"
```

**Apenas ingestao (sem consulta):**

```bash
python -m src.main --ingest-only
```

### Comandos do Modo Interativo

| Comando | Acao |
|---|---|
| `sair` ou `exit` | Encerra o programa |
| `info` | Exibe estatisticas do sistema (nos, arestas, chunks) |
| Qualquer texto | Executa busca hibrida e gera resposta |

### Exemplo de Saida

```text
--- Top 5 resultados recuperados ---

  [1] relatorio_financeiro_2025.pdf | Capitulo 4 - Demonstracoes Financeiras | Pag 43 | RRF: 0.4857

======================================================================
RESPOSTA GERADA:
======================================================================
Com base no documento "relatorio_financeiro_2025.pdf", a margem EBITDA foi de 32,5%.

--- [AUDITORIA] Faithfulness: 0.9241 | Relevancia: 0.8712 | Status: APROVADO ---
```

### Interpretacao dos Scores

| Metrica | Faixa | Significado |
|---|---|---|
| Faithfulness | 0.0 - 1.0 | Proporcao da resposta suportada pelos contextos |
| Answer Relevancy | 0.0 - 1.0 | Pertinencia da resposta a pergunta |
| Status | APROVADO / REPROVADO | APROVADO se Faithfulness >= threshold (0.7) |

### Alertas de Auditoria

Quando Faithfulness fica abaixo do threshold:

```text
WARNING: ALERTA DE AUDITORIA: Faithfulness (0.4500) abaixo do threshold (0.7).
         Possivel alucinacao detectada!
```

### Estrutura dos Metadados

```json
{
  "id": "chunk_a1b2c3d4e5f6",
  "text": "Conteudo textual do bloco...",
  "metadata": {
    "source_file": "documento.pdf",
    "parent_section": "Capitulo 4",
    "sub_section": "Item 4.2",
    "page_number": 42
  }
}
```

---

## Seguranca

-   Todas as chaves de API sao lidas exclusivamente de variaveis de ambiente (`.env`)
-   A camada de sanitizacao mascara automaticamente CPF, CNPJ, e-mail, telefone, cartao de credito, RG, senhas e chaves de API antes do envio a APIs externas
-   O ChromaDB persiste localmente; nenhum dado documental sai do ambiente sem sanitizacao

---

## Testes

```bash
pytest tests/ -v
```

Testes incluidos:

| Teste | Descricao |
|---|---|
| test_sanitize_pii_cpf | Mascaramento de CPF e e-mail |
| test_sanitize_pii_clean_text | Texto limpo nao alterado |
| test_compute_chunk_id | Geracao de ID unico |
| test_split_text | Divisao de texto com overlap |
| test_hierarchical_chunk_basic | Heranca de metadados |
| test_extract_named_entities | Extraao de entidades |
| test_build_knowledge_graph | Construcao do grafo |
| test_hybrid_search_engine | Pipeline completo de indexacao e busca |
| test_reciprocal_rank_fusion | Ordenacao RRF |
| test_evaluator_simulated | Calculo de faithfulness |
| test_evaluator_low_faithfulness | Deteccao de alucinacao |
| test_graph_term_expansion | Expansao semantica via grafo |
| test_format_context | Formatacao de contexto |

---

## Estrutura do Projeto

```
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── data/
│   └── inputs/           <-- PDFs de entrada
├── src/
│   ├── __init__.py
│   ├── main.py           <-- CLI
│   ├── ingestor/
│   │   ├── __init__.py
│   │   ├── pdf_parser.py <-- Extracao e chunking
│   │   └── graph_builder.py <-- Grafo de conhecimento
│   └── retrieval/
│       ├── __init__.py
│       ├── hybrid_engine.py <-- ChromaDB + BM25 + RRF
│       └── evaluator.py  <-- Avaliacao Ragas
├── tests/
│   ├── __init__.py
│   └── test_rag_pipeline.py
└── chroma_db/            <-- Gerado em execucao
```

---

## Licenca

MIT License - veja o arquivo [LICENSE](LICENSE).

## Autor

L. A. Leandro - Sao Jose dos Campos - SP
