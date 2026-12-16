"""Built-in sample document so the workspace can be explored without uploading anything."""

SAMPLE_NAME = "rag_primer.md"

SAMPLE_TEXT = """# Retrieval-Augmented Generation: A Practical Primer

## What retrieval-augmented generation is

Retrieval-augmented generation, usually shortened to RAG, combines a search step with a language model. Instead of asking the model to answer from its training data alone, the system first retrieves passages from a private or current document collection and places them in the prompt. The model then writes an answer that is grounded in those passages. This reduces fabricated answers, allows citations, and lets an organisation keep knowledge outside the model so it can be updated without retraining.

## Chunking

Documents are split into chunks before indexing because retrieval works on passages, not whole files. Chunks that are too large dilute the signal and waste prompt space. Chunks that are too small lose the context needed to interpret them. A common starting point is 600 to 1,000 characters with an overlap of 10 to 20 percent, so a sentence that straddles a boundary still appears intact in at least one chunk. Splitting at sentence and heading boundaries preserves meaning better than cutting at a fixed character count. Page numbers and section titles should be stored as metadata so answers can point back to their origin.

## Keyword and semantic retrieval

Keyword retrieval, such as BM25, scores passages by how often rare query terms appear in them, adjusted for passage length. It is precise for names, identifiers, error codes and exact phrases, but it misses passages that express the same idea in different words. Semantic retrieval converts text to dense vectors and compares meaning, so it finds paraphrases, but it can overlook exact identifiers and rare terms. Each method fails in cases where the other succeeds.

## Hybrid retrieval and rank fusion

Hybrid retrieval runs several rankers and merges their results. Reciprocal rank fusion, or RRF, is a simple and robust way to merge them: each passage receives a score of one divided by a constant plus its rank in each list, and the scores are summed. Because RRF uses ranks rather than raw scores, it needs no calibration between rankers whose scores are on different scales. Hybrid retrieval outperforms keyword search alone because passages that appear near the top of several lists are very likely to be relevant, while a strong match in only one list is still preserved.

## Diversity with maximal marginal relevance

Plain top-k retrieval often returns several near-duplicate passages, which wastes the limited context window. Maximal marginal relevance, or MMR, selects passages one at a time, balancing relevance to the query against similarity to passages already chosen. A diversity setting near 0.3 usually removes redundancy without discarding the best matches.

## Grounded prompting

A grounded prompt tells the model to use only the supplied passages, to cite each claim with a passage number, and to state plainly when the passages do not contain the answer. Numbering passages makes citations checkable. Follow-up questions such as "what about its cost?" should be rewritten into standalone search queries using the conversation history, otherwise retrieval receives a question with no subject.

## Evaluation

Retrieval quality is measured separately from answer quality. Recall at k asks whether a passage that contains the answer appears in the top k results. Faithfulness asks whether every claim in the answer is supported by the retrieved passages. Answer relevance asks whether the response addresses the question. A small hand-written set of 30 to 50 question and answer pairs is enough to detect most regressions when settings change.

## Common failure modes

Frequent failures include chunks that split a table or list across boundaries, queries that use different vocabulary from the documents, outdated documents that conflict with newer ones, and prompts that allow the model to fill gaps from memory. Scanned documents without a text layer produce empty indexes. Very long contexts can bury the relevant passage, so retrieving fewer, better passages is usually preferable to retrieving many.
"""

STARTER_QUESTIONS = [
    "Why does hybrid retrieval outperform keyword search alone?",
    "How should chunk size and overlap be chosen?",
    "What are the common failure modes of RAG systems?",
]
