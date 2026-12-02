# AE coding: autoencoder vs fuzzy matching vs LLM-assisted

143 verbatims written the way sites type them (misspellings, abbreviations, lay terms, two events in one entry), each labelled with the MedDRA PT a coder would choose, or QUERY.

| Coder | Split | Correct | Miscoded (silently wrong) | Left for the coder |
|---|---|---|---|---|
| autoencoder | dev (36) | **8%** | 0 | 33 |
| autoencoder | test (107) | **17%** | 0 | 89 |
| fuzzy match | dev (36) | **39%** | 7 | 15 |
| fuzzy match | test (107) | **37%** | 35 | 32 |
| autoencoder + LLM | dev (36) | **97%** | 1 | 0 |
| autoencoder + LLM | test (107) | **96%** | 4 | 0 |

LLM: qwen/qwen3.8-27b, 9 calls, 39,845 tokens, $0.0083.
