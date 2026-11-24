# AWS Bedrock & LiteLLM Gateway Architecture

Our production RAG service routes all foundation model, embedding, and reranking calls through a stateless LiteLLM Proxy Gateway running on AWS ECS Fargate.

## Keyless IAM Authentication & PrivateLink
The LiteLLM ECS container attaches an IAM Task Role granting least-privilege permissions (`bedrock:InvokeModel`, `bedrock:InvokeModelWithResponseStream`, `bedrock:Rerank`, `bedrock:ApplyGuardrail`). No static AWS access keys are stored in GitHub or container environment variables. All Bedrock traffic flows through an AWS VPC Interface Endpoint (PrivateLink) for `bedrock-runtime` so requests never traverse the public internet and avoid NAT Gateway data transfer charges.

## Tiered Model Routing & Fallbacks
- `rag-answer`: Routes to AWS Bedrock Claude 3.5 Sonnet (or Amazon Nova Pro) for grounded final answer generation, with automatic failover to Groq Llama-3.3-70B if Bedrock returns a 429 throttling error.
- `rag-fast`: Routes to AWS Bedrock Amazon Nova Lite for low-cost query rewriting and Corrective RAG (CRAG) document grading.
- `rag-embed`: Uses Amazon Titan Text Embeddings v2 (1024 dimensions).
- `rag-rerank`: Uses Bedrock Cohere Rerank 3.5 wrapped in a 1.5-second timeout and circuit breaker that gracefully degrades to Qdrant RRF scores on failure.
