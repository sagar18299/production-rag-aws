output "alb_dns_name" {
  value       = aws_lb.alb.dns_name
  description = "Public DNS name of the Application Load Balancer."
}

output "ui_url" {
  value       = "http://${aws_lb.alb.dns_name}"
  description = "Public URL for the Streamlit Console UI."
}

output "api_docs_url" {
  value       = "http://${aws_lb.alb.dns_name}/docs"
  description = "Public Swagger UI URL for the FastAPI backend."
}

output "ecr_repository_url" {
  value       = aws_ecr_repository.rag.repository_url
  description = "Amazon ECR URL for pushing RAG API & Worker Docker images."
}

output "litellm_ecr_repository_url" {
  value       = aws_ecr_repository.litellm.repository_url
  description = "Amazon ECR URL for pushing LiteLLM Gateway Docker images."
}

output "ui_ecr_repository_url" {
  value       = aws_ecr_repository.ui.repository_url
  description = "Amazon ECR URL for pushing Streamlit Console UI Docker images."
}

output "s3_documents_bucket" {
  value = aws_s3_bucket.documents.id
}

output "sqs_ingestion_queue_url" {
  value = aws_sqs_queue.ingestion.url
}

output "dynamodb_tables" {
  value = {
    documents = aws_dynamodb_table.documents.name
    feedback  = aws_dynamodb_table.feedback.name
    usage     = aws_dynamodb_table.usage.name
  }
}

output "redis_endpoint" {
  value = aws_elasticache_replication_group.redis.primary_endpoint_address
}

output "cognito_user_pool_id" {
  value = aws_cognito_user_pool.rag.id
}

output "cognito_app_client_id" {
  value = aws_cognito_user_pool_client.rag.id
}

output "secrets_manager_secret_arn" {
  value = aws_secretsmanager_secret.rag_secrets.arn
}

output "ecs_cluster_name" {
  value = aws_ecs_cluster.main.name
}

output "ecs_services" {
  value = {
    litellm = aws_ecs_service.litellm.name
    api     = aws_ecs_service.api.name
    worker  = aws_ecs_service.worker.name
    ui      = aws_ecs_service.ui.name
  }
}
