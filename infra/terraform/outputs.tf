output "alb_dns_name" {
  value       = aws_lb.alb.dns_name
  description = "Public DNS name of the Application Load Balancer."
}

output "ecr_repository_url" {
  value       = aws_ecr_repository.rag.repository_url
  description = "Amazon ECR URL for pushing Docker images."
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
  value = aws_elasticache_cluster.redis.cache_nodes[0].address
}

output "cognito_user_pool_id" {
  value = aws_cognito_user_pool.rag.id
}
