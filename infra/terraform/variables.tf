variable "project_name" {
  type        = string
  default     = "production-rag"
  description = "Short project identifier used as resource prefix."
}

variable "environment" {
  type        = string
  default     = "prod"
  description = "Deployment environment (dev, staging, prod)."
}

variable "aws_region" {
  type        = string
  default     = "us-east-1"
  description = "AWS region with Bedrock model availability."
}

variable "vpc_cidr" {
  type    = string
  default = "10.20.0.0/16"
}

variable "qdrant_url" {
  type        = string
  description = "Qdrant Cloud or persistent Qdrant endpoint URL (e.g. https://xxx.cloud.qdrant.io:6333)."
  default     = "https://replace-with-qdrant-cloud-url:6333"
}

variable "redis_node_type" {
  type        = string
  default     = "cache.t4g.micro"
  description = "ElastiCache Redis node size."
}

variable "api_desired_count" {
  type    = number
  default = 2
}

variable "api_max_count" {
  type    = number
  default = 8
}

variable "worker_desired_count" {
  type    = number
  default = 1
}

variable "bedrock_guardrail_id" {
  type        = string
  default     = ""
  description = "Optional AWS Bedrock Guardrail ID for input/output contextual grounding."
}

variable "enable_waf" {
  type        = bool
  default     = true
  description = "Attach AWS WAFv2 WebACL to the Application Load Balancer."
}

variable "enable_bedrock_privatelink" {
  type        = bool
  default     = true
  description = "Create a VPC Interface Endpoint (PrivateLink) for bedrock-runtime."
}

variable "app_image_tag" {
  type        = string
  default     = "initial"
  description = "Immutable ECR image tag for rag-api and rag-worker."
}

variable "litellm_image_tag" {
  type        = string
  default     = "initial"
  description = "Immutable ECR image tag for the LiteLLM gateway image."
}

variable "acm_certificate_arn" {
  type        = string
  default     = ""
  description = "Optional ACM certificate ARN for HTTPS (443) on the ALB with HTTP->HTTPS redirect."
}

variable "cors_origins" {
  type        = string
  default     = "https://rag.example.com"
  description = "Comma-separated allowed CORS origins for the FastAPI service."
}

variable "single_nat_gateway" {
  type        = bool
  default     = false
  description = "Set true in dev/staging to save cost; false in prod for Multi-AZ NAT resiliency."
}

variable "redis_num_cache_clusters" {
  type        = number
  default     = 2
  description = "Number of ElastiCache Redis nodes (2 enables Multi-AZ automatic failover)."
}

variable "ui_image_tag" {
  type        = string
  default     = "initial"
  description = "Immutable ECR image tag for the Streamlit Console UI."
}

variable "ui_desired_count" {
  type        = number
  default     = 1
  description = "Desired number of Streamlit UI ECS tasks."
}
