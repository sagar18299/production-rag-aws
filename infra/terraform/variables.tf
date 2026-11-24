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
