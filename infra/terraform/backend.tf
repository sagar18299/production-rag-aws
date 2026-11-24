# Uncomment and configure after creating your bootstrap S3 state bucket and DynamoDB lock table:
#
# terraform {
#   backend "s3" {
#     bucket         = "my-org-terraform-state"
#     key            = "production-rag-aws/prod/terraform.tfstate"
#     region         = "us-east-1"
#     dynamodb_table = "terraform-state-locks"
#     encrypt        = true
#   }
# }
