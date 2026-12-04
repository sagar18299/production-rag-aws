# --- CloudWatch Log Groups ---

resource "aws_cloudwatch_log_group" "api" {
  name              = "/ecs/${local.name_prefix}/api"
  retention_in_days = 30
}

resource "aws_cloudwatch_log_group" "worker" {
  name              = "/ecs/${local.name_prefix}/worker"
  retention_in_days = 30
}

resource "aws_cloudwatch_log_group" "litellm" {
  name              = "/ecs/${local.name_prefix}/litellm"
  retention_in_days = 30
}

resource "aws_cloudwatch_log_group" "ui" {
  name              = "/ecs/${local.name_prefix}/ui"
  retention_in_days = 30
}

# --- Production SLO Alarms ---

resource "aws_cloudwatch_metric_alarm" "alb_p95_latency" {
  alarm_name          = "${local.name_prefix}-alb-p95-latency-high"
  alarm_description   = "SLO breach: ALB p95 response time exceeded 3.0 seconds."
  namespace           = "AWS/ApplicationELB"
  metric_name         = "TargetResponseTime"
  extended_statistic  = "p95"
  period              = 60
  evaluation_periods  = 3
  threshold           = 3.0
  comparison_operator = "GreaterThanThreshold"

  dimensions = {
    LoadBalancer = aws_lb.alb.arn_suffix
  }
}

resource "aws_cloudwatch_metric_alarm" "alb_5xx_errors" {
  alarm_name          = "${local.name_prefix}-alb-5xx-spike"
  alarm_description   = "SLO breach: Elevated HTTP 5xx errors from RAG API."
  namespace           = "AWS/ApplicationELB"
  metric_name         = "HTTPCode_Target_5XX_Count"
  statistic           = "Sum"
  period              = 60
  evaluation_periods  = 2
  threshold           = 5
  comparison_operator = "GreaterThanThreshold"

  dimensions = {
    LoadBalancer = aws_lb.alb.arn_suffix
  }
}

resource "aws_cloudwatch_metric_alarm" "sqs_dlq_messages" {
  alarm_name          = "${local.name_prefix}-ingestion-dlq-nonempty"
  alarm_description   = "One or more documents failed ingestion retries and landed in the SQS DLQ."
  namespace           = "AWS/SQS"
  metric_name         = "ApproximateNumberOfMessagesVisible"
  statistic           = "Maximum"
  period              = 60
  evaluation_periods  = 1
  threshold           = 0
  comparison_operator = "GreaterThanThreshold"

  dimensions = {
    QueueName = aws_sqs_queue.ingestion_dlq.name
  }
}

# --- CRAG Telemetry Log Metric Filters (Zero Hot-Path Latency) ---

locals {
  rag_metrics_namespace = "ProductionRAG/${var.environment}"
}

resource "aws_cloudwatch_log_metric_filter" "rag_query_total" {
  name           = "${local.name_prefix}-rag-query-total"
  pattern        = "{ $.event = \"rag_query_completed\" }"
  log_group_name = aws_cloudwatch_log_group.api.name

  metric_transformation {
    name          = "RagQueryTotal"
    namespace     = local.rag_metrics_namespace
    value         = "1"
    default_value = "0"
  }
}

resource "aws_cloudwatch_log_metric_filter" "rag_query_abstained" {
  name           = "${local.name_prefix}-rag-query-abstained"
  pattern        = "{ $.event = \"rag_query_completed\" && $.abstained IS TRUE }"
  log_group_name = aws_cloudwatch_log_group.api.name

  metric_transformation {
    name          = "RagQueryAbstained"
    namespace     = local.rag_metrics_namespace
    value         = "1"
    default_value = "0"
  }
}

resource "aws_cloudwatch_log_metric_filter" "rag_crag_retries" {
  name           = "${local.name_prefix}-rag-crag-retries"
  pattern        = "{ $.event = \"rag_query_completed\" }"
  log_group_name = aws_cloudwatch_log_group.api.name

  metric_transformation {
    name      = "RagCragRetries"
    namespace = local.rag_metrics_namespace
    value     = "$.crag_retries"
  }
}

resource "aws_cloudwatch_log_metric_filter" "rag_pre_stream_ttft_ms" {
  name           = "${local.name_prefix}-rag-pre-stream-ttft-ms"
  pattern        = "{ $.event = \"rag_query_completed\" && $.ttft_ms >= 0 }"
  log_group_name = aws_cloudwatch_log_group.api.name

  metric_transformation {
    name      = "RagPreStreamTtftMs"
    namespace = local.rag_metrics_namespace
    value     = "$.ttft_ms"
    unit      = "Milliseconds"
  }
}

resource "aws_cloudwatch_metric_alarm" "rag_abstention_rate_high" {
  alarm_name          = "${local.name_prefix}-rag-abstention-rate-high"
  alarm_description   = "CRAG abstention rate exceeded 25% over 15 minutes; check for retrieval drift, corpus gaps, or strict grading."
  evaluation_periods  = 3
  threshold           = 25
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"

  metric_query {
    id          = "abstention_rate"
    expression  = "IF(total > 0, (abstained / total) * 100, 0)"
    label       = "Abstention Rate (%)"
    return_data = true
  }

  metric_query {
    id = "abstained"
    metric {
      metric_name = "RagQueryAbstained"
      namespace   = local.rag_metrics_namespace
      period      = 300
      stat        = "Sum"
    }
  }

  metric_query {
    id = "total"
    metric {
      metric_name = "RagQueryTotal"
      namespace   = local.rag_metrics_namespace
      period      = 300
      stat        = "Sum"
    }
  }
}

resource "aws_cloudwatch_dashboard" "rag_observability" {
  dashboard_name = "${local.name_prefix}-rag-observability"

  dashboard_body = jsonencode({
    widgets = [
      {
        type   = "metric"
        x      = 0
        y      = 0
        width  = 12
        height = 6
        properties = {
          title  = "CRAG Abstention Rate (%) & Retries"
          region = var.aws_region
          period = 300
          metrics = [
            [{ expression = "IF(m2 > 0, (m1 / m2) * 100, 0)", label = "Abstention Rate (%)", id = "e1" }],
            [local.rag_metrics_namespace, "RagQueryAbstained", { id = "m1", stat = "Sum", visible = false }],
            [local.rag_metrics_namespace, "RagQueryTotal", { id = "m2", stat = "Sum", visible = false }],
            [local.rag_metrics_namespace, "RagCragRetries", { stat = "Sum", label = "CRAG Retries" }]
          ]
        }
      },
      {
        type   = "metric"
        x      = 12
        y      = 0
        width  = 12
        height = 6
        properties = {
          title  = "SSE Pre-Stream TTFT (ms)"
          region = var.aws_region
          period = 300
          metrics = [
            [local.rag_metrics_namespace, "RagPreStreamTtftMs", { stat = "p50", label = "TTFT p50 (ms)" }],
            [local.rag_metrics_namespace, "RagPreStreamTtftMs", { stat = "p95", label = "TTFT p95 (ms)" }]
          ]
        }
      },
      {
        type   = "metric"
        x      = 0
        y      = 6
        width  = 24
        height = 6
        properties = {
          title  = "ALB Latency, 5xx Errors & Ingestion DLQ"
          region = var.aws_region
          period = 60
          metrics = [
            ["AWS/ApplicationELB", "TargetResponseTime", "LoadBalancer", aws_lb.alb.arn_suffix, { stat = "p95", label = "ALB p95 (s)" }],
            ["AWS/ApplicationELB", "HTTPCode_Target_5XX_Count", "LoadBalancer", aws_lb.alb.arn_suffix, { stat = "Sum", label = "ALB 5xx" }],
            ["AWS/SQS", "ApproximateNumberOfMessagesVisible", "QueueName", aws_sqs_queue.ingestion_dlq.name, { stat = "Maximum", label = "SQS DLQ Visible" }]
          ]
        }
      }
    ]
  })
}
