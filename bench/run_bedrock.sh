#!/usr/bin/env bash
# Rerun a subset of the benchmark against a real model on Amazon Bedrock.
# Credentials come from the standard AWS environment (for example AWS_PROFILE); nothing is hardcoded here.
#   AWS_PROFILE=my-profile bench/run_bedrock.sh --tasks-per-template 2 --max-usd 2.8
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_REGION="${AWS_REGION:-us-west-2}"
export BEDROCK_MODEL_ID="${BEDROCK_MODEL_ID:-us.anthropic.claude-sonnet-4-6}"
exec uv run python bench/run_bedrock.py "$@"
