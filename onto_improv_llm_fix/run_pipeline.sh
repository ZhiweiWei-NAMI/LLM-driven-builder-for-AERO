#!/bin/bash

# Ontology Improvement Pipeline Runner
# This script runs the ontology improvement pipeline with the specified Python environment

# Set Python path
PYTHON_PATH="python_path"

# Check if Python path exists
if [ ! -f "$PYTHON_PATH" ]; then
    echo "❌ Error: Python executable not found at $PYTHON_PATH"
    echo "Please check the Python path in the configuration"
    exit 1
fi

echo "🚀 Starting Ontology Improvement Pipeline"
echo "Using Python: $PYTHON_PATH"
echo "Working directory: $(pwd)"
echo "=" * 60

# Check if required files exist
if [ ! -f "main.py" ]; then
    echo "❌ Error: main.py not found"
    exit 1
fi

if [ ! -f "config/config.yaml" ]; then
    echo "❌ Error: config/config.yaml not found"
    exit 1
fi

if [ ! -f ".env" ]; then
    echo "⚠️  Warning: .env file not found, using system environment variables"
fi

# Set environment variables if provided as arguments
if [ ! -z "$1" ]; then
    export SAMPLE_SIZE="$1"
    echo "📊 Sample size set to: $SAMPLE_SIZE"
fi

if [ ! -z "$2" ]; then
    export START_INDEX="$2"
    echo "📍 Start index set to: $START_INDEX"
fi

if [ ! -z "$3" ]; then
    export BATCH_SIZE="$3"
    echo "📦 Batch size set to: $BATCH_SIZE"
fi

# Create output directories if they don't exist
mkdir -p data/output/logs
mkdir -p data/output/extracted_triples
mkdir -p data/output/edit_suggestions
mkdir -p data/output/classifications
mkdir -p data/output/ontology_checks

echo "📁 Output directories created"

# Run the pipeline
echo "🔄 Running pipeline..."
$PYTHON_PATH main.py

# Check exit status
if [ $? -eq 0 ]; then
    echo "✅ Pipeline completed successfully!"
else
    echo "❌ Pipeline failed with exit code $?"
    exit 1
fi
