# Ontology Improvement Pipeline - Refactored Version

A refactored and enhanced pipeline for improving low-altitude aviation ontologies using Large Language Models. This version implements a three-stage process with intelligent deduplication and cautious ontology updates.

## Overview

The refactored pipeline implements a streamlined three-stage process:

1. **Translation & Classification** - Standardize text to English and classify into low-altitude domains
2. **Knowledge Graph Extraction** - Extract structured knowledge with deduplication
3. **Cautious Ontology Updates** - Semantic analysis and conservative ontology updates

## Project Structure


```
onto_improv_llm/
├── main.py                     # Main pipeline orchestrator
├── run_pipeline.sh             # Shell script runner with Python prefix
├── requirements.txt            # Python dependencies
├── README.md
├── PROJECT_STRUCTURE.md
├── config/
│   └── config.yaml             # Pipeline configuration
├── src/ 
│   ├── __init__.py             # Module exports
│   ├── file_parser.py          # MD file parser
│   ├── classifier.py           # Translation & classification
│   ├── extractor.py            # Knowledge graph extraction
│   ├── editor.py               # Ontology updates
│   ├── llm_service.py          # LLM API abstraction
│   └── ontology_handler.py     # Ontology management
└── data/ 
    ├── input/
    │   ├── data/
    │   │   ├── md/             # Markdown files
    │   │   └── md_old/
    │   └── ontology/           # Domain ontologies
    │       ├── lapeo.ttl
    │       ├── lainfo.ttl 
    │       ├── larule.ttl
    │       └── core.ttl
    ├── output/                 # Generated results
    │   ├── extracted_triples/
    │   ├── edit_suggestions/
    │   ├── classifications/
    │   ├── ontology_checks/
    │   └── logs/
    └── cache/                  # Cached data
```

## Architecture

### Core Components

- **FileParser** - Unified parser for MD files from `data/input/data/`
- **Classifier** - Text translation and domain classification (peo, info, lro)
- **EnhancedExtractor** - Knowledge graph extraction with semantic deduplication
- **EnhancedEditor** - Cautious ontology updates with similarity analysis

### Domain Classification

The pipeline classifies text into three low-altitude aviation domains:

- **peo** (Physical Environment Observation): Weather, terrain, aircraft, sensors, navigation
- **info** (Information Environment): Data systems, communication, software, networks
- **lro** (Legal Rules and Operations): Regulations, procedures, standards, compliance

### Running the Pipeline

bash ./run_pipeline.sh [SAMPLE_SIZE] [START_INDEX] [BATCH_SIZE]

## Configuration

Key configuration options in `config/config.yaml`:


## Dependencies

See `requirements.txt` for complete list.
