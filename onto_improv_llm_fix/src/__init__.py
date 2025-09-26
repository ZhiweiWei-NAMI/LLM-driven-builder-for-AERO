"""
Orion Pipeline - LAPEO Ontology Enrichment System

A modular Python application for enriching OWL/RDF ontologies using Large Language Models.
The pipeline processes natural language text to extract structured information and suggest
ontology enhancements.

Modules:
- ontology_handler: Interface for ontology loading and manipulation
- llm_service: Generic wrapper for LLM API interactions
- discriminator: Text relevance filtering
- extractor: RDF triple extraction from text
- editor: Ontology enhancement suggestions
"""

__version__ = "1.0.0"
__author__ = "Orion Pipeline Team"
__description__ = "Data-Driven Ontology Enrichment Pipeline"

# Import main classes for easy access
from .ontology_handler import OntologyHandler
from .llm_service import LLMService
from .file_parser import FileParser
from .classifier import Classifier
from .extractor import EnhancedExtractor
from .editor import EnhancedEditor

__all__ = [
    "OntologyHandler",
    "LLMService",
    "FileParser",
    "Classifier",
    "EnhancedExtractor",
    "EnhancedEditor"
]
