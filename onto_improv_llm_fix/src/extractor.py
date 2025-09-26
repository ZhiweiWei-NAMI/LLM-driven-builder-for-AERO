"""
Enhanced Extractor Module for Ontology Improvement Pipeline

This module implements the enhanced Extractor class which performs S2 stage:
- Extracts knowledge graphs from domain-classified text
- Implements deduplication logic to avoid extracting similar knowledge nodes
- Uses semantic similarity analysis for duplicate detection
"""

import asyncio
import json
import logging
import re
from typing import Dict, List, Optional, Set, Tuple
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .llm_service import LLMService

logger = logging.getLogger(__name__)


class EnhancedExtractor:
    """
    Enhanced knowledge graph extraction agent with deduplication.
    
    This class implements the S2 stage of the pipeline:
    - Extracts structured knowledge from domain-classified text
    - Maintains a knowledge base of extracted entities
    - Performs semantic deduplication to avoid redundant extractions
    """
    
    def __init__(self, llm_service: LLMService, ontology_handler, 
                 similarity_threshold: float = 0.85, max_text_length: int = 8000):
        """
        Initialize the Enhanced Extractor.
        
        Args:
            llm_service (LLMService): LLM service instance
            ontology_handler: Ontology handler for domain-specific schemas
            similarity_threshold (float): Threshold for semantic similarity detection
            max_text_length (int): Maximum text length to process
        """
        self.llm_service = llm_service
        self.ontology_handler = ontology_handler
        self.similarity_threshold = similarity_threshold
        self.max_text_length = max_text_length
        
        # Initialize sentence transformer for similarity analysis
        try:
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Sentence transformer model loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load sentence transformer: {e}")
            self.sentence_model = None
        
        # Knowledge base for deduplication
        self.extracted_entities = {
            'peo': [],  # Physical environment entities
            'info': [], # Information environment entities  
            'lro': []   # Legal rules entities
        }
        
        # Entity embeddings for similarity comparison
        self.entity_embeddings = {
            'peo': [],
            'info': [],
            'lro': []
        }
        
        self.stats = {
            'total_processed': 0,
            'successful_extractions': 0,
            'duplicates_detected': 0,
            'entities_extracted': 0,
            'errors': 0
        }
    
    def _get_domain_schema(self, domain: str) -> str:
        """Get domain-specific ontology schema by reading TTL files."""
        from rdflib import Graph, Namespace, RDF, RDFS, OWL
        from pathlib import Path

        domain_files = {
            'peo': 'data/input/ontology/lapeo.ttl',
            'info': 'data/input/ontology/lainfo.ttl',
            'lro': 'data/input/ontology/larule.ttl'
        }

        if domain not in domain_files:
            return "Unknown domain"

        ttl_file = Path(domain_files[domain])
        if not ttl_file.exists():
            return f"TTL file not found: {ttl_file}"

        try:
            # Load the TTL file
            graph = Graph()
            graph.parse(ttl_file, format='turtle')

            # Define namespaces
            SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")

            # Extract classes with their labels and comments
            entities = []

            # Query for all classes
            for subj in graph.subjects(RDF.type, OWL.Class):
                entity_info = {'uri': str(subj), 'labels': [], 'comments': []}

                # Get labels (rdfs:label)
                for label in graph.objects(subj, RDFS.label):
                    entity_info['labels'].append(str(label))

                # Get definitions (skos:definition)
                for definition in graph.objects(subj, SKOS.definition):
                    entity_info['comments'].append(str(definition))

                # Only include entities that have labels
                if entity_info['labels']:
                    entities.append(entity_info)

            # Format the output
            schema_lines = [f"=== {domain.upper()} DOMAIN ENTITIES ==="]

            for entity in entities:  # Limit to first 50 entities to avoid too many tokens
                # Get the class name from URI
                class_name = entity['uri'].split('#')[-1] if '#' in entity['uri'] else entity['uri'].split('/')[-1]

                # Get primary label (prefer English)
                primary_label = ""
                if entity['labels']:
                    # Try to find English label first
                    en_labels = [l for l in entity['labels'] if l.endswith('@en')]
                    if en_labels:
                        primary_label = en_labels[0].replace('@en', '')
                    else:
                        primary_label = entity['labels'][0].split('@')[0]

                # Get first comment/definition (prefer English)
                primary_comment = ""
                if entity['comments']:
                    # Try to find English comment first
                    en_comments = [c for c in entity['comments'] if c.endswith('@en')]
                    if en_comments:
                        primary_comment = en_comments[0].replace('@en', '')
                    else:
                        primary_comment = entity['comments'][0].split('@')[0]

                    # Truncate long comments
                    if len(primary_comment) > 200:
                        primary_comment = primary_comment[:200] + "..."

                # Format the entity
                if primary_comment:
                    schema_lines.append(f"- {class_name}: {primary_label} - {primary_comment}")
                else:
                    schema_lines.append(f"- {class_name}: {primary_label}")

            return "\n".join(schema_lines)

        except Exception as e:
            logger.error(f"Error reading TTL file {ttl_file}: {e}")
            return f"Error reading TTL file: {e}"
    
    def _create_extraction_prompt(self, text: str, domain: str, schema: str) -> str:
        """Create extraction prompt for knowledge graph generation."""
        return f"""
You are an expert knowledge engineer specializing in {domain} domain ontology extraction.

TASK: Extract structured knowledge from the provided text and generate a valid JSON-LD knowledge graph.

DOMAIN: {domain}
DOMAIN DESCRIPTION: {self._get_domain_description(domain)}

ONTOLOGY SCHEMA:
{schema}

KEY SCHEMA PATTERNS FOR QUANTITIES:
- To extract numerical values with units (e.g., '50 dBA', '120 meters'), use the 'lapeo:QuantitativeValue' class.
- An instance of 'lapeo:QuantitativeValue' must have:
  - "lapeo:numericValue" (typed as xsd:decimal or xsd:integer) for the number.
  - "lapeo:hasUnit" (string) for the unit.
- The entity being described should link to this 'lapeo:QuantitativeValue' instance using an appropriate object property (e.g., 'larule:hasMaxValue', 'aero:hasQuantityValue').

EXTRACTION RULES:
1. Analyze the text to identify key entities (organizations, regulations, locations), concepts (noise, zones), and their relationships.
2. Map these elements to the most specific and appropriate ontology classes from the schema.
3. For all quantitative data (limits, dimensions, weights), create a dedicated 'lapeo:QuantitativeValue' entity. Extract the numerical value into 'lapeo:numericValue' and the unit into 'lapeo:hasUnit'. Ensure the numerical value is a JSON number, not a string.
4. Create meaningful, unique entity IDs using domain prefixes.
5. Include 'rdfs:label' and 'rdfs:comment' for each entity, using English.
6. Establish relationships between entities using the properties defined in the ontology.
7. Focus specifically on {domain}-domain aspects and ignore irrelevant content.
8. If no relevant content is found, return a minimal valid JSON-LD structure.

OUTPUT FORMAT REQUIREMENTS:
- Must be valid JSON-LD format.
- The @context must define all used prefixes and specify the data types for quantitative properties to ensure numbers are not treated as strings (e.g., "@type": "xsd:decimal").
- The @graph must be an array of extracted entity objects.
- Each entity must have @id, @type, rdfs:label, and rdfs:comment.
- Use proper JSON syntax with correct quotes and commas.
- Do NOT wrap the output in markdown code blocks or include any explanatory text.

EXAMPLE OF CORRECT QUANTITY EXTRACTION:
{{
  "@context": {{
    "larule": "http://www.larule-ontology.org#",
    "lapeo": "http://example.org/lapeo#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "lapeo:numericValue": {{
      "@id": "lapeo:numericValue",
      "@type": "xsd:decimal"
    }},
    "larule:hasMaxValue": {{
      "@id": "larule:hasMaxValue",
      "@type": "@id"
    }},
    "larule:appliesTo": {{
      "@id": "larule:appliesTo",
      "@type": "@id"
    }}
  }},
  "@graph": [
    {{
      "@id": "larule:NoiseConstraint_School",
      "@type": "larule:Constraint",
      "rdfs:label": "Noise Constraint for School Area",
      "rdfs:comment": "The noise limit for UAVs over school teaching areas is 50 dBA.",
      "larule:appliesTo": {{ "@id": "lapeo:SchoolTeachingArea" }},
      "larule:hasMaxValue": {{ "@id": "lapeo:NoiseValue_50dBA" }}
    }},
    {{
      "@id": "lapeo:NoiseValue_50dBA",
      "@type": "lapeo:QuantitativeValue",
      "rdfs:label": "50 dBA",
      "rdfs:comment": "The maximum A-weighted equivalent sound level permitted in school teaching areas.",
      "lapeo:numericValue": 50.0,
      "lapeo:hasUnit": "dBA"
    }},
    {{
        "@id": "lapeo:SchoolTeachingArea",
        "@type": "lapeo:SensitiveArea",
        "rdfs:label": "School Teaching Area",
        "rdfs:comment": "An area designated for educational activities, subject to strict noise regulations."
    }}
  ]
}}

TEXT TO ANALYZE:
{text}

JSON-LD OUTPUT:
        """
    def _get_domain_description(self, domain: str) -> str:
        """Get description for domain."""
        descriptions = {
            'peo': 'Physical Environment Observation - physical aspects, sensors, aircraft, weather, terrain',
            'info': 'Information Environment - data systems, communication, software, networks',
            'lro': 'Legal Rules and Operations - regulations, procedures, standards, compliance'
        }
        return descriptions.get(domain, 'Unknown domain')

    def _clean_json_response(self, response: str) -> str:
        """
        Clean JSON response by removing markdown code block formatting and other artifacts.

        Args:
            response (str): Raw response that may contain markdown formatting

        Returns:
            str: Cleaned JSON string
        """
        if not response or not response.strip():
            raise ValueError("Empty response received")

        # Remove leading/trailing whitespace
        response = response.strip()

        # Check if response is wrapped in markdown code blocks
        if response.startswith('```json'):
            # Find the end of the opening code block
            start_idx = response.find('\n', 7)  # After '```json'
            if start_idx == -1:
                start_idx = 7
            else:
                start_idx += 1

            # Find the closing code block
            end_idx = response.rfind('```')
            if end_idx > start_idx:
                response = response[start_idx:end_idx]
        elif response.startswith('```'):
            # Handle generic code blocks
            start_idx = response.find('\n', 3)  # After '```'
            if start_idx == -1:
                start_idx = 3
            else:
                start_idx += 1

            end_idx = response.rfind('```')
            if end_idx > start_idx:
                response = response[start_idx:end_idx]

        # Remove any remaining leading/trailing whitespace
        response = response.strip()

        # Handle cases where LLM adds explanatory text before JSON
        # Look for the first '{' character
        json_start = response.find('{')
        if json_start > 0:
            response = response[json_start:]

        # Handle cases where LLM adds explanatory text after JSON
        # Find the last '}' character
        json_end = response.rfind('}')
        if json_end > 0 and json_end < len(response) - 1:
            response = response[:json_end + 1]

        if not response:
            raise ValueError("No JSON content found in response")

        return response
    
    def _extract_entity_labels(self, jsonld_str: str) -> List[str]:
        """Extract entity labels from JSON-LD for similarity comparison."""
        try:
            data = json.loads(jsonld_str)
            labels = []
            
            def extract_labels_recursive(obj):
                if isinstance(obj, dict):
                    # Extract rdfs:label values
                    if 'rdfs:label' in obj:
                        label_val = obj['rdfs:label']
                        if isinstance(label_val, str):
                            labels.append(label_val)
                        elif isinstance(label_val, dict) and '@value' in label_val:
                            labels.append(label_val['@value'])
                    
                    # Extract @id values as potential labels
                    if '@id' in obj:
                        id_val = obj['@id']
                        if isinstance(id_val, str) and not id_val.startswith('http'):
                            labels.append(id_val)
                    
                    # Recurse into nested objects
                    for value in obj.values():
                        extract_labels_recursive(value)
                        
                elif isinstance(obj, list):
                    for item in obj:
                        extract_labels_recursive(item)
            
            extract_labels_recursive(data)
            return labels
            
        except Exception as e:
            logger.warning(f"Error extracting labels from JSON-LD: {e}")
            return []
    
    def _check_similarity(self, new_labels: List[str], existing_labels: List[str]) -> float:
        """Check semantic similarity between new and existing entity labels."""
        if not self.sentence_model or not new_labels or not existing_labels:
            return 0.0
        
        try:
            # Combine labels into text representations
            new_text = " ".join(new_labels)
            existing_text = " ".join(existing_labels)
            
            # Generate embeddings
            embeddings = self.sentence_model.encode([new_text, existing_text])
            
            # Calculate cosine similarity
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            return float(similarity)
            
        except Exception as e:
            logger.warning(f"Error calculating similarity: {e}")
            return 0.0
    
    def _is_duplicate(self, jsonld_str: str, domain: str) -> Tuple[bool, float]:
        """Check if extracted knowledge is duplicate of existing entities."""
        new_labels = self._extract_entity_labels(jsonld_str)
        if not new_labels:
            return False, 0.0
        
        max_similarity = 0.0
        
        # Check against existing entities in the same domain
        for existing_entity in self.extracted_entities[domain]:
            existing_labels = self._extract_entity_labels(existing_entity)
            similarity = self._check_similarity(new_labels, existing_labels)
            max_similarity = max(max_similarity, similarity)
            
            if similarity >= self.similarity_threshold:
                logger.info(f"Duplicate detected with similarity {similarity:.3f}")
                return True, similarity
        
        return False, max_similarity
    
    async def _refine_extraction(self, original_text: str, domain: str, 
                               similar_entity: str, similarity: float) -> Optional[str]:
        """Ask LLM to refine extraction considering similar existing entity."""
        refine_prompt = f"""You previously extracted similar knowledge from another text. 

Original text to extract from:
{original_text}

Existing similar entity (similarity: {similarity:.3f}):
{similar_entity}

Task: 
1. Compare the new text with the existing entity
2. If they represent the same concept, return "DUPLICATE"
3. If they are different but related, extract only the NEW/UNIQUE aspects
4. Generate JSON-LD for only the new information

Response:"""
        
        try:
            response = await self.llm_service.query_async(refine_prompt, "refinement")
            
            if response.strip().upper() == "DUPLICATE":
                return None  # Skip this extraction
            
            return response.strip()
            
        except Exception as e:
            logger.error(f"Error in extraction refinement: {e}")
            return None
    
    async def extract_knowledge(self, text: str, domain: str) -> Optional[Dict[str, any]]:
        """
        Extract knowledge graph from domain-classified text.
        
        Args:
            text (str): Input text (should be in English)
            domain (str): Domain classification (peo, info, lro)
            
        Returns:
            Optional[Dict[str, any]]: Extraction results with knowledge graph
        """
        try:
            self.stats['total_processed'] += 1
            
            # Truncate text if too long
            if len(text) > self.max_text_length:
                text = text[:self.max_text_length] + "..."
            
            # Get domain-specific schema
            schema = self._get_domain_schema(domain)
            
            # Create extraction prompt
            prompt = self._create_extraction_prompt(text, domain, schema)
            
            # Extract knowledge graph
            response = await self.llm_service.query_async(prompt, f"extraction_{domain}")
            
            # Clean and validate JSON-LD
            try:
                cleaned_response = self._clean_json_response(response)
                json.loads(cleaned_response)
                response = cleaned_response  # Use the cleaned version
            except ValueError as e:
                logger.warning(f"Response cleaning failed: {e}, skipping extraction")
                return None
            except json.JSONDecodeError as e:
                logger.warning(f"Invalid JSON-LD generated: {e}")
                logger.debug(f"Problematic response (first 200 chars): {response[:200]}")
                return None
            
            # Check for duplicates
            is_duplicate, similarity = self._is_duplicate(response, domain)
            
            if is_duplicate:
                self.stats['duplicates_detected'] += 1
                logger.info(f"Duplicate knowledge detected (similarity: {similarity:.3f}), attempting refinement")
                
                # Try to refine the extraction
                refined_response = await self._refine_extraction(text, domain, response, similarity)
                if refined_response is None:
                    logger.info("Extraction marked as duplicate, skipping")
                    return None
                response = refined_response
            
            # Store the new entity
            self.extracted_entities[domain].append(response)
            
            # Update statistics
            self.stats['successful_extractions'] += 1
            entity_labels = self._extract_entity_labels(response)
            self.stats['entities_extracted'] += len(entity_labels)
            
            result = {
                'domain': domain,
                'jsonld': response,
                'entity_count': len(entity_labels),
                'is_duplicate': is_duplicate,
                'similarity_score': similarity,
                'success': True
            }
            
            logger.debug(f"S2 extraction completed: domain={domain}, entities={len(entity_labels)}")
            return result
            
        except Exception as e:
            logger.error(f"Error in knowledge extraction: {e}")
            self.stats['errors'] += 1
            return {
                'domain': domain,
                'jsonld': None,
                'entity_count': 0,
                'is_duplicate': False,
                'similarity_score': 0.0,
                'success': False,
                'error': str(e)
            }
    
    async def batch_extract(self, text_domain_pairs: List[Tuple[str, str]], 
                          max_concurrent: int = 3) -> List[Dict[str, any]]:
        """
        Extract knowledge from multiple texts in parallel.
        
        Args:
            text_domain_pairs (List[Tuple[str, str]]): List of (text, domain) pairs
            max_concurrent (int): Maximum concurrent requests
            
        Returns:
            List[Dict[str, any]]: List of extraction results
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def extract_with_semaphore(text: str, domain: str) -> Dict[str, any]:
            async with semaphore:
                return await self.extract_knowledge(text, domain)
        
        # Process all texts concurrently
        tasks = [extract_with_semaphore(text, domain) for text, domain in text_domain_pairs]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Error processing text {i}: {result}")
                text, domain = text_domain_pairs[i]
                processed_results.append({
                    'domain': domain,
                    'jsonld': None,
                    'entity_count': 0,
                    'is_duplicate': False,
                    'similarity_score': 0.0,
                    'success': False,
                    'error': str(result)
                })
            elif isinstance(result, dict):
                processed_results.append(result)
        
        return processed_results
    
    def get_stats(self) -> Dict[str, any]:
        """Get processing statistics."""
        stats = self.stats.copy()
        stats['knowledge_base_size'] = {
            domain: len(entities) for domain, entities in self.extracted_entities.items()
        }
        return stats
    
    def reset_stats(self):
        """Reset processing statistics."""
        for key in self.stats:
            self.stats[key] = 0
    
    def clear_knowledge_base(self):
        """Clear the knowledge base (for testing or reset)."""
        for domain in self.extracted_entities:
            self.extracted_entities[domain].clear()
            self.entity_embeddings[domain].clear()
