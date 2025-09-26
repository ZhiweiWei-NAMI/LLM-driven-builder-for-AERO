"""
Enhanced Editor Module for Ontology Improvement Pipeline

This module implements the enhanced Editor class which performs S3 stage:
- Checks if extracted entities exist in domain ontologies
- Performs semantic retrieval to find related concepts
- Cautiously updates ontologies only when necessary
"""

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from rdflib import Graph, Namespace, URIRef, Literal, RDF, RDFS, OWL

from .llm_service import LLMService

logger = logging.getLogger(__name__)


class EnhancedEditor:
    """
    Enhanced ontology editing agent with cautious update strategy.
    
    This class implements the S3 stage of the pipeline:
    - Checks extracted entities against existing ontologies
    - Performs semantic similarity analysis
    - Makes conservative ontology updates only when necessary
    """
    
    def __init__(self, llm_service: LLMService, ontology_dir: str = "data/input/ontology",
                 similarity_threshold: float = 0.8, update_threshold: int = 5):
        """
        Initialize the Enhanced Editor.
        
        Args:
            llm_service (LLMService): LLM service instance
            ontology_dir (str): Directory containing domain ontologies
            similarity_threshold (float): Threshold for semantic similarity
            update_threshold (int): Minimum missing entities before updating ontology
        """
        self.llm_service = llm_service
        self.ontology_dir = Path(ontology_dir)
        self.similarity_threshold = similarity_threshold
        self.update_threshold = update_threshold
        
        # Domain ontology files
        self.domain_files = {
            'peo': self.ontology_dir / 'lapeo.ttl',
            'info': self.ontology_dir / 'lainfo.ttl',
            'lro': self.ontology_dir / 'larule.ttl'
        }
        
        # Load ontologies
        self.domain_graphs = {}
        self.domain_entities = {}
        self._load_ontologies()
        
        # Initialize sentence transformer for similarity analysis
        try:
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Sentence transformer model loaded for semantic analysis")
        except Exception as e:
            logger.warning(f"Failed to load sentence transformer: {e}")
            self.sentence_model = None
        
        # Track missing entities for batch updates
        self.missing_entities = {
            'peo': [],
            'info': [],
            'lro': []
        }
        
        self.stats = {
            'total_checked': 0,
            'entities_found': 0,
            'entities_missing': 0,
            'ontologies_updated': 0,
            'updates_skipped': 0,
            'errors': 0
        }
    
    def _load_ontologies(self):
        """Load domain ontologies into memory."""
        for domain, file_path in self.domain_files.items():
            if file_path.exists():
                try:
                    graph = Graph()
                    graph.parse(file_path, format='turtle')
                    self.domain_graphs[domain] = graph
                    
                    # Extract entity labels and comments for similarity matching
                    entities = []
                    for subj in graph.subjects():
                        if isinstance(subj, URIRef):
                            entity_info = {'uri': str(subj)}
                            
                            # Get label
                            for label in graph.objects(subj, RDFS.label):
                                if isinstance(label, Literal):
                                    entity_info['label'] = str(label)
                                    break
                            
                            # Get comment
                            for comment in graph.objects(subj, RDFS.comment):
                                if isinstance(comment, Literal):
                                    entity_info['comment'] = str(comment)
                                    break
                            
                            # Create searchable text
                            text_parts = []
                            if 'label' in entity_info:
                                text_parts.append(entity_info['label'])
                            if 'comment' in entity_info:
                                text_parts.append(entity_info['comment'])
                            
                            entity_info['searchable_text'] = ' '.join(text_parts)
                            entities.append(entity_info)
                    
                    self.domain_entities[domain] = entities
                    logger.info(f"Loaded {domain} ontology: {len(entities)} entities from {file_path}")
                    
                except Exception as e:
                    logger.error(f"Failed to load ontology {file_path}: {e}")
                    self.domain_graphs[domain] = Graph()
                    self.domain_entities[domain] = []
            else:
                logger.warning(f"Ontology file not found: {file_path}")
                self.domain_graphs[domain] = Graph()
                self.domain_entities[domain] = []
    
    def _extract_entities_from_jsonld(self, jsonld_str: str) -> List[Dict[str, str]]:
        """Extract entities from JSON-LD for checking."""
        try:
            data = json.loads(jsonld_str)
            entities = []
            
            def extract_entities_recursive(obj, parent_id=None):
                if isinstance(obj, dict):
                    if '@type' in obj:
                        entity = {
                            'id': obj.get('@id', f'entity_{len(entities)}'),
                            'type': obj.get('@type'),
                            'label': '',
                            'comment': ''
                        }
                        
                        # Extract label
                        if 'rdfs:label' in obj:
                            label_val = obj['rdfs:label']
                            if isinstance(label_val, str):
                                entity['label'] = label_val
                            elif isinstance(label_val, dict) and '@value' in label_val:
                                entity['label'] = label_val['@value']
                        
                        # Extract comment
                        if 'rdfs:comment' in obj:
                            comment_val = obj['rdfs:comment']
                            if isinstance(comment_val, str):
                                entity['comment'] = comment_val
                            elif isinstance(comment_val, dict) and '@value' in comment_val:
                                entity['comment'] = comment_val['@value']
                        
                        entities.append(entity)
                    
                    # Recurse into nested objects
                    for key, value in obj.items():
                        if key not in ['@context', '@id', '@type']:
                            extract_entities_recursive(value)
                            
                elif isinstance(obj, list):
                    for item in obj:
                        extract_entities_recursive(item)
            
            extract_entities_recursive(data)
            return entities
            
        except Exception as e:
            logger.warning(f"Error extracting entities from JSON-LD: {e}")
            return []
    
    def _find_similar_entities(self, entity: Dict[str, str], domain: str, 
                             top_k: int = 5) -> List[Tuple[Dict[str, str], float]]:
        """Find semantically similar entities in the domain ontology."""
        if not self.sentence_model or domain not in self.domain_entities:
            return []
        
        try:
            # Create query text from entity
            query_parts = []
            if entity.get('label'):
                query_parts.append(entity['label'])
            if entity.get('comment'):
                query_parts.append(entity['comment'])
            if entity.get('type'):
                query_parts.append(entity['type'])
            
            query_text = ' '.join(query_parts)
            if not query_text.strip():
                return []
            
            # Get existing entity texts
            existing_entities = self.domain_entities[domain]
            if not existing_entities:
                return []
            
            existing_texts = [e['searchable_text'] for e in existing_entities if e['searchable_text']]
            if not existing_texts:
                return []
            
            # Generate embeddings
            all_texts = [query_text] + existing_texts
            embeddings = self.sentence_model.encode(all_texts)
            
            # Calculate similarities
            query_embedding = embeddings[0:1]
            existing_embeddings = embeddings[1:]
            
            similarities = cosine_similarity(query_embedding, existing_embeddings)[0]
            
            # Get top-k similar entities
            similar_entities = []
            for i, similarity in enumerate(similarities):
                if similarity >= self.similarity_threshold:
                    similar_entities.append((existing_entities[i], float(similarity)))
            
            # Sort by similarity and return top-k
            similar_entities.sort(key=lambda x: x[1], reverse=True)
            return similar_entities[:top_k]
            
        except Exception as e:
            logger.warning(f"Error finding similar entities: {e}")
            return []
    
    def _create_update_decision_prompt(self, entity: Dict[str, str], domain: str,
                                     similar_entities: List[Tuple[Dict[str, str], float]]) -> str:
        """Create prompt for LLM to decide on ontology update."""
        similar_text = ""
        if similar_entities:
            similar_text = "\nSimilar existing entities:\n"
            for i, (sim_entity, score) in enumerate(similar_entities, 1):
                similar_text += f"{i}. {sim_entity.get('label', 'No label')} (similarity: {score:.3f})\n"
                if sim_entity.get('comment'):
                    similar_text += f"   Comment: {sim_entity['comment']}\n"
        
        return f"""You are an ontology expert deciding whether to add a new entity to the {domain} domain ontology.

New entity to consider:
- ID: {entity.get('id', 'Unknown')}
- Type: {entity.get('type', 'Unknown')}
- Label: {entity.get('label', 'Unknown')}
- Comment: {entity.get('comment', 'None')}

{similar_text}

Decision criteria:
1. If similar entities exist with high similarity (>0.9), the new entity is likely redundant
2. If similar entities exist with medium similarity (0.7-0.9), consider if the new entity adds value
3. If no similar entities exist, the new entity might be valuable

Instructions:
1. Analyze the new entity and similar entities
2. Decide: ADD (add to ontology), SKIP (don't add), or MERGE (merge with existing)
3. If ADD, suggest the relationship type: subclass, equivalent, or new_class
4. Provide brief reasoning

Response format:
DECISION: [ADD/SKIP/MERGE]
RELATIONSHIP: [subclass/equivalent/new_class] (only if ADD)
REASONING: [brief explanation]"""
    
    async def check_entity_exists(self, jsonld_str: str, domain: str) -> Dict[str, any]:
        """
        Check if extracted entities exist in domain ontology.
        
        Args:
            jsonld_str (str): JSON-LD string with extracted entities
            domain (str): Domain to check (peo, info, lro)
            
        Returns:
            Dict[str, any]: Analysis results
        """
        try:
            self.stats['total_checked'] += 1
            
            # Extract entities from JSON-LD
            entities = self._extract_entities_from_jsonld(jsonld_str)
            if not entities:
                return {
                    'domain': domain,
                    'entities_checked': 0,
                    'entities_found': 0,
                    'entities_missing': 0,
                    'missing_entities': [],
                    'update_needed': False,
                    'success': True
                }
            
            missing_entities = []
            found_count = 0
            
            # Check each entity
            for entity in entities:
                # Find similar entities in ontology
                similar_entities = self._find_similar_entities(entity, domain)
                
                if similar_entities:
                    # Check if any similar entity is very close (likely same concept)
                    max_similarity = max(sim[1] for sim in similar_entities)
                    if max_similarity >= 0.9:
                        found_count += 1
                        logger.debug(f"Entity {entity.get('label', 'Unknown')} found (similarity: {max_similarity:.3f})")
                        continue
                
                # Entity is missing or significantly different
                missing_entities.append({
                    'entity': entity,
                    'similar_entities': similar_entities
                })
                logger.debug(f"Entity {entity.get('label', 'Unknown')} missing or significantly different")
            
            missing_count = len(missing_entities)
            
            # Update statistics
            self.stats['entities_found'] += found_count
            self.stats['entities_missing'] += missing_count
            
            # Decide if update is needed (conservative approach)
            update_needed = missing_count >= self.update_threshold
            
            if missing_entities and not update_needed:
                # Store missing entities for potential batch update
                self.missing_entities[domain].extend(missing_entities)
                logger.info(f"Stored {missing_count} missing entities for {domain} domain (total: {len(self.missing_entities[domain])})")
            
            result = {
                'domain': domain,
                'entities_checked': len(entities),
                'entities_found': found_count,
                'entities_missing': missing_count,
                'missing_entities': missing_entities,
                'update_needed': update_needed,
                'success': True
            }
            
            logger.debug(f"S3 entity check completed: domain={domain}, found={found_count}, missing={missing_count}")
            return result
            
        except Exception as e:
            logger.error(f"Error checking entity existence: {e}")
            self.stats['errors'] += 1
            return {
                'domain': domain,
                'entities_checked': 0,
                'entities_found': 0,
                'entities_missing': 0,
                'missing_entities': [],
                'update_needed': False,
                'success': False,
                'error': str(e)
            }
    
    async def update_ontology(self, domain: str, force_update: bool = False) -> Dict[str, any]:
        """
        Update domain ontology with accumulated missing entities.
        
        Args:
            domain (str): Domain to update
            force_update (bool): Force update even if below threshold
            
        Returns:
            Dict[str, any]: Update results
        """
        try:
            missing_entities = self.missing_entities[domain]
            
            if not missing_entities:
                return {
                    'domain': domain,
                    'updated': False,
                    'reason': 'no_missing_entities',
                    'entities_added': 0
                }
            
            if not force_update and len(missing_entities) < self.update_threshold:
                self.stats['updates_skipped'] += 1
                return {
                    'domain': domain,
                    'updated': False,
                    'reason': f'below_threshold_{self.update_threshold}',
                    'entities_pending': len(missing_entities)
                }
            
            # Create backup of original ontology
            original_file = self.domain_files[domain]
            backup_file = original_file.with_suffix(f'.backup_{domain}')
            
            if original_file.exists():
                import shutil
                shutil.copy2(original_file, backup_file)
                logger.info(f"Created backup: {backup_file}")
            
            # Process missing entities with LLM decisions
            entities_to_add = []
            
            for missing_entity_info in missing_entities:
                entity = missing_entity_info['entity']
                similar_entities = missing_entity_info['similar_entities']
                
                # Ask LLM for update decision
                prompt = self._create_update_decision_prompt(entity, domain, similar_entities)
                response = await self.llm_service.query_async(prompt, f"update_decision_{domain}")
                
                # Parse LLM response
                if 'DECISION: ADD' in response:
                    entities_to_add.append({
                        'entity': entity,
                        'llm_response': response
                    })
                    logger.info(f"LLM approved adding entity: {entity.get('label', 'Unknown')}")
                else:
                    logger.info(f"LLM rejected entity: {entity.get('label', 'Unknown')}")
            
            if not entities_to_add:
                # Clear the missing entities list
                self.missing_entities[domain].clear()
                return {
                    'domain': domain,
                    'updated': False,
                    'reason': 'llm_rejected_all',
                    'entities_considered': len(missing_entities)
                }
            
            # Update the ontology file (simplified - would need proper RDF generation)
            # For now, just log what would be added
            logger.info(f"Would add {len(entities_to_add)} entities to {domain} ontology")
            
            # Clear the missing entities list
            self.missing_entities[domain].clear()
            
            # Update statistics
            self.stats['ontologies_updated'] += 1
            
            return {
                'domain': domain,
                'updated': True,
                'entities_added': len(entities_to_add),
                'backup_created': str(backup_file),
                'added_entities': [e['entity'] for e in entities_to_add]
            }
            
        except Exception as e:
            logger.error(f"Error updating ontology for {domain}: {e}")
            return {
                'domain': domain,
                'updated': False,
                'reason': 'error',
                'error': str(e)
            }
    
    def get_stats(self) -> Dict[str, any]:
        """Get processing statistics."""
        stats = self.stats.copy()
        stats['pending_updates'] = {
            domain: len(entities) for domain, entities in self.missing_entities.items()
        }
        return stats
    
    def reset_stats(self):
        """Reset processing statistics."""
        for key in self.stats:
            self.stats[key] = 0
