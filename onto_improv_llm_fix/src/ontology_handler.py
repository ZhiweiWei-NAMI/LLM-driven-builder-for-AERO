"""
Ontology Handler Module for Orion Pipeline

This module provides the OntologyHandler class which serves as the single interface
for all interactions with the LAPEO.ttl ontology file. It handles loading, parsing,
and preparing the ontology for use by other pipeline components.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Set
import json

from rdflib import Graph, Namespace, URIRef, Literal
from rdflib.namespace import RDF, RDFS, OWL, SKOS
import rdflib.plugins.parsers.notation3

logger = logging.getLogger(__name__)


class OntologyHandler:
    """
    Handler for LAPEO ontology operations.
    
    This class provides methods to load, parse, and manipulate the LAPEO ontology,
    including generating schema context for LLM prompts and merging extracted triples.
    """
    
    def __init__(self, ontology_path: str):
        """
        Initialize the OntologyHandler with the path to the ontology file.

        Args:
            ontology_path (str): Path to the LAPEO.ttl ontology file

        Raises:
            FileNotFoundError: If the ontology file doesn't exist
            Exception: If the ontology cannot be parsed
        """
        self.ontology_path = Path(ontology_path)
        self.graph = Graph()
        self.namespaces = {}
        self.classes = {}
        self.properties = {}
        self.individuals = {}

        # Core ontology graph and schema elements
        self.core_graph = Graph()
        self.core_classes = {}
        self.core_properties = {}

        # Define common namespaces
        self.LAPEO = Namespace("http://example.org/lapeo#")
        self.GEO = Namespace("http://www.opengis.net/ont/geosparql#")
        self.SOSA = Namespace("http://www.w3.org/ns/sosa/")
        self.PROV = Namespace("http://www.w3.org/ns/prov#")

        # Load the main ontology
        self._load_ontology()
        self._extract_schema_elements()

        # Load core.ttl separately
        self._load_core_ontology()

        logger.info(f"Loaded ontology with {len(self.graph)} triples")
        logger.info(f"Found {len(self.classes)} classes, {len(self.properties)} properties")
        logger.info(f"Loaded core ontology with {len(self.core_graph)} triples")
        logger.info(f"Found {len(self.core_classes)} core classes, {len(self.core_properties)} core properties")

    def load_additional_ontology(self, ontology_path: str):
        """
        Load an additional ontology file and merge it with the existing graph.

        Args:
            ontology_path (str): Path to the additional ontology file

        Raises:
            FileNotFoundError: If the ontology file doesn't exist
            Exception: If the ontology cannot be parsed
        """
        additional_path = Path(ontology_path)

        if not additional_path.exists():
            logger.warning(f"Additional ontology file not found: {additional_path}")
            return

        try:
            # Create a temporary graph for the additional ontology
            temp_graph = Graph()
            temp_graph.parse(additional_path, format="turtle")

            # Merge the additional ontology into the main graph
            for triple in temp_graph:
                self.graph.add(triple)

            # Update namespace bindings
            for prefix, namespace in temp_graph.namespaces():
                if prefix not in self.namespaces:
                    self.namespaces[prefix] = str(namespace)

            # Re-extract schema elements to include new ones
            self._extract_schema_elements()

            logger.info(f"Successfully loaded additional ontology from {additional_path}")
            logger.info(f"Updated ontology now has {len(self.graph)} triples")
            logger.info(f"Found {len(self.classes)} classes, {len(self.properties)} properties")

        except Exception as e:
            logger.error(f"Failed to load additional ontology from {additional_path}: {e}")
            # Don't raise exception to allow pipeline to continue with main ontology

    def _load_ontology(self):
        """Load the ontology from the specified file path."""
        if not self.ontology_path.exists():
            raise FileNotFoundError(f"Ontology file not found: {self.ontology_path}")
        
        try:
            # Parse the ontology file
            self.graph.parse(self.ontology_path, format="turtle")
            
            # Extract namespace bindings
            for prefix, namespace in self.graph.namespaces():
                self.namespaces[prefix] = str(namespace)
                
            logger.info(f"Successfully loaded ontology from {self.ontology_path}")
            
        except Exception as e:
            logger.error(f"Failed to load ontology: {e}")
            raise

    def _load_core_ontology(self):
        """Load the core.ttl ontology file separately."""
        # Try to find core.ttl in the project root directory
        project_root = Path(__file__).parent.parent.parent  # Go up from src/ontology_handler.py
        core_ttl_path = project_root / "core.ttl"

        if not core_ttl_path.exists():
            logger.warning(f"Core ontology file not found: {core_ttl_path}")
            return

        try:
            # Parse the core ontology file
            self.core_graph.parse(core_ttl_path, format="turtle")

            # Extract core schema elements
            self._extract_core_schema_elements()

            logger.info(f"Successfully loaded core ontology from {core_ttl_path}")

        except Exception as e:
            logger.error(f"Failed to load core ontology: {e}")
            # Don't raise exception to allow pipeline to continue without core ontology
    
    def _extract_schema_elements(self):
        """Extract classes, properties, and individuals from the ontology."""
        # Extract classes
        for subj in self.graph.subjects(RDF.type, OWL.Class):
            class_info = self._get_element_info(subj)
            self.classes[str(subj)] = class_info
        
        # Extract object properties
        for subj in self.graph.subjects(RDF.type, OWL.ObjectProperty):
            prop_info = self._get_element_info(subj)
            prop_info['type'] = 'ObjectProperty'
            self.properties[str(subj)] = prop_info
        
        # Extract datatype properties
        for subj in self.graph.subjects(RDF.type, OWL.DatatypeProperty):
            prop_info = self._get_element_info(subj)
            prop_info['type'] = 'DatatypeProperty'
            self.properties[str(subj)] = prop_info
        
        # Extract named individuals
        for subj in self.graph.subjects(RDF.type, OWL.NamedIndividual):
            individual_info = self._get_element_info(subj)
            self.individuals[str(subj)] = individual_info
    
    def _get_element_info(self, uri: URIRef) -> Dict:
        """
        Extract information about an ontology element (class, property, or individual).
        
        Args:
            uri (URIRef): The URI of the element
            
        Returns:
            Dict: Information about the element including labels and definitions
        """
        info = {
            'uri': str(uri),
            'labels': [],
            'definitions': [],
            'comments': []
        }
        
        # Get labels
        for label in self.graph.objects(uri, RDFS.label):
            info['labels'].append(str(label))
        
        # Get SKOS definitions
        for definition in self.graph.objects(uri, SKOS.definition):
            info['definitions'].append(str(definition))
        
        # Get comments
        for comment in self.graph.objects(uri, RDFS.comment):
            info['comments'].append(str(comment))
        
        # Get domain and range for properties
        if uri in [s for s in self.graph.subjects(RDF.type, OWL.ObjectProperty)] or \
           uri in [s for s in self.graph.subjects(RDF.type, OWL.DatatypeProperty)]:
            info['domains'] = [str(d) for d in self.graph.objects(uri, RDFS.domain)]
            info['ranges'] = [str(r) for r in self.graph.objects(uri, RDFS.range)]
        
        # Get superclasses for classes
        if uri in [s for s in self.graph.subjects(RDF.type, OWL.Class)]:
            info['superclasses'] = [str(sc) for sc in self.graph.objects(uri, RDFS.subClassOf)]
        
        return info

    def _extract_core_schema_elements(self):
        """Extract classes and properties from the core ontology."""
        # Extract core classes
        for subj in self.core_graph.subjects(RDF.type, OWL.Class):
            class_info = self._get_core_element_info(subj)
            self.core_classes[str(subj)] = class_info

        # Extract core object properties
        for subj in self.core_graph.subjects(RDF.type, OWL.ObjectProperty):
            prop_info = self._get_core_element_info(subj)
            prop_info['type'] = 'ObjectProperty'
            self.core_properties[str(subj)] = prop_info

        # Extract core datatype properties
        for subj in self.core_graph.subjects(RDF.type, OWL.DatatypeProperty):
            prop_info = self._get_core_element_info(subj)
            prop_info['type'] = 'DatatypeProperty'
            self.core_properties[str(subj)] = prop_info

    def _get_core_element_info(self, uri: URIRef) -> Dict:
        """
        Extract information about a core ontology element.

        Args:
            uri (URIRef): The URI of the element

        Returns:
            Dict: Information about the element including labels and definitions
        """
        info = {
            'uri': str(uri),
            'labels': [],
            'definitions': [],
            'comments': []
        }

        # Get labels from core graph
        for label in self.core_graph.objects(uri, RDFS.label):
            info['labels'].append(str(label))

        # Get SKOS definitions from core graph
        for definition in self.core_graph.objects(uri, SKOS.definition):
            info['definitions'].append(str(definition))

        # Get comments from core graph
        for comment in self.core_graph.objects(uri, RDFS.comment):
            info['comments'].append(str(comment))

        # Get domain and range for properties
        if uri in [s for s in self.core_graph.subjects(RDF.type, OWL.ObjectProperty)] or \
           uri in [s for s in self.core_graph.subjects(RDF.type, OWL.DatatypeProperty)]:
            info['domains'] = [str(d) for d in self.core_graph.objects(uri, RDFS.domain)]
            info['ranges'] = [str(r) for r in self.core_graph.objects(uri, RDFS.range)]

        # Get superclasses for classes
        if uri in [s for s in self.core_graph.subjects(RDF.type, OWL.Class)]:
            info['superclasses'] = [str(sc) for sc in self.core_graph.objects(uri, RDFS.subClassOf)]

        return info

    def generate_schema_context_prompt(self) -> str:
        """
        Generate a detailed, human-readable string representation of the ontology schema.

        This method creates a comprehensive context string that includes all classes,
        properties, and individuals with their IRIs, labels, and definitions. This string
        is used as master context for LLM calls.

        Returns:
            str: A formatted string containing the complete ontology schema
        """
        context_parts = []

        # Add header
        context_parts.append("=== LAPEO ONTOLOGY SCHEMA CONTEXT ===\n")

        # Add classes section
        if self.classes:
            context_parts.append("CLASSES:")
            for class_uri, class_info in sorted(self.classes.items()):
                context_parts.append(f"\n• {class_uri}")
                if class_info['labels']:
                    context_parts.append(f"  Labels: {', '.join(class_info['labels'])}")
                if class_info['definitions']:
                    context_parts.append(f"  Definition: {class_info['definitions'][0]}")
                if class_info['superclasses']:
                    context_parts.append(f"  Superclasses: {', '.join(class_info['superclasses'])}")

        # Add properties section
        if self.properties:
            context_parts.append("\n\nPROPERTIES:")
            for prop_uri, prop_info in sorted(self.properties.items()):
                context_parts.append(f"\n• {prop_uri} ({prop_info.get('type', 'Property')})")
                if prop_info['labels']:
                    context_parts.append(f"  Labels: {', '.join(prop_info['labels'])}")
                if prop_info['definitions']:
                    context_parts.append(f"  Definition: {prop_info['definitions'][0]}")
                if prop_info.get('domains'):
                    context_parts.append(f"  Domain: {', '.join(prop_info['domains'])}")
                if prop_info.get('ranges'):
                    context_parts.append(f"  Range: {', '.join(prop_info['ranges'])}")

        # Add individuals section
        if self.individuals:
            context_parts.append("\n\nNAMED INDIVIDUALS:")
            for ind_uri, ind_info in sorted(self.individuals.items()):
                context_parts.append(f"\n• {ind_uri}")
                if ind_info['labels']:
                    context_parts.append(f"  Labels: {', '.join(ind_info['labels'])}")
                if ind_info['definitions']:
                    context_parts.append(f"  Definition: {ind_info['definitions'][0]}")

        # Add namespace information
        context_parts.append("\n\nNAMESPACES:")
        for prefix, namespace in sorted(self.namespaces.items()):
            if prefix:  # Skip empty prefix
                context_parts.append(f"  {prefix}: {namespace}")

        return "\n".join(context_parts)

    def generate_simplified_schema_context(self) -> str:
        """
        Generate a simplified schema context with only labels for LLM prompts.

        This method creates a much shorter context string that includes only
        the class and property labels (Chinese and English), without URIs,
        definitions, or hierarchical information. This reduces token usage
        while still providing necessary type information for extraction.

        Returns:
            str: A simplified formatted string containing only labels
        """
        context_parts = []

        # Add header
        context_parts.append("=== LAPEO ONTOLOGY TYPES (Simplified) ===\n")

        # Add classes section - only labels
        if self.classes:
            context_parts.append("AVAILABLE CLASSES:")
            class_labels = []
            for class_uri, class_info in sorted(self.classes.items()):
                if class_info['labels']:
                    # Extract just the class name from URI for reference
                    class_name = class_uri.split('#')[-1] if '#' in class_uri else class_uri.split('/')[-1]
                    labels_str = ', '.join(class_info['labels'])
                    class_labels.append(f"  {class_name}: {labels_str}")

            context_parts.extend(class_labels)

        # Add properties section - only labels
        if self.properties:
            context_parts.append("\nAVAILABLE PROPERTIES:")
            prop_labels = []
            for prop_uri, prop_info in sorted(self.properties.items()):
                if prop_info['labels']:
                    # Extract just the property name from URI for reference
                    prop_name = prop_uri.split('#')[-1] if '#' in prop_uri else prop_uri.split('/')[-1]
                    labels_str = ', '.join(prop_info['labels'])
                    prop_type = prop_info.get('type', 'Property')
                    prop_labels.append(f"  {prop_name} ({prop_type}): {labels_str}")

            context_parts.extend(prop_labels)

        # Add usage instruction
        context_parts.append("\nUSAGE: Use the class/property names (before colon) as 'type' values in your JSON output.")

        return "\n".join(context_parts)

    def create_label_to_uri_mapping(self) -> Dict[str, str]:
        """
        Create a mapping from simplified names to full URIs for post-processing.

        Returns:
            Dict[str, str]: Mapping from simplified names to full URIs
        """
        mapping = {}

        # Add class mappings
        for class_uri, class_info in self.classes.items():
            class_name = class_uri.split('#')[-1] if '#' in class_uri else class_uri.split('/')[-1]
            mapping[class_name] = class_uri

            # Also map labels to URIs
            for label in class_info['labels']:
                mapping[label] = class_uri

        # Add property mappings
        for prop_uri, prop_info in self.properties.items():
            prop_name = prop_uri.split('#')[-1] if '#' in prop_uri else prop_uri.split('/')[-1]
            mapping[prop_name] = prop_uri

            # Also map labels to URIs
            for label in prop_info['labels']:
                mapping[label] = prop_uri

        return mapping

    def generate_core_ttl_schema_context(self) -> str:
        """
        Generate a lightweight schema context directly from core.ttl content.

        This method creates a minimal context string optimized for token usage,
        containing only essential information from core.ttl: class names and their labels.
        This is specifically designed for the new three-step workflow.

        Returns:
            str: A lightweight formatted string containing core.ttl schema
        """
        context_parts = []

        # Add header
        context_parts.append("=== CORE ONTOLOGY CLASSES ===")
        context_parts.append("Use these class names as 'type' values in your JSON output.\n")

        # Use core classes directly from core.ttl
        if self.core_classes:
            context_parts.append("CORE CLASSES:")
            for class_uri, class_info in sorted(self.core_classes.items()):
                class_name = class_uri.split('#')[-1] if '#' in class_uri else class_uri.split('/')[-1]

                # Extract and organize labels
                en_labels = []
                zh_labels = []

                for label in class_info.get('labels', []):
                    label_str = str(label)
                    # Simple heuristic: if contains Chinese characters, it's Chinese
                    if any('\u4e00' <= char <= '\u9fff' for char in label_str):
                        zh_labels.append(label_str.replace('@zh', '').strip())
                    else:
                        en_labels.append(label_str.replace('@en', '').strip())

                # Format: ClassName: English | Chinese
                label_parts = []
                if en_labels:
                    label_parts.append(', '.join(en_labels[:2]))  # Max 2 English labels
                if zh_labels:
                    label_parts.append(', '.join(zh_labels[:2]))  # Max 2 Chinese labels

                if label_parts:
                    context_parts.append(f"{class_name}: {' | '.join(label_parts)}")
                else:
                    context_parts.append(f"{class_name}: No labels")
        else:
            context_parts.append("CORE CLASSES: No core classes loaded")

        # Add core properties if needed
        if self.core_properties:
            context_parts.append(f"\nCORE PROPERTIES ({len(self.core_properties)} available):")
            # Show only first few for reference
            sample_props = list(self.core_properties.items())[:5]
            prop_names = []
            for prop_uri, prop_info in sample_props:
                prop_name = prop_uri.split('#')[-1] if '#' in prop_uri else prop_uri.split('/')[-1]
                prop_names.append(prop_name)

            context_parts.append(f"{', '.join(prop_names)}, ...")

        context_parts.append("\n=== END SCHEMA ===")

        return "\n".join(context_parts)

    def _is_core_class(self, class_uri: str, class_info: Dict = None) -> bool:
        """
        Determine if a class is a core concept or domain-specific.

        Core classes are defined as classes that are NOT subclasses of any other class
        (i.e., they have no parent classes in the ontology).

        Args:
            class_uri: URI of the class
            class_info: Information about the class

        Returns:
            bool: True if this is a core class (has no parent classes)
        """
        from rdflib import URIRef, RDFS

        # Convert string URI to URIRef for RDF queries
        class_uriref = URIRef(class_uri)

        # Check if this class has any parent classes (rdfs:subClassOf relationships)
        # If it has parent classes, it's NOT a core class
        parent_classes = list(self.graph.objects(class_uriref, RDFS.subClassOf))

        # Filter out owl:Thing and other standard OWL/RDFS classes that don't count as "real" parents
        standard_parents = {
            URIRef("http://www.w3.org/2002/07/owl#Thing"),
            URIRef("http://www.w3.org/2000/01/rdf-schema#Resource"),
            URIRef("http://www.w3.org/2002/07/owl#Class")
        }

        # Remove standard OWL/RDFS parent classes
        meaningful_parents = [p for p in parent_classes if p not in standard_parents]

        # Core class = no meaningful parent classes
        return len(meaningful_parents) == 0

    def parse_and_merge_jsonld(self, jsonld_data: str) -> bool:
        """
        Parse JSON-LD data and merge the resulting triples into the main graph.

        Args:
            jsonld_data (str): JSON-LD string to parse and merge

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Create a temporary graph for the JSON-LD data
            temp_graph = Graph()

            # Parse the JSON-LD
            temp_graph.parse(data=jsonld_data, format="json-ld")

            # Merge into main graph
            original_size = len(self.graph)
            self.graph += temp_graph
            new_size = len(self.graph)

            added_triples = new_size - original_size
            logger.info(f"Successfully merged {added_triples} new triples from JSON-LD")

            return True

        except Exception as e:
            logger.error(f"Failed to parse and merge JSON-LD: {e}")
            return False

    def validate_rdf_syntax(self, rdf_data: str, format_type: str = "turtle") -> tuple[bool, str]:
        """
        Validate RDF syntax using rdflib parser.

        Args:
            rdf_data (str): RDF data to validate
            format_type (str): RDF format (turtle, xml, n3, etc.)

        Returns:
            tuple[bool, str]: (is_valid, error_message)
        """
        try:
            temp_graph = Graph()
            temp_graph.parse(data=rdf_data, format=format_type)
            return True, "Valid RDF syntax"
        except Exception as e:
            return False, str(e)

    def get_ontology_stats(self) -> Dict:
        """
        Get statistics about the loaded ontology.

        Returns:
            Dict: Statistics including counts of classes, properties, individuals, and triples
        """
        return {
            'total_triples': len(self.graph),
            'classes_count': len(self.classes),
            'properties_count': len(self.properties),
            'individuals_count': len(self.individuals),
            'namespaces_count': len(self.namespaces),
            'ontology_path': str(self.ontology_path)
        }

    def save_enhanced_ontology(self, output_path: str, format_type: str = "turtle") -> bool:
        """
        Save the current graph (including any merged triples) to a file.

        Args:
            output_path (str): Path where to save the enhanced ontology
            format_type (str): Output format (turtle, xml, n3, etc.)

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)

            self.graph.serialize(destination=str(output_file), format=format_type)
            logger.info(f"Saved enhanced ontology to {output_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to save enhanced ontology: {e}")
            return False
