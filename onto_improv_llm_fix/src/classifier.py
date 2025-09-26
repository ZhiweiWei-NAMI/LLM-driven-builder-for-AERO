"""
Classifier Module for Ontology Improvement Pipeline

This module implements the Classifier class which performs S1 stage:
1. Standardize and translate text to English using LLM
2. Classify text into low-altitude domains: peo (physical environment), 
   info (information environment), lro (legal rules)
"""

import asyncio
import json
import logging
import re
from typing import Dict, List, Optional, Tuple

from .llm_service import LLMService

logger = logging.getLogger(__name__)


class Classifier:
    """
    Text translation and domain classification agent.
    
    This class implements the S1 stage of the pipeline:
    - Translates text to English if needed
    - Classifies text into low-altitude domains (peo, info, lro)
    """
    
    def __init__(self, llm_service: LLMService, max_text_length: int = 8000):
        """
        Initialize the Classifier.
        
        Args:
            llm_service (LLMService): LLM service instance
            max_text_length (int): Maximum text length to process
        """
        self.llm_service = llm_service
        self.max_text_length = max_text_length
        self.stats = {
            'total_processed': 0,
            'translated_texts': 0,
            'classified_texts': 0,
            'peo_classified': 0,
            'info_classified': 0,
            'lro_classified': 0,
            'unclassified': 0,
            'errors': 0
        }
        
        # Domain definitions
        self.domain_definitions = {
            'peo': 'Physical Environment Observation - relates to physical aspects like weather, terrain, obstacles, aircraft performance, sensors, navigation',
            'info': 'Information Environment - relates to data processing, communication systems, information management, cybersecurity, data analysis',
            'lro': 'Legal Rules and Operations - relates to regulations, compliance, operational procedures, safety protocols, legal frameworks'
        }
    
    def _truncate_text(self, text: str) -> str:
        """Truncate text to maximum length if needed."""
        if len(text) <= self.max_text_length:
            return text
        
        # Try to truncate at sentence boundary
        truncated = text[:self.max_text_length]
        last_period = truncated.rfind('.')
        last_newline = truncated.rfind('\n')
        
        cut_point = max(last_period, last_newline)
        if cut_point > self.max_text_length * 0.8:  # If we can keep 80% of text
            return text[:cut_point + 1]
        else:
            return text[:self.max_text_length] + "..."
    
    def _create_translation_prompt(self, text: str) -> str:
        """Create prompt for text translation."""
        return f"""You are a professional translator specializing in aviation and low-altitude operations.

Task: Translate the following text to English if it's not already in English. If the text is already in English, return it as-is.

Requirements:
1. Maintain technical accuracy for aviation/aerospace terminology
2. Preserve the original meaning and context
3. Use standard aviation English terminology
4. If the text is already in English, return: "ALREADY_ENGLISH: [original text]"

Text to translate:
{text}

Translation:"""
    
    def _create_classification_prompt(self, text: str) -> str:
        """Create prompt for domain classification."""
        return f"""You are an expert in low-altitude aviation operations and ontology classification.

Task: Classify the following text into one of three low-altitude aviation domains:

Domains:
1. **peo** (Physical Environment Observation): Physical aspects like weather, terrain, obstacles, aircraft performance, sensors, navigation, physical measurements
2. **info** (Information Environment): Data processing, communication systems, information management, cybersecurity, data analysis, software systems
3. **lro** (Legal Rules and Operations): Regulations, compliance, operational procedures, safety protocols, legal frameworks, standards

Instructions:
1. Read the text carefully
2. Identify the primary domain focus
3. Return ONLY the domain code: "peo", "info", or "lro"
4. If the text doesn't clearly fit any domain, return "unclassified"

Text to classify:
{text}

Domain classification:"""
    
    async def translate_text(self, text: str) -> Tuple[str, bool]:
        """
        Translate text to English if needed.
        
        Args:
            text (str): Input text to translate
            
        Returns:
            Tuple[str, bool]: (translated_text, was_translated)
        """
        try:
            # Truncate text if too long
            processed_text = self._truncate_text(text)
            
            # Create translation prompt
            prompt = self._create_translation_prompt(processed_text)
            
            # Query LLM
            response = await self.llm_service.query_async(prompt, "translation")
            
            # Check if text was already in English
            if response.startswith("ALREADY_ENGLISH:"):
                translated_text = response.replace("ALREADY_ENGLISH:", "").strip()
                was_translated = False
            else:
                translated_text = response.strip()
                was_translated = True
            
            if was_translated:
                self.stats['translated_texts'] += 1
            
            return translated_text, was_translated
            
        except Exception as e:
            logger.error(f"Error in text translation: {e}")
            self.stats['errors'] += 1
            return text, False  # Return original text on error
    
    async def classify_domain(self, text: str) -> str:
        """
        Classify text into low-altitude domain.
        
        Args:
            text (str): Text to classify (should be in English)
            
        Returns:
            str: Domain classification ('peo', 'info', 'lro', or 'unclassified')
        """
        try:
            # Truncate text if too long
            processed_text = self._truncate_text(text)
            
            # Create classification prompt
            prompt = self._create_classification_prompt(processed_text)
            
            # Query LLM
            response = await self.llm_service.query_async(prompt, "classification")
            
            # Extract domain from response
            domain = response.strip().lower()
            
            # Validate domain
            valid_domains = ['peo', 'info', 'lro', 'unclassified']
            if domain not in valid_domains:
                logger.warning(f"Invalid domain classification: {domain}, defaulting to 'unclassified'")
                domain = 'unclassified'
            
            # Update stats
            self.stats['classified_texts'] += 1
            if domain in ['peo', 'info', 'lro']:
                self.stats[f'{domain}_classified'] += 1
            else:
                self.stats['unclassified'] += 1
            
            return domain
            
        except Exception as e:
            logger.error(f"Error in domain classification: {e}")
            self.stats['errors'] += 1
            return 'unclassified'
    
    async def process_text(self, text: str) -> Dict[str, any]:
        """
        Complete S1 processing: translation + classification.
        
        Args:
            text (str): Input text to process
            
        Returns:
            Dict[str, any]: Processing results with translated text and domain
        """
        try:
            self.stats['total_processed'] += 1
            
            # Step 1: Translate to English if needed
            # translated_text, was_translated = await self.translate_text(text)
            translated_text = text
            was_translated = False
            
            # Step 2: Classify domain
            domain = await self.classify_domain(translated_text)
            # domain = 'peo'
            
            result = {
                'original_text': text,
                'translated_text': translated_text,
                'was_translated': was_translated,
                'domain': domain,
                'domain_description': self.domain_definitions.get(domain, 'Unknown domain'),
                'success': True
            }
            
            logger.debug(f"S1 processing completed: domain={domain}, translated={was_translated}")
            return result
            
        except Exception as e:
            logger.error(f"Error in S1 processing: {e}")
            self.stats['errors'] += 1
            return {
                'original_text': text,
                'translated_text': text,
                'was_translated': False,
                'domain': 'unclassified',
                'domain_description': 'Processing failed',
                'success': False,
                'error': str(e)
            }
    
    async def batch_process(self, texts: List[str], max_concurrent: int = 3) -> List[Dict[str, any]]:
        """
        Process multiple texts in parallel.
        
        Args:
            texts (List[str]): List of texts to process
            max_concurrent (int): Maximum concurrent requests
            
        Returns:
            List[Dict[str, any]]: List of processing results
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def process_with_semaphore(text: str) -> Dict[str, any]:
            async with semaphore:
                return await self.process_text(text)
        
        # Process all texts concurrently
        tasks = [process_with_semaphore(text) for text in texts]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Error processing text {i}: {result}")
                processed_results.append({
                    'original_text': texts[i],
                    'translated_text': texts[i],
                    'was_translated': False,
                    'domain': 'unclassified',
                    'domain_description': 'Processing failed',
                    'success': False,
                    'error': str(result)
                })
            else:
                processed_results.append(result)
        
        return processed_results
    
    def get_stats(self) -> Dict[str, any]:
        """Get processing statistics."""
        return self.stats.copy()
    
    def reset_stats(self):
        """Reset processing statistics."""
        for key in self.stats:
            self.stats[key] = 0
