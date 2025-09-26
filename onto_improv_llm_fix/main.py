#!/usr/bin/env python3
"""
Ontology Improvement Pipeline - Main Orchestrator

This is the main entry point for the ontology improvement pipeline that implements
a three-stage process:
S1: Text translation and domain classification (peo, info, lro)
S2: Knowledge graph extraction with deduplication
S3: Cautious ontology updates based on semantic analysis
"""

import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
import subprocess

import pandas as pd
import yaml
from tqdm import tqdm
from dotenv import load_dotenv

# Import pipeline components
from src.file_parser import FileParser
from src.classifier import Classifier
from src.extractor import EnhancedExtractor
from src.editor import EnhancedEditor
from src.llm_service import LLMService
from src.ontology_handler import OntologyHandler



def setup_logging(config: Dict) -> logging.Logger:
    """Set up logging configuration."""
    log_config = config.get('logging', {})
    log_file = config['paths']['log_file']
    
    # Create log directory if it doesn't exist
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_config.get('level', 'INFO')),
        format=log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s'),
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )

    logger = logging.getLogger('ontology_improvement')
    logger.info("Logging initialized")
    return logger


def load_config(config_path: str = "config/config.yaml") -> Dict:
    """Load configuration from YAML file and .env file."""
    try:
        # Load .env file if it exists
        env_file = Path(".env")
        if env_file.exists():
            load_dotenv(env_file)
            print(f"Loaded environment variables from {env_file}")
        else:
            print("No .env file found, using system environment variables")

        # Load YAML configuration
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        # Override with environment variables where applicable
        _apply_env_overrides(config)

        return config
    except Exception as e:
        print(f"Error loading configuration: {e}")
        sys.exit(1)


def _apply_env_overrides(config: Dict):
    """Apply environment variable overrides to configuration."""
    # LLM configuration overrides
    llm_config = config.setdefault('llm', {})
    
    if os.getenv('LLM_MAX_RETRIES'):
        llm_config['max_retries'] = int(os.getenv('LLM_MAX_RETRIES'))
    if os.getenv('LLM_TIMEOUT_SECONDS'):
        llm_config['timeout_seconds'] = int(os.getenv('LLM_TIMEOUT_SECONDS'))
    if os.getenv('LLM_TEMPERATURE'):
        llm_config['temperature'] = float(os.getenv('LLM_TEMPERATURE'))
    if os.getenv('LLM_MAX_TOKENS'):
        llm_config['max_tokens'] = int(os.getenv('LLM_MAX_TOKENS'))

    # Processing configuration overrides
    processing_config = config.setdefault('processing', {})
    if os.getenv('BATCH_SIZE'):
        processing_config['batch_size'] = int(os.getenv('BATCH_SIZE'))
    if os.getenv('MAX_CONCURRENT_REQUESTS'):
        processing_config['max_concurrent_requests'] = int(os.getenv('MAX_CONCURRENT_REQUESTS'))

    # Development configuration overrides
    dev_config = config.setdefault('development', {})
    if os.getenv('SAMPLE_SIZE'):
        sample_size_str = os.getenv('SAMPLE_SIZE')
        dev_config['sample_size'] = int(sample_size_str) if sample_size_str.lower() != 'null' else None
    if os.getenv('START_INDEX'):
        dev_config['start_index'] = int(os.getenv('START_INDEX'))


def save_results(data: Dict, output_path: str, pretty_print: bool = True):
    """Save results to JSON file."""
    try:
        # Create output directory if it doesn't exist
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            if pretty_print:
                json.dump(data, f, indent=2, ensure_ascii=False)
            else:
                json.dump(data, f, ensure_ascii=False)
        
        logging.info(f"Results saved to {output_path}")
        
    except Exception as e:
        logging.error(f"Error saving results to {output_path}: {e}")


async def process_batch_async(
    texts: List[str],
    text_ids: List[str],
    classifier: Classifier,
    extractor: EnhancedExtractor,
    editor: EnhancedEditor,
    config: Dict,
    logger: logging.Logger
) -> Dict:
    """Process a batch of texts through the three-stage pipeline."""
    batch_results = {
        'processed_texts': [],
        'classifications': [],
        'extractions': [],
        'ontology_checks': [],
        'stats': {}
    }
    
    try:
        # Stage 1: Classification (Translation + Domain Classification)
        logger.info(f"S1: Processing {len(texts)} texts for translation and classification...")
        
        classification_results = await classifier.batch_process(
            texts,
            max_concurrent=config['processing']['max_concurrent_requests']
        )
        
        # Filter successful classifications
        successful_classifications = [
            (text_ids[i], result) for i, result in enumerate(classification_results)
            if result.get('success', False) and result.get('domain') != 'unclassified'
        ]
        
        logger.info(f"S1 completed: {len(successful_classifications)} texts successfully classified")
        
        if not successful_classifications:
            logger.info("No texts successfully classified, skipping S2 and S3")
            return batch_results
        
        # Stage 2: Knowledge Graph Extraction
        logger.info(f"S2: Extracting knowledge graphs from {len(successful_classifications)} classified texts...")
        
        # Prepare text-domain pairs for extraction
        text_domain_pairs = [
            (result['translated_text'], result['domain'])
            for _, result in successful_classifications
        ]
        
        extraction_results = await extractor.batch_extract(
            text_domain_pairs,
            max_concurrent=config['processing']['max_concurrent_requests']
        )
        
        # Filter successful extractions
        successful_extractions = [
            (successful_classifications[i][0], result) for i, result in enumerate(extraction_results)
            if result.get('success', False) and result.get('jsonld')
        ]
        
        logger.info(f"S2 completed: {len(successful_extractions)} knowledge graphs extracted")
        
        if not successful_extractions:
            logger.info("No knowledge graphs extracted, skipping S3")
            return batch_results
        
        # Stage 3: Ontology Checking and Updates
        logger.info(f"S3: Checking {len(successful_extractions)} extractions against ontologies...")
        
        ontology_check_results = []
        for text_id, extraction_result in successful_extractions:
            domain = extraction_result['domain']
            jsonld = extraction_result['jsonld']
            
            check_result = await editor.check_entity_exists(jsonld, domain)
            check_result['text_id'] = text_id
            ontology_check_results.append(check_result)
        
        logger.info(f"S3 completed: Checked entities against ontologies")
        
        # Compile results
        for i, (text_id, text) in enumerate(zip(text_ids, texts)):
            result_entry = {
                'id': text_id,
                'text': text,
                'timestamp': datetime.now().isoformat()
            }
            
            # Add classification result if available
            if i < len(classification_results):
                result_entry['classification'] = classification_results[i]
                batch_results['classifications'].append({
                    'id': text_id,
                    'result': classification_results[i],
                    'timestamp': datetime.now().isoformat()
                })
            
            # Add extraction result if available
            extraction_index = next(
                (j for j, (tid, _) in enumerate(successful_classifications) if tid == text_id),
                None
            )
            if extraction_index is not None and extraction_index < len(extraction_results):
                result_entry['extraction'] = extraction_results[extraction_index]
                batch_results['extractions'].append({
                    'id': text_id,
                    'result': extraction_results[extraction_index],
                    'timestamp': datetime.now().isoformat()
                })
            
            # Add ontology check result if available
            check_result = next(
                (r for r in ontology_check_results if r.get('text_id') == text_id),
                None
            )
            if check_result:
                result_entry['ontology_check'] = check_result
                batch_results['ontology_checks'].append({
                    'id': text_id,
                    'result': check_result,
                    'timestamp': datetime.now().isoformat()
                })
            
            batch_results['processed_texts'].append(result_entry)
        
        # Add statistics
        batch_results['stats'] = {
            'total_texts': len(texts),
            'successful_classifications': len(successful_classifications),
            'successful_extractions': len(successful_extractions),
            'ontology_checks': len(ontology_check_results),
            'classifier_stats': classifier.get_stats(),
            'extractor_stats': extractor.get_stats(),
            'editor_stats': editor.get_stats()
        }
        
        return batch_results
        
    except Exception as e:
        logger.error(f"Error in batch processing: {e}")
        raise


async def main():
    """Main orchestrator function for the ontology improvement pipeline."""
    print("Starting Ontology Improvement Pipeline")
    print("=" * 60)

    # Load configuration
    config = load_config()
    logger = setup_logging(config)

    try:
        # Initialize components
        logger.info("Initializing pipeline components...")

        # 1. Initialize LLM service
        logger.info("Initializing LLM service...")
        llm_config = config['llm']
        llm_service = LLMService(
            model_name=llm_config.get('default_model'),
            api_key=os.getenv('OPENAI_API_KEY'),
            base_url=os.getenv('OPENAI_API_BASE') or os.getenv('OPENAI_BASE_URL'),
            max_retries=llm_config.get('max_retries', 3),
            timeout_seconds=llm_config.get('timeout_seconds', 60),
            temperature=llm_config.get('temperature', 1.0),
            max_tokens=llm_config.get('max_tokens', 65000),
            rate_limit_rpm=llm_config.get('rate_limit_requests_per_minute', 60)
        )

        # 2. Initialize file parser
        logger.info("Initializing file parser...")
        file_parser = FileParser(config['paths']['text_corpus'])
        
        # 3. Initialize ontology handler
        logger.info("Loading ontologies...")
        ontology_handler = OntologyHandler(config['paths']['ontology_file'])

        # 4. Initialize pipeline agents
        logger.info("Initializing pipeline agents...")
        
        text_config = config.get('text', {})
        classifier = Classifier(llm_service, text_config.get('max_text_length', 8000))
        extractor = EnhancedExtractor(llm_service, ontology_handler, 
                                    similarity_threshold=0.85,
                                    max_text_length=text_config.get('max_text_length', 8000))
        editor = EnhancedEditor(llm_service, 
                              ontology_dir=config['paths'].get('ontology_dir', 'data/input/ontology'),
                              similarity_threshold=0.8,
                              update_threshold=5)

        # 5. Load text data
        logger.info("Loading text data...")
        
        # Get configuration for data loading
        sample_size = config.get('development', {}).get('sample_size')
        start_index = config.get('development', {}).get('start_index', 0)
        
        # Load data using file parser (only MD files)
        file_types = config['processing'].get('file_types', ['md'])
        corpus_df = file_parser.load_all_files(
            file_types=file_types,
            max_entries_per_file=sample_size,
            start_index=start_index
        )
        
        if corpus_df.empty:
            logger.error("No data loaded from input files")
            sys.exit(1)
        
        logger.info(f"Loaded {len(corpus_df)} texts for processing")

        # 6. Process texts in batches
        batch_size = config['processing']['batch_size']
        total_batches = (len(corpus_df) + batch_size - 1) // batch_size

        all_results = {
            'processed_texts': [],
            'classifications': [],
            'extractions': [],
            'ontology_checks': [],
            'pipeline_stats': {},
            'processing_info': {
                'start_time': datetime.now().isoformat(),
                'total_texts': len(corpus_df),
                'batch_size': batch_size,
                'total_batches': total_batches
            }
        }

        logger.info(f"Processing {len(corpus_df)} texts in {total_batches} batches of {batch_size}")

        # Process batches with progress bar
        with tqdm(total=len(corpus_df), desc="Processing texts") as pbar:
            for batch_idx in range(total_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(corpus_df))

                batch_df = corpus_df.iloc[start_idx:end_idx]
                texts = batch_df['text'].tolist()
                text_ids = batch_df['id'].astype(str).tolist()

                logger.info(f"Processing batch {batch_idx + 1}/{total_batches} ({len(texts)} texts)")

                # Process batch
                batch_results = await process_batch_async(
                    texts, text_ids, classifier, extractor, editor, config, logger
                )

                # Accumulate results
                all_results['processed_texts'].extend(batch_results['processed_texts'])
                all_results['classifications'].extend(batch_results['classifications'])
                all_results['extractions'].extend(batch_results['extractions'])
                all_results['ontology_checks'].extend(batch_results['ontology_checks'])

                # Save intermediate results if enabled
                if config['processing'].get('save_intermediate_results', True):
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    
                    if batch_results['extractions']:
                        extractions_file = f"{config['paths']['extracted_triples_dir']}/batch_{batch_idx + 1}_{timestamp}.json"
                        save_results(batch_results['extractions'], extractions_file, 
                                   config['output']['pretty_print_json'])

                pbar.update(len(texts))
                logger.info(f"Batch {batch_idx + 1} completed: {batch_results['stats']}")

        # 7. Save final results
        logger.info("Saving final results...")

        # Compile final statistics
        all_results['pipeline_stats'] = {
            'total_processed': len(all_results['processed_texts']),
            'total_classifications': len(all_results['classifications']),
            'total_extractions': len(all_results['extractions']),
            'total_ontology_checks': len(all_results['ontology_checks']),
            'classifier_final_stats': classifier.get_stats(),
            'extractor_final_stats': extractor.get_stats(),
            'editor_final_stats': editor.get_stats(),
            'llm_service_stats': llm_service.get_stats()
        }

        all_results['processing_info']['end_time'] = datetime.now().isoformat()

        # Save comprehensive results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        complete_results_file = f"ontology_improvement_results_{timestamp}.json"
        save_results(all_results, complete_results_file, config['output']['pretty_print_json'])

        # Print final summary
        print("\n" + "=" * 60)
        print("Ontology Improvement Pipeline Completed Successfully!")
        print("=" * 60)
        print(f"Final Statistics:")
        print(f"   • Total texts processed: {all_results['pipeline_stats']['total_processed']}")
        print(f"   • Successful classifications: {all_results['pipeline_stats']['total_classifications']}")
        print(f"   • Knowledge graphs extracted: {all_results['pipeline_stats']['total_extractions']}")
        print(f"   • Ontology checks performed: {all_results['pipeline_stats']['total_ontology_checks']}")
        print(f"   • LLM requests made: {all_results['pipeline_stats']['llm_service_stats']['request_count']}")

        print(f"\nResults saved to: {complete_results_file}")
        logger.info("Ontology improvement pipeline completed successfully")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        print(f"\n Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    print("Running Ontology Improvement Pipeline...")
    asyncio.run(main())
