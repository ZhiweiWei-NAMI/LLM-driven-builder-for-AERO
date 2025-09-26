"""
File Parser Module for Ontology Improvement Pipeline

This module provides unified file parsing capabilities for both MD and NDJSON files
from the data/input/data directory structure.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Generator, Tuple
import pandas as pd

logger = logging.getLogger(__name__)


class FileParser:
    """
    Unified file parser for MD and NDJSON files.
    
    Supports parsing files from data/input/data directory with md and ndjson subdirectories.
    """
    
    def __init__(self, data_dir: str = "data/input/data"):
        """
        Initialize the file parser.
        
        Args:
            data_dir (str): Base directory containing md and ndjson subdirectories
        """
        self.data_dir = Path(data_dir)
        self.md_dir = self.data_dir / "md"
        self.ndjson_dir = self.data_dir / "ndjson"
        
        # Validate directory structure
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        logger.info(f"FileParser initialized with data directory: {self.data_dir}")
    
    def get_available_files(self) -> Dict[str, List[str]]:
        """
        Get list of available files by type.
        
        Returns:
            Dict[str, List[str]]: Dictionary with 'md' and 'ndjson' keys containing file lists
        """
        files = {"md": [], "ndjson": []}
        
        # Get MD files
        if self.md_dir.exists():
            files["md"] = [f.name for f in self.md_dir.glob("*.md")]
        
        # Get NDJSON files
        if self.ndjson_dir.exists():
            files["ndjson"] = [f.name for f in self.ndjson_dir.glob("*.ndjson")]
        
        logger.info(f"Found {len(files['md'])} MD files and {len(files['ndjson'])} NDJSON files")
        return files
    
    def parse_md_file(self, filename: str) -> Dict[str, str]:
        """
        Parse a single MD file.
        
        Args:
            filename (str): Name of the MD file to parse
            
        Returns:
            Dict[str, str]: Dictionary with 'id', 'filename', 'content', 'type' keys
        """
        file_path = self.md_dir / filename
        
        if not file_path.exists():
            raise FileNotFoundError(f"MD file not found: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            return {
                'id': filename.replace('.md', ''),
                'filename': filename,
                'content': content,
                'type': 'md',
                'source_file': filename
            }
        except Exception as e:
            logger.error(f"Error parsing MD file {filename}: {e}")
            raise
    
    def parse_ndjson_file(self, filename: str, max_entries: Optional[int] = None, 
                         start_index: int = 0) -> Generator[Dict, None, None]:
        """
        Parse a single NDJSON file.
        
        Args:
            filename (str): Name of the NDJSON file to parse
            max_entries (Optional[int]): Maximum number of entries to read
            start_index (int): Starting index for reading entries
            
        Yields:
            Dict: Dictionary with parsed NDJSON entry data
        """
        file_path = self.ndjson_dir / filename
        
        if not file_path.exists():
            raise FileNotFoundError(f"NDJSON file not found: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                entry_count = 0
                current_index = 0
                
                for line in f:
                    # Skip entries before start_index
                    if current_index < start_index:
                        current_index += 1
                        continue
                    
                    # Check max_entries limit
                    if max_entries and entry_count >= max_entries:
                        break
                    
                    try:
                        entry = json.loads(line.strip())
                        
                        # Standardize entry format
                        standardized_entry = {
                            'id': entry.get('id', f"{filename}_{current_index}"),
                            'filename': filename,
                            'content': entry.get('text', entry.get('content', '')),
                            'type': 'ndjson',
                            'source_file': filename,
                            'global_index': current_index,
                            'title': entry.get('title', ''),
                            'url': entry.get('url', ''),
                            'metadata': {k: v for k, v in entry.items() 
                                       if k not in ['id', 'text', 'content', 'title', 'url']}
                        }
                        
                        yield standardized_entry
                        entry_count += 1
                        current_index += 1
                        
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid JSON line in {filename} at index {current_index}: {e}")
                        current_index += 1
                        continue
                        
        except Exception as e:
            logger.error(f"Error parsing NDJSON file {filename}: {e}")
            raise
    
    def load_all_files(self, file_types: List[str] = None, max_entries_per_file: Optional[int] = None,
                      start_index: int = 0) -> pd.DataFrame:
        """
        Load all files of specified types into a DataFrame.
        
        Args:
            file_types (List[str]): List of file types to load ('md', 'ndjson')
            max_entries_per_file (Optional[int]): Maximum entries per NDJSON file
            start_index (int): Starting index for NDJSON files
            
        Returns:
            pd.DataFrame: Combined data from all files
        """
        if file_types is None:
            file_types = ['md', 'ndjson']
        
        all_data = []
        available_files = self.get_available_files()
        
        # Process MD files
        if 'md' in file_types:
            for md_file in available_files['md']:
                try:
                    data = self.parse_md_file(md_file)
                    all_data.append(data)
                    logger.debug(f"Loaded MD file: {md_file}")
                except Exception as e:
                    logger.error(f"Failed to load MD file {md_file}: {e}")
        
        # Process NDJSON files
        if 'ndjson' in file_types:
            for ndjson_file in available_files['ndjson']:
                try:
                    for entry in self.parse_ndjson_file(ndjson_file, max_entries_per_file, start_index):
                        all_data.append(entry)
                    logger.debug(f"Loaded NDJSON file: {ndjson_file}")
                except Exception as e:
                    logger.error(f"Failed to load NDJSON file {ndjson_file}: {e}")
        
        if not all_data:
            logger.warning("No data loaded from any files")
            return pd.DataFrame()
        
        df = pd.DataFrame(all_data)
        
        # Ensure required columns exist
        required_columns = ['id', 'content', 'type', 'source_file']
        for col in required_columns:
            if col not in df.columns:
                df[col] = ''
        
        # Rename 'content' to 'text' for compatibility
        if 'content' in df.columns:
            df['text'] = df['content']
        
        logger.info(f"Loaded {len(df)} total entries from {len(file_types)} file types")
        return df
    
    def get_statistics(self) -> Dict[str, any]:
        """
        Get statistics about available files.
        
        Returns:
            Dict[str, any]: Statistics about files and sizes
        """
        available_files = self.get_available_files()
        stats = {
            'md_files': len(available_files['md']),
            'ndjson_files': len(available_files['ndjson']),
            'total_files': len(available_files['md']) + len(available_files['ndjson']),
            'md_file_list': available_files['md'],
            'ndjson_file_list': available_files['ndjson']
        }
        
        # Calculate total size
        total_size = 0
        for md_file in available_files['md']:
            file_path = self.md_dir / md_file
            if file_path.exists():
                total_size += file_path.stat().st_size
        
        for ndjson_file in available_files['ndjson']:
            file_path = self.ndjson_dir / ndjson_file
            if file_path.exists():
                total_size += file_path.stat().st_size
        
        stats['total_size_mb'] = total_size / (1024 * 1024)
        
        return stats
