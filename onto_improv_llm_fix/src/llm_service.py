"""
LLM Service Module for Orion Pipeline

This module provides the LLMService class which abstracts all direct API calls
to Large Language Models using OpenAI-compatible APIs. It supports multiple providers
including OpenAI, Azure OpenAI, local LLMs, and other compatible services.
"""

import asyncio
import logging
import os
import time
from typing import Dict, List, Optional, Union
import json

from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletion

logger = logging.getLogger(__name__)


class LLMService:
    """
    OpenAI-compatible LLM API wrapper.

    This class provides a unified interface for interacting with OpenAI-compatible APIs,
    including OpenAI, Azure OpenAI, local LLMs, and other compatible services.
    """

    def __init__(self, model_name: Optional[str] = None, api_key: Optional[str] = None,
                 base_url: Optional[str] = None, **kwargs):
        """
        Initialize the LLM service with OpenAI-compatible configuration.

        Args:
            model_name (str, optional): Name of the model to use
            api_key (str, optional): API key for the service
            base_url (str, optional): Base URL for the API
            **kwargs: Additional configuration options
        """
        # Load configuration from environment variables with fallbacks
        self.model_name = model_name or os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

        # Request configuration
        self.max_retries = int(os.getenv("LLM_MAX_RETRIES", kwargs.get('max_retries', 3)))
        self.timeout_seconds = int(os.getenv("LLM_TIMEOUT_SECONDS", kwargs.get('timeout_seconds', 60)))
        self.temperature = float(os.getenv("LLM_TEMPERATURE", kwargs.get('temperature', 0.1)))
        self.max_tokens = int(os.getenv("LLM_MAX_TOKENS", kwargs.get('max_tokens', 16000)))

        # Rate limiting
        rate_limit_rpm = int(os.getenv("LLM_RATE_LIMIT_RPM", kwargs.get('rate_limit_rpm', 60)))
        self.rate_limit_delay = 60.0 / rate_limit_rpm  # Convert RPM to delay between requests

        # Request tracking
        self.last_request_time = 0
        self.request_count = 0

        # Validate configuration
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")

        # Initialize OpenAI clients
        self._initialize_clients()

        logger.info(f"Initialized OpenAI-compatible LLM service:")
        logger.info(f"  Model: {self.model_name}")
        logger.info(f"  Base URL: {self.base_url}")
        logger.info(f"  Max retries: {self.max_retries}")
        logger.info(f"  Timeout: {self.timeout_seconds}s")

    def _initialize_clients(self):
        """Initialize OpenAI sync and async clients."""
        try:
            # Initialize synchronous client
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                max_retries=self.max_retries
            )

            # Initialize asynchronous client
            self.async_client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                max_retries=self.max_retries
            )

            logger.info("OpenAI-compatible clients initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize OpenAI clients: {e}")
            raise
    
    async def query_async(self, prompt: str, step_name: str = "unknown") -> str:
        """
        Send an asynchronous query to the LLM using OpenAI-compatible API.

        Args:
            prompt (str): The prompt to send to the LLM
            step_name (str): Name of the processing step for logging/debugging

        Returns:
            str: The response from the LLM

        Raises:
            Exception: If the query fails after all retries
        """
        for attempt in range(self.max_retries):
            try:
                # Rate limiting
                await self._apply_rate_limit()

                # Make the API call
                response = await self._query_openai_async(prompt, step_name)

                self.request_count += 1
                logger.debug(f"LLM query successful (attempt {attempt + 1})")
                return response

            except Exception as e:
                logger.warning(f"LLM query attempt {attempt + 1} failed: {e}")
                if attempt == self.max_retries - 1:
                    logger.error(f"All {self.max_retries} attempts failed for LLM query")
                    raise

                # Exponential backoff
                await asyncio.sleep(2 ** attempt)

        raise Exception("LLM query failed after all retries")
    
    def query(self, prompt: str, step_name: str = "unknown") -> str:
        """
        Send a synchronous query to the LLM using OpenAI-compatible API.

        Args:
            prompt (str): The prompt to send to the LLM
            step_name (str): Name of the processing step for logging/debugging

        Returns:
            str: The response from the LLM
        """
        try:
            # Apply rate limiting
            self._apply_rate_limit_sync()

            # Make the API call
            response = self._query_openai_sync(prompt, step_name)

            self.request_count += 1
            logger.debug("LLM sync query successful")
            return response

        except Exception as e:
            logger.error(f"LLM sync query failed: {e}")
            raise

    def _query_openai_sync(self, prompt: str, step_name: str = "unknown") -> str:
        """
        Send a synchronous query to OpenAI-compatible API.

        Args:
            prompt (str): The prompt to send
            step_name (str): Name of the processing step for logging/debugging

        Returns:
            str: The response text
        """
        try:
            # Only log basic info to main log, detailed info goes to debug log
            logger.info(f"LLM sync request - Model: {self.model_name}, Prompt: {len(prompt)} chars")
            logger.debug(f"Sending sync request to LLM - Model: {self.model_name}, Max tokens: {self.max_tokens}")
            logger.debug(f"Prompt length: {len(prompt)} characters")
            logger.debug(f"Prompt preview: {prompt[:200]}...")

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout_seconds
            )

            # 详细记录响应信息
            logger.debug(f"Sync LLM response object: {response}")
            logger.debug(f"Response choices count: {len(response.choices) if response.choices else 0}")

            if response.choices and response.choices[0].message.content:
                content = response.choices[0].message.content
                logger.info(f"LLM sync response: {len(content)} chars, reason: {response.choices[0].finish_reason}")
                logger.debug(f"Sync LLM response received: {len(content)} characters")
                logger.debug(f"Finish reason: {response.choices[0].finish_reason}")
                logger.debug(f"Full sync LLM response: {content}")

                # 保存原始响应到文件
                self._save_raw_response(prompt, content, f"sync_{step_name}")

                return content.strip()
            else:
                logger.warning(f"Empty sync LLM response, reason: {response.choices[0].finish_reason if response.choices else 'no_choices'}")
                logger.debug("Empty response from sync LLM")
                logger.debug(f"Response choices: {response.choices}")
                if response.choices:
                    logger.debug(f"First choice content: {response.choices[0].message.content}")
                    logger.debug(f"Finish reason: {response.choices[0].finish_reason}")
                logger.debug(f"Full response object: {response}")

                # 保存空响应的调试信息
                self._save_raw_response(prompt, f"EMPTY_RESPONSE: {response}", f"sync_{step_name}_empty")

                return ""

        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            logger.error(f"Request details - Model: {self.model_name}, Prompt length: {len(prompt)}")

            # 保存错误信息
            self._save_raw_response(prompt, f"ERROR: {e}", f"sync_{step_name}_error")

            raise

    async def _query_openai_async(self, prompt: str, step_name: str = "unknown") -> str:
        """
        Send an async query to OpenAI-compatible API.

        Args:
            prompt (str): The prompt to send
            step_name (str): Name of the processing step for logging/debugging

        Returns:
            str: The response text
        """
        try:
            # Only log basic info to main log, detailed info goes to debug log
            logger.info(f"LLM async request - Model: {self.model_name}, Prompt: {len(prompt)} chars")
            logger.debug(f"Sending request to LLM - Model: {self.model_name}, Max tokens: {self.max_tokens}")
            logger.debug(f"Prompt length: {len(prompt)} characters")
            logger.debug(f"Prompt preview: {prompt[:200]}...")

            response = await self.async_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout_seconds
            )

            # 详细记录响应信息
            logger.debug(f"LLM response object: {response}")
            logger.debug(f"Response choices count: {len(response.choices) if response.choices else 0}")

            if response.choices and response.choices[0].message.content:
                content = response.choices[0].message.content
                logger.info(f"LLM async response: {len(content)} chars, reason: {response.choices[0].finish_reason}")
                logger.debug(f"LLM response received: {len(content)} characters")
                logger.debug(f"Finish reason: {response.choices[0].finish_reason}")
                logger.debug(f"Full LLM response: {content}")

                # 保存原始响应到文件
                self._save_raw_response(prompt, content, f"async_{step_name}")

                return content.strip()
            else:
                logger.warning(f"Empty async LLM response, reason: {response.choices[0].finish_reason if response.choices else 'no_choices'}")
                logger.debug("Empty response from LLM")
                logger.debug(f"Response choices: {response.choices}")
                if response.choices:
                    logger.debug(f"First choice content: {response.choices[0].message.content}")
                    logger.debug(f"Finish reason: {response.choices[0].finish_reason}")
                logger.debug(f"Full response object: {response}")

                # 保存空响应的调试信息
                self._save_raw_response(prompt, f"EMPTY_RESPONSE: {response}", f"async_{step_name}_empty")

                return ""

        except Exception as e:
            logger.error(f"OpenAI async API error: {e}")
            logger.error(f"Request details - Model: {self.model_name}, Prompt length: {len(prompt)}")

            # 保存错误信息
            self._save_raw_response(prompt, f"ERROR: {e}", f"async_{step_name}_error")

            raise

    def _save_raw_response(self, prompt: str, response: str, response_type: str):
        """
        保存原始LLM响应到文件用于调试

        Args:
            prompt (str): 发送的提示词
            response (str): LLM的响应
            response_type (str): 响应类型标识
        """
        try:
            import os
            from datetime import datetime

            # 创建调试目录
            debug_dir = "logs/llm_raw_responses"
            os.makedirs(debug_dir, exist_ok=True)

            # 生成文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{debug_dir}/{response_type}_{timestamp}.txt"

            # 保存内容
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write(f"TIMESTAMP: {datetime.now().isoformat()}\n")
                f.write(f"RESPONSE_TYPE: {response_type}\n")
                f.write(f"MODEL: {self.model_name}\n")
                f.write(f"PROMPT_LENGTH: {len(prompt)}\n")
                f.write(f"RESPONSE_LENGTH: {len(response)}\n")
                f.write("=" * 80 + "\n")
                f.write("PROMPT:\n")
                f.write("-" * 40 + "\n")
                f.write(prompt)
                f.write("\n" + "-" * 40 + "\n")
                f.write("RESPONSE:\n")
                f.write("-" * 40 + "\n")
                f.write(response)
                f.write("\n" + "-" * 40 + "\n")

            logger.debug(f"Raw response saved to: {filename}")

        except Exception as e:
            logger.error(f"Failed to save raw response: {e}")

    def _apply_rate_limit_sync(self):
        """Apply rate limiting for synchronous requests."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time

        if time_since_last < self.rate_limit_delay:
            sleep_time = self.rate_limit_delay - time_since_last
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    async def _apply_rate_limit(self):
        """Apply rate limiting for asynchronous requests."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time

        if time_since_last < self.rate_limit_delay:
            sleep_time = self.rate_limit_delay - time_since_last
            await asyncio.sleep(sleep_time)

        self.last_request_time = time.time()
    
    async def batch_query_async(self, prompts: List[str], max_concurrent: int = 5) -> List[str]:
        """
        Send multiple queries concurrently with controlled concurrency.
        
        Args:
            prompts (List[str]): List of prompts to send
            max_concurrent (int): Maximum number of concurrent requests
            
        Returns:
            List[str]: List of responses in the same order as prompts
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def bounded_query(prompt: str) -> str:
            async with semaphore:
                return await self.query_async(prompt)
        
        # Create tasks for all prompts
        tasks = [bounded_query(prompt) for prompt in prompts]
        
        # Execute all tasks concurrently
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        results = []
        for i, response in enumerate(responses):
            if isinstance(response, Exception):
                logger.error(f"Query {i} failed: {response}")
                results.append("")  # Return empty string for failed queries
            else:
                results.append(response)
        
        return results
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the LLM service usage.

        Returns:
            Dict: Usage statistics
        """
        return {
            'model_name': self.model_name,
            'base_url': self.base_url,
            'request_count': self.request_count,
            'max_retries': self.max_retries,
            'timeout_seconds': self.timeout_seconds,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'rate_limit_delay': self.rate_limit_delay
        }
