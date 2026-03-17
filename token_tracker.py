"""
Token Usage Tracking Module

Tracks token usage for RAG requests including:
- Input tokens (query + context)
- Output tokens (response)
- Total tokens per request
- Daily and cumulative statistics

Since Ollama doesn't provide exact token counts, this module uses
estimation based on character count (approximately 4 chars = 1 token).
"""

import os
import json
import time
from datetime import datetime, date
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict, field
from pathlib import Path
import threading


# ============================================
# Configuration
# ============================================

TOKEN_STATS_FILE = "token_usage_stats.json"

# Token estimation ratio (characters per token)
# For Chinese text: approximately 1 token ≈ 2-4 characters
# For English text: approximately 1 token ≈ 4 characters
CHARS_PER_TOKEN = 4


# ============================================
# Data Models
# ============================================

@dataclass
class TokenUsage:
    """Token usage for a single request"""
    timestamp: str
    conversation_id: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    context_length: int  # Number of documents retrieved
    query_length: int   # Query character length
    response_length: int  # Response character length


@dataclass
class DailyStats:
    """Daily token usage statistics"""
    date: str
    total_requests: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    avg_input_tokens: float
    avg_output_tokens: float
    unique_conversations: int


@dataclass
class ModelStats:
    """Per-model token usage statistics"""
    model: str
    total_requests: int
    total_tokens: int
    avg_tokens_per_request: float


# ============================================
# Token Tracker
# ============================================

class TokenTracker:
    """
    Token usage tracker for RAG requests.
    
    Tracks:
    - Per-request token usage
    - Daily statistics
    - Per-model statistics
    - Per-conversation statistics
    
    Usage:
        tracker = TokenTracker()
        
        # Record a request
        tracker.record_usage(
            conversation_id="conv_123",
            model="gemma3:12b",
            query="什麼是道路使用者守則？",
            context="[retrieved documents...]",
            response="道路使用者守則是..."
        )
        
        # Get statistics
        stats = tracker.get_daily_stats()
        model_stats = tracker.get_model_stats()
    """
    
    def __init__(self, stats_file: str = TOKEN_STATS_FILE):
        self.stats_file = stats_file
        self._lock = threading.Lock()
        self._usage_history: List[TokenUsage] = []
        self._load_stats()
    
    def _load_stats(self):
        """Load stats from file"""
        if os.path.exists(self.stats_file):
            try:
                with open(self.stats_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self._usage_history = [
                        TokenUsage(**usage) for usage in data.get('history', [])
                    ]
            except Exception as e:
                print(f"Failed to load token stats: {e}")
                self._usage_history = []
    
    def _save_stats(self):
        """Save stats to file"""
        try:
            with open(self.stats_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'history': [asdict(usage) for usage in self._usage_history]
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Failed to save token stats: {e}")
    
    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate token count from text.
        
        Uses character count divided by chars per token ratio.
        This is an approximation - actual token counts vary by model.
        """
        if not text:
            return 0
        return max(1, len(text) // CHARS_PER_TOKEN)
    
    def record_usage(
        self,
        conversation_id: str,
        model: str,
        query: str,
        context: str,
        response: str,
        context_length: int = 1
    ):
        """
        Record token usage for a request.
        
        Args:
            conversation_id: Unique conversation identifier
            model: LLM model name
            query: User query
            context: Retrieved context (combined)
            response: LLM response
            context_length: Number of documents retrieved
        """
        with self._lock:
            # Estimate tokens
            input_tokens = self._estimate_tokens(query) + self._estimate_tokens(context)
            output_tokens = self._estimate_tokens(response)
            total_tokens = input_tokens + output_tokens
            
            # Create usage record
            usage = TokenUsage(
                timestamp=datetime.now().isoformat(),
                conversation_id=conversation_id,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                context_length=context_length,
                query_length=len(query),
                response_length=len(response)
            )
            
            self._usage_history.append(usage)
            
            # Keep history limited to last 10000 records
            if len(self._usage_history) > 10000:
                self._usage_history = self._usage_history[-5000:]
            
            self._save_stats()
    
    def get_daily_stats(self, days: int = 7) -> List[DailyStats]:
        """
        Get daily token usage statistics.
        
        Args:
            days: Number of days to include (default: 7)
            
        Returns:
            List of daily statistics
        """
        with self._lock:
            today = date.today()
            daily_data: Dict[str, Dict] = {}
            
            for usage in self._usage_history:
                usage_date = datetime.fromisoformat(usage.timestamp).date()
                days_ago = (today - usage_date).days
                
                if days_ago >= days:
                    continue
                
                date_str = usage_date.isoformat()
                
                if date_str not in daily_data:
                    daily_data[date_str] = {
                        'requests': [],
                        'input_tokens': 0,
                        'output_tokens': 0,
                        'total_tokens': 0,
                        'conversations': set()
                    }
                
                daily_data[date_str]['requests'].append(usage)
                daily_data[date_str]['input_tokens'] += usage.input_tokens
                daily_data[date_str]['output_tokens'] += usage.output_tokens
                daily_data[date_str]['total_tokens'] += usage.total_tokens
                daily_data[date_str]['conversations'].add(usage.conversation_id)
            
            # Convert to stats
            stats = []
            for date_str, data in sorted(daily_data.items()):
                req_count = len(data['requests'])
                stats.append(DailyStats(
                    date=date_str,
                    total_requests=req_count,
                    total_input_tokens=data['input_tokens'],
                    total_output_tokens=data['output_tokens'],
                    total_tokens=data['total_tokens'],
                    avg_input_tokens=data['input_tokens'] / req_count if req_count > 0 else 0,
                    avg_output_tokens=data['output_tokens'] / req_count if req_count > 0 else 0,
                    unique_conversations=len(data['conversations'])
                ))
            
            return stats
    
    def get_model_stats(self) -> List[ModelStats]:
        """
        Get per-model token usage statistics.
        
        Returns:
            List of model statistics
        """
        with self._lock:
            model_data: Dict[str, Dict] = {}
            
            for usage in self._usage_history:
                model = usage.model
                
                if model not in model_data:
                    model_data[model] = {
                        'requests': [],
                        'total_tokens': 0
                    }
                
                model_data[model]['requests'].append(usage)
                model_data[model]['total_tokens'] += usage.total_tokens
            
            # Convert to stats
            stats = []
            for model, data in sorted(model_data.items()):
                req_count = len(data['requests'])
                stats.append(ModelStats(
                    model=model,
                    total_requests=req_count,
                    total_tokens=data['total_tokens'],
                    avg_tokens_per_request=data['total_tokens'] / req_count if req_count > 0 else 0
                ))
            
            return stats
    
    def get_conversation_stats(self, conversation_id: str) -> Dict[str, Any]:
        """
        Get statistics for a specific conversation.
        
        Args:
            conversation_id: Conversation identifier
            
        Returns:
            Dictionary with conversation statistics
        """
        with self._lock:
            conv_usage = [u for u in self._usage_history 
                         if u.conversation_id == conversation_id]
            
            if not conv_usage:
                return {
                    'conversation_id': conversation_id,
                    'exists': False
                }
            
            total_input = sum(u.input_tokens for u in conv_usage)
            total_output = sum(u.output_tokens for u in conv_usage)
            total_tokens = sum(u.total_tokens for u in conv_usage)
            
            return {
                'conversation_id': conversation_id,
                'exists': True,
                'total_requests': len(conv_usage),
                'total_input_tokens': total_input,
                'total_output_tokens': total_output,
                'total_tokens': total_tokens,
                'first_request': conv_usage[0].timestamp,
                'last_request': conv_usage[-1].timestamp
            }
    
    def get_total_stats(self) -> Dict[str, Any]:
        """
        Get overall token usage statistics.
        
        Returns:
            Dictionary with total statistics
        """
        with self._lock:
            if not self._usage_history:
                return {
                    'total_requests': 0,
                    'total_input_tokens': 0,
                    'total_output_tokens': 0,
                    'total_tokens': 0,
                    'unique_conversations': 0,
                    'unique_models': 0
                }
            
            total_input = sum(u.input_tokens for u in self._usage_history)
            total_output = sum(u.output_tokens for u in self._usage_history)
            total_tokens = sum(u.total_tokens for u in self._usage_history)
            
            conversations = set(u.conversation_id for u in self._usage_history)
            models = set(u.model for u in self._usage_history)
            
            return {
                'total_requests': len(self._usage_history),
                'total_input_tokens': total_input,
                'total_output_tokens': total_output,
                'total_tokens': total_tokens,
                'unique_conversations': len(conversations),
                'unique_models': len(models),
                'first_request': self._usage_history[0].timestamp,
                'last_request': self._usage_history[-1].timestamp
            }
    
    def get_recent_usage(self, limit: int = 10) -> List[TokenUsage]:
        """
        Get recent token usage records.
        
        Args:
            limit: Number of recent records to return
            
        Returns:
            List of recent token usage records
        """
        with self._lock:
            return self._usage_history[-limit:]
    
    def clear_stats(self):
        """Clear all statistics"""
        with self._lock:
            self._usage_history = []
            self._save_stats()


# ============================================
# Global Tracker Instance
# ============================================

# Global token tracker instance
_token_tracker: Optional[TokenTracker] = None


def get_token_tracker() -> TokenTracker:
    """Get global token tracker instance"""
    global _token_tracker
    if _token_tracker is None:
        _token_tracker = TokenTracker()
    return _token_tracker


# ============================================
# Helper Functions
# ============================================

def format_token_count(tokens: int) -> str:
    """Format token count with thousands separator"""
    return f"{tokens:,}"


def estimate_cost(
    input_tokens: int, 
    output_tokens: int,
    input_cost_per_1k: float = 0.0,
    output_cost_per_1k: float = 0.0
) -> float:
    """
    Estimate cost based on token counts.
    
    Since we're using local Ollama, this is for reference only.
    
    Args:
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        input_cost_per_1k: Cost per 1K input tokens (default: $0 for local)
        output_cost_per_1k: Cost per 1K output tokens (default: $0 for local)
        
    Returns:
        Estimated cost
    """
    return (input_tokens / 1000 * input_cost_per_1k + 
            output_tokens / 1000 * output_cost_per_1k)
