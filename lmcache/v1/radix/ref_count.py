# SPDX-License-Identifier: Apache-2.0
"""
Reference Counting for KV Block Lifecycle Management.

This module provides fine-grained reference counting for KV blocks,
enabling precise memory management and safe eviction policies.

Key features:
1. Per-block reference tracking
2. Generation-based garbage collection
3. Configurable eviction policies
"""

# Standard
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set
import time
import threading
import weakref


class RefCountPolicy(Enum):
    """Policy for reference counting and eviction."""
    CONSERVATIVE = "conservative"  # Keep blocks as long as possible
    BALANCED = "balanced"          # Balance between memory and reuse
    AGGRESSIVE = "aggressive"      # Evict as soon as possible


@dataclass
class BlockRef:
    """
    Reference information for a KV block.
    
    Tracks:
    - Reference count (active users)
    - Last access time
    - Access frequency
    - Source node (radix tree node)
    """
    block_id: int
    ref_count: int = 0
    last_access_time: float = field(default_factory=time.time)
    access_count: int = 0
    creation_time: float = field(default_factory=time.time)
    size_bytes: int = 0
    
    # Source tracking
    source_node: Optional[Any] = None  # Weak reference to radix node
    
    # Generation for GC
    generation: int = 0
    
    # Lock for thread-safe operations
    _lock: threading.RLock = field(default_factory=threading.RLock)
    
    def increment(self) -> int:
        """Increment reference count and return new value."""
        with self._lock:
            self.ref_count += 1
            self.access_count += 1
            self.last_access_time = time.time()
            return self.ref_count
    
    def decrement(self) -> int:
        """Decrement reference count and return new value."""
        with self._lock:
            if self.ref_count > 0:
                self.ref_count -= 1
            self.last_access_time = time.time()
            return self.ref_count
    
    @property
    def is_in_use(self) -> bool:
        """Check if block is currently in use."""
        return self.ref_count > 0
    
    @property
    def age_seconds(self) -> float:
        """Get the age of this block in seconds."""
        return time.time() - self.creation_time
    
    @property
    def idle_seconds(self) -> float:
        """Get the idle time since last access."""
        return time.time() - self.last_access_time
    
    def get_eviction_priority(self, policy: RefCountPolicy) -> float:
        """
        Calculate eviction priority (higher = more likely to evict).
        
        Args:
            policy: The eviction policy to use
            
        Returns:
            Float priority value (higher = more likely to evict)
        """
        if self.is_in_use:
            return -1.0  # Cannot evict blocks in use
        
        # Base priority on idle time
        idle_weight = self.idle_seconds
        
        # Adjust based on access frequency
        freq_weight = 1.0 / (self.access_count + 1)
        
        # Policy-specific adjustments
        if policy == RefCountPolicy.CONSERVATIVE:
            # Keep blocks longer
            return idle_weight * 0.5 * freq_weight
        elif policy == RefCountPolicy.AGGRESSIVE:
            # Evict quickly
            return idle_weight * 2.0 * freq_weight
        else:  # BALANCED
            return idle_weight * freq_weight
    
    def __repr__(self) -> str:
        return (
            f"BlockRef(id={self.block_id}, refs={self.ref_count}, "
            f"accesses={self.access_count}, idle={self.idle_seconds:.1f}s)"
        )


class RefCountManager:
    """
    Manager for KV block reference counting.
    
    This class coordinates:
    1. Block reference tracking
    2. Eviction candidate selection
    3. Generation-based garbage collection
    4. Integration with radix tree nodes
    
    Usage:
        manager = RefCountManager()
        
        # Register a new block
        manager.register_block(100, size_bytes=4096)
        
        # Increment reference (when block is used)
        manager.increment_ref(100)
        
        # Decrement reference (when block is released)
        manager.decrement_ref(100)
        
        # Get eviction candidates
        candidates = manager.get_eviction_candidates(max_count=10)
    """
    
    def __init__(
        self,
        policy: RefCountPolicy = RefCountPolicy.BALANCED,
        gc_generation_threshold: int = 100,
        max_idle_seconds: float = 3600.0,  # 1 hour
    ):
        """
        Initialize the reference count manager.
        
        Args:
            policy: The eviction policy to use
            gc_generation_threshold: Number of operations before GC
            max_idle_seconds: Maximum idle time before eviction candidate
        """
        self.policy = policy
        self.gc_generation_threshold = gc_generation_threshold
        self.max_idle_seconds = max_idle_seconds
        
        self._blocks: Dict[int, BlockRef] = {}
        self._generation = 0
        self._lock = threading.RLock()
        
        # Statistics
        self._total_blocks_created = 0
        self._total_blocks_evicted = 0
        self._total_refs_incremented = 0
        self._total_refs_decremented = 0
    
    @property
    def block_count(self) -> int:
        """Get the total number of tracked blocks."""
        return len(self._blocks)
    
    @property
    def active_refs(self) -> int:
        """Get the total number of active references."""
        return sum(b.ref_count for b in self._blocks.values())
    
    def register_block(
        self,
        block_id: int,
        size_bytes: int = 0,
        source_node: Optional[Any] = None,
    ) -> BlockRef:
        """
        Register a new KV block.
        
        Args:
            block_id: The unique block identifier
            size_bytes: Size of the block in bytes
            source_node: Optional source node (radix tree node)
            
        Returns:
            The created BlockRef
        """
        with self._lock:
            if block_id in self._blocks:
                return self._blocks[block_id]
            
            block_ref = BlockRef(
                block_id=block_id,
                size_bytes=size_bytes,
                source_node=source_node,
                generation=self._generation,
            )
            self._blocks[block_id] = block_ref
            self._total_blocks_created += 1
            
            return block_ref
    
    def unregister_block(self, block_id: int) -> Optional[BlockRef]:
        """
        Unregister a KV block.
        
        Args:
            block_id: The block identifier
            
        Returns:
            The removed BlockRef, or None if not found
        """
        with self._lock:
            block_ref = self._blocks.pop(block_id, None)
            if block_ref is not None:
                self._total_blocks_evicted += 1
            return block_ref
    
    def get_block(self, block_id: int) -> Optional[BlockRef]:
        """Get block reference by ID."""
        return self._blocks.get(block_id)
    
    def increment_ref(self, block_id: int) -> int:
        """
        Increment the reference count for a block.
        
        Args:
            block_id: The block identifier
            
        Returns:
            The new reference count
        """
        with self._lock:
            block_ref = self._blocks.get(block_id)
            if block_ref is None:
                return 0
            
            self._total_refs_incremented += 1
            self._generation += 1
            return block_ref.increment()
    
    def decrement_ref(self, block_id: int) -> int:
        """
        Decrement the reference count for a block.
        
        Args:
            block_id: The block identifier
            
        Returns:
            The new reference count
        """
        with self._lock:
            block_ref = self._blocks.get(block_id)
            if block_ref is None:
                return 0
            
            self._total_refs_decremented += 1
            self._generation += 1
            return block_ref.decrement()
    
    def is_block_in_use(self, block_id: int) -> bool:
        """Check if a block is currently in use."""
        block_ref = self._blocks.get(block_id)
        return block_ref is not None and block_ref.is_in_use
    
    def can_evict_block(self, block_id: int) -> bool:
        """Check if a block can be safely evicted."""
        block_ref = self._blocks.get(block_id)
        if block_ref is None:
            return False
        return not block_ref.is_in_use and block_ref.idle_seconds >= 0
    
    def get_eviction_candidates(
        self,
        max_count: int = 10,
        min_idle_seconds: Optional[float] = None,
    ) -> List[int]:
        """
        Get blocks that are candidates for eviction.
        
        Args:
            max_count: Maximum number of candidates to return
            min_idle_seconds: Minimum idle time (uses max_idle_seconds if None)
            
        Returns:
            List of block IDs sorted by eviction priority (highest first)
        """
        min_idle = (
            self.max_idle_seconds if min_idle_seconds is None else min_idle_seconds
        )
        
        with self._lock:
            candidates = []
            
            for block_id, block_ref in self._blocks.items():
                if not block_ref.is_in_use and block_ref.idle_seconds >= min_idle:
                    priority = block_ref.get_eviction_priority(self.policy)
                    if priority >= 0:
                        candidates.append((block_id, priority))
            
            # Sort by priority (descending)
            candidates.sort(key=lambda x: x[1], reverse=True)
            
            return [block_id for block_id, _ in candidates[:max_count]]
    
    def evict_blocks(
        self,
        block_ids: List[int],
    ) -> List[int]:
        """
        Evict specified blocks.
        
        Args:
            block_ids: List of block IDs to evict
            
        Returns:
            List of actually evicted block IDs
        """
        evicted = []
        
        with self._lock:
            for block_id in block_ids:
                if self.can_evict_block(block_id):
                    del self._blocks[block_id]
                    evicted.append(block_id)
                    self._total_blocks_evicted += 1
        
        return evicted
    
    def run_gc(self) -> int:
        """
        Run garbage collection on idle blocks.
        
        Returns:
            Number of blocks evicted
        """
        with self._lock:
            candidates = self.get_eviction_candidates(
                max_count=len(self._blocks),
                min_idle_seconds=self.max_idle_seconds,
            )
            return len(self.evict_blocks(candidates))
    
    def get_stats(self) -> Dict[str, Any]:
        """Get reference counting statistics."""
        with self._lock:
            total_size = sum(b.size_bytes for b in self._blocks.values())
            active_blocks = sum(1 for b in self._blocks.values() if b.is_in_use)
            avg_refs = (
                self.active_refs / len(self._blocks)
                if self._blocks else 0
            )
            avg_idle = (
                sum(b.idle_seconds for b in self._blocks.values()) / len(self._blocks)
                if self._blocks else 0
            )
            
            return {
                "block_count": len(self._blocks),
                "active_blocks": active_blocks,
                "total_refs": self.active_refs,
                "avg_refs_per_block": avg_refs,
                "total_size_bytes": total_size,
                "avg_idle_seconds": avg_idle,
                "generation": self._generation,
                "total_created": self._total_blocks_created,
                "total_evicted": self._total_blocks_evicted,
                "total_increments": self._total_refs_incremented,
                "total_decrements": self._total_refs_decremented,
            }
    
    def clear(self) -> None:
        """Clear all tracked blocks."""
        with self._lock:
            self._blocks.clear()
            self._generation = 0
    
    def batch_increment_refs(self, block_ids: List[int]) -> Dict[int, int]:
        """
        Increment reference counts for multiple blocks.
        
        Args:
            block_ids: List of block IDs
            
        Returns:
            Dict mapping block_id to new ref count
        """
        results = {}
        with self._lock:
            for block_id in block_ids:
                results[block_id] = self.increment_ref(block_id)
        return results
    
    def batch_decrement_refs(self, block_ids: List[int]) -> Dict[int, int]:
        """
        Decrement reference counts for multiple blocks.
        
        Args:
            block_ids: List of block IDs
            
        Returns:
            Dict mapping block_id to new ref count
        """
        results = {}
        with self._lock:
            for block_id in block_ids:
                results[block_id] = self.decrement_ref(block_id)
        return results
