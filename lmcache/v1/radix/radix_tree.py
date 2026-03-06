# SPDX-License-Identifier: Apache-2.0
"""
Radix Tree Implementation for Prefix-Based KV Cache Sharing.

This module implements a radix tree (compact prefix tree) for efficient
prefix matching and KV cache sharing, similar to SGLang's Radix Attention.

Key features:
1. O(k) prefix lookup where k = token length
2. Automatic prefix merging for storage efficiency
3. Support for reference counting on nodes
"""

# Standard
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import threading


@dataclass
class PrefixMatch:
    """
    Result of a prefix match operation in the radix tree.
    
    Attributes:
        matched_length: Number of tokens that matched
        matched_node: The node where the match ended
        is_exact: Whether the match is exact (full prefix match)
        kv_blocks: List of KV block references for the matched prefix
        remaining_tokens: Tokens that didn't match (for suffix computation)
    """
    matched_length: int = 0
    matched_node: Optional["RadixNode"] = None
    is_exact: bool = False
    kv_blocks: List[int] = field(default_factory=list)
    remaining_tokens: Tuple[int, ...] = field(default_factory=tuple)
    
    @property
    def has_match(self) -> bool:
        """Check if there was any match."""
        return self.matched_length > 0
    
    def __repr__(self) -> str:
        return (
            f"PrefixMatch(length={self.matched_length}, "
            f"exact={self.is_exact}, blocks={len(self.kv_blocks)})"
        )


@dataclass
class RadixNode:
    """
    A node in the radix tree.
    
    Each node represents a prefix (sequence of tokens) and may have:
    - Children: Extensions of this prefix
    - KV blocks: The cached KV data for this prefix
    - Reference count: Number of active references
    
    The tree is compact: nodes only exist where prefixes diverge.
    """
    # The token sequence for this node (prefix fragment)
    tokens: Tuple[int, ...] = field(default_factory=tuple)
    
    # Children nodes: first_token -> child_node
    children: Dict[int, "RadixNode"] = field(default_factory=dict)
    
    # KV block references for this prefix
    kv_blocks: List[int] = field(default_factory=list)
    
    # Reference count for lifecycle management
    ref_count: int = 0
    
    # Parent node (for traversal)
    parent: Optional["RadixNode"] = None
    
    # Lock for thread-safe operations
    _lock: threading.RLock = field(default_factory=threading.RLock)
    
    # Cached depth (distance from root)
    _depth: int = 0
    
    # Cached total prefix length (sum of all ancestor tokens + this node's tokens)
    _prefix_length: int = 0
    
    @property
    def is_leaf(self) -> bool:
        """Check if this is a leaf node."""
        return len(self.children) == 0
    
    @property
    def has_kv(self) -> bool:
        """Check if this node has KV blocks."""
        return len(self.kv_blocks) > 0
    
    @property
    def token_count(self) -> int:
        """Get the number of tokens in this node."""
        return len(self.tokens)
    
    @property
    def total_prefix_length(self) -> int:
        """Get the total prefix length from root to this node."""
        return self._prefix_length
    
    def add_child(self, first_token: int, child: "RadixNode") -> None:
        """Add a child node."""
        with self._lock:
            child.parent = self
            child._depth = self._depth + 1
            child._prefix_length = self._prefix_length + len(child.tokens)
            self.children[first_token] = child
    
    def remove_child(self, first_token: int) -> Optional["RadixNode"]:
        """Remove and return a child node."""
        with self._lock:
            child = self.children.pop(first_token, None)
            if child is not None:
                child.parent = None
            return child
    
    def increment_ref(self) -> int:
        """Increment reference count and return new value."""
        with self._lock:
            self.ref_count += 1
            return self.ref_count
    
    def decrement_ref(self) -> int:
        """Decrement reference count and return new value."""
        with self._lock:
            if self.ref_count > 0:
                self.ref_count -= 1
            return self.ref_count
    
    def can_delete(self) -> bool:
        """Check if this node can be safely deleted."""
        return self.ref_count == 0 and self.is_leaf and not self.has_kv
    
    def get_full_prefix(self) -> Tuple[int, ...]:
        """Get the full prefix from root to this node."""
        result = []
        node = self
        while node is not None and node.tokens:
            result.insert(0, node.tokens)
            node = node.parent
        return tuple(t for ts in result for t in ts)
    
    def __repr__(self) -> str:
        token_preview = self.tokens[:5] if len(self.tokens) > 5 else self.tokens
        suffix = "..." if len(self.tokens) > 5 else ""
        return (
            f"RadixNode(tokens={token_preview}{suffix}, "
            f"children={len(self.children)}, refs={self.ref_count}, "
            f"blocks={len(self.kv_blocks)})"
        )


class RadixTree:
    """
    Radix tree for prefix-based KV cache sharing.
    
    This implements a compact prefix tree where:
    - Each node represents a token sequence fragment
    - Common prefixes are shared automatically
    - KV blocks are stored at nodes with complete prefixes
    
    Usage:
        tree = RadixTree()
        
        # Insert a sequence with KV blocks
        node = tree.insert([1, 2, 3, 4, 5], kv_blocks=[100, 101])
        
        # Find longest prefix match
        match = tree.find_longest_prefix([1, 2, 3, 4, 5, 6, 7])
        print(f"Matched {match.matched_length} tokens")
        
        # Remove a sequence
        tree.remove([1, 2, 3, 4, 5])
    
    Thread Safety:
        All operations are thread-safe using fine-grained locking.
    """
    
    def __init__(self, block_size: int = 256):
        """
        Initialize the radix tree.
        
        Args:
            block_size: The block size for KV cache (tokens per block)
        """
        self.block_size = block_size
        self._root = RadixNode(tokens=())
        self._lock = threading.RLock()
        
        # Statistics
        self._node_count = 1  # Root node
        self._total_tokens = 0
        self._total_blocks = 0
    
    @property
    def node_count(self) -> int:
        """Get the total number of nodes in the tree."""
        return self._node_count
    
    @property
    def total_tokens(self) -> int:
        """Get the total number of tokens stored."""
        return self._total_tokens
    
    @property
    def total_blocks(self) -> int:
        """Get the total number of KV blocks stored."""
        return self._total_blocks
    
    def insert(
        self,
        tokens: Sequence[int],
        kv_blocks: Optional[List[int]] = None,
        increment_ref: bool = True,
    ) -> RadixNode:
        """
        Insert a token sequence into the tree.
        
        This will:
        1. Find the longest existing prefix
        2. Split nodes if necessary
        3. Create new nodes for remaining tokens
        4. Store KV blocks at the final node
        
        Args:
            tokens: The token sequence to insert
            kv_blocks: Optional KV block references to store
            increment_ref: Whether to increment reference count
            
        Returns:
            The node where the sequence ends
        """
        tokens = tuple(tokens)
        kv_blocks = kv_blocks or []
        
        with self._lock:
            node = self._root
            pos = 0
            
            while pos < len(tokens):
                first_token = tokens[pos]
                
                if first_token not in node.children:
                    # No matching child, create new node
                    new_tokens = tokens[pos:]
                    new_node = RadixNode(tokens=new_tokens)
                    node.add_child(first_token, new_node)
                    self._node_count += 1
                    self._total_tokens += len(new_tokens)
                    node = new_node
                    break
                
                child = node.children[first_token]
                
                # Find common prefix length
                common_len = self._common_prefix_length(
                    tokens[pos:], child.tokens
                )
                
                if common_len == len(child.tokens):
                    # Full match with child, continue
                    pos += common_len
                    node = child
                elif common_len == 0:
                    # No common prefix, should not happen (first token matches)
                    pos += 1
                    node = child
                else:
                    # Partial match, need to split
                    # Create intermediate node
                    split_node = RadixNode(tokens=child.tokens[:common_len])
                    self._node_count += 1
                    self._total_tokens += common_len
                    
                    # Update child to be suffix
                    child.tokens = child.tokens[common_len:]
                    self._total_tokens -= common_len
                    
                    # Reorganize tree
                    node.remove_child(first_token)
                    node.add_child(first_token, split_node)
                    split_node.add_child(child.tokens[0], child)
                    
                    # Continue with split node
                    pos += common_len
                    node = split_node
                    
                    # If there are remaining tokens, create new node
                    if pos < len(tokens):
                        remaining = tokens[pos:]
                        new_node = RadixNode(tokens=remaining)
                        split_node.add_child(remaining[0], new_node)
                        self._node_count += 1
                        self._total_tokens += len(remaining)
                        node = new_node
                    break
            
            # Store KV blocks and increment reference
            if kv_blocks:
                node.kv_blocks.extend(kv_blocks)
                self._total_blocks += len(kv_blocks)
            
            if increment_ref:
                node.increment_ref()
            
            return node
    
    def find_longest_prefix(
        self,
        tokens: Sequence[int],
    ) -> PrefixMatch:
        """
        Find the longest prefix match in the tree.
        
        Args:
            tokens: The token sequence to match
            
        Returns:
            PrefixMatch with matched length, node, and remaining tokens
        """
        tokens = tuple(tokens)
        
        with self._lock:
            node = self._root
            pos = 0
            last_kv_node = None
            last_kv_pos = 0
            kv_blocks: List[int] = []
            
            while pos < len(tokens):
                first_token = tokens[pos]
                
                if first_token not in node.children:
                    # No matching child
                    break
                
                child = node.children[first_token]
                
                # Check if child tokens match
                child_tokens = child.tokens
                match_len = min(len(child_tokens), len(tokens) - pos)
                
                if tokens[pos:pos + match_len] != child_tokens[:match_len]:
                    # Partial match within the node
                    break
                
                if match_len < len(child_tokens):
                    # Match ends within this node
                    break
                
                # Full match with this node
                pos += match_len
                node = child
                
                # Track last node with KV blocks
                if node.has_kv or node.ref_count > 0:
                    last_kv_node = node
                    last_kv_pos = pos
                    kv_blocks = node.kv_blocks.copy()
            
            # Build result
            if last_kv_node is not None:
                return PrefixMatch(
                    matched_length=last_kv_pos,
                    matched_node=last_kv_node,
                    is_exact=(last_kv_pos == len(tokens)),
                    kv_blocks=kv_blocks,
                    remaining_tokens=tokens[last_kv_pos:],
                )
            
            return PrefixMatch(
                matched_length=0,
                matched_node=None,
                is_exact=False,
                kv_blocks=[],
                remaining_tokens=tokens,
            )
    
    def remove(
        self,
        tokens: Sequence[int],
        decrement_ref: bool = True,
    ) -> bool:
        """
        Remove a token sequence from the tree.
        
        This will:
        1. Find the node for this sequence
        2. Decrement reference count
        3. Clean up nodes with zero references
        
        Args:
            tokens: The token sequence to remove
            decrement_ref: Whether to decrement reference count
            
        Returns:
            True if the sequence was found and removed
        """
        tokens = tuple(tokens)
        
        with self._lock:
            # Find the node
            match = self.find_longest_prefix(tokens)
            
            if not match.is_exact or match.matched_node is None:
                return False
            
            node = match.matched_node
            
            if decrement_ref:
                node.decrement_ref()

            # When no active references remain, clear KV ownership on this node.
            # This keeps remove() semantics aligned with caller expectations.
            if node.ref_count == 0 and node.kv_blocks:
                self._total_blocks -= len(node.kv_blocks)
                node.kv_blocks.clear()
            
            # Clean up if possible
            self._cleanup_node(node)
            return True
    
    def get_all_prefixes(self) -> List[Tuple[Tuple[int, ...], List[int]]]:
        """
        Get all prefixes with their KV blocks.
        
        Returns:
            List of (tokens, kv_blocks) tuples
        """
        result = []
        
        def traverse(node: RadixNode, prefix: Tuple[int, ...]):
            current_prefix = prefix + node.tokens
            if node.has_kv:
                result.append((current_prefix, node.kv_blocks.copy()))
            for child in node.children.values():
                traverse(child, current_prefix)
        
        with self._lock:
            traverse(self._root, ())
        
        return result
    
    def get_stats(self) -> Dict[str, Any]:
        """Get tree statistics."""
        with self._lock:
            # Count nodes with KV blocks
            kv_nodes = 0
            total_refs = 0
            max_depth = 0
            
            def traverse(node: RadixNode, depth: int):
                nonlocal kv_nodes, total_refs, max_depth
                if node.has_kv:
                    kv_nodes += 1
                total_refs += node.ref_count
                max_depth = max(max_depth, depth)
                for child in node.children.values():
                    traverse(child, depth + 1)
            
            traverse(self._root, 0)
            
            return {
                "node_count": self._node_count,
                "total_tokens": self._total_tokens,
                "total_blocks": self._total_blocks,
                "kv_nodes": kv_nodes,
                "total_refs": total_refs,
                "max_depth": max_depth,
                "avg_tokens_per_node": (
                    self._total_tokens / self._node_count
                    if self._node_count > 0 else 0
                ),
            }
    
    def _common_prefix_length(
        self,
        a: Tuple[int, ...],
        b: Tuple[int, ...],
    ) -> int:
        """Find the length of the common prefix between two sequences."""
        min_len = min(len(a), len(b))
        for i in range(min_len):
            if a[i] != b[i]:
                return i
        return min_len
    
    def _cleanup_node(self, node: RadixNode) -> None:
        """Clean up a node if it can be deleted."""
        if node is self._root:
            return
        
        if not node.can_delete():
            return
        
        parent = node.parent
        if parent is None:
            return
        
        # Remove from parent
        first_token = node.tokens[0] if node.tokens else None
        if first_token is not None:
            parent.remove_child(first_token)
            self._node_count -= 1
            self._total_tokens -= len(node.tokens)
            self._total_blocks -= len(node.kv_blocks)
        
        # Try to merge parent with single child
        if parent is not self._root and len(parent.children) == 1:
            # Merge parent with its only child
            child = list(parent.children.values())[0]
            parent.tokens = parent.tokens + child.tokens
            parent.kv_blocks = child.kv_blocks
            parent.children = child.children
            parent.ref_count = child.ref_count
            self._node_count -= 1
            
            # Update child references
            for grandchild in parent.children.values():
                grandchild.parent = parent
        
        # Recursively clean up parent
        self._cleanup_node(parent)
    
    def clear(self) -> None:
        """Clear the entire tree."""
        with self._lock:
            self._root = RadixNode(tokens=())
            self._node_count = 1
            self._total_tokens = 0
            self._total_blocks = 0
