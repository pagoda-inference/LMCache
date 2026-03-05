# SPDX-License-Identifier: Apache-2.0
"""
Budgeted Remap for LAP (Locality-Aware Placement).

This module implements budgeted remap for KV cache reorganization:
1. Move blocks between regions under resource budget
2. Only execute during low-load windows
3. Strictly limit resource competition with main path

See DEV_UNIFIED_PLAN.md Section 6.4 for Budgeted Remap details.
"""

# Standard
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import time

# First Party
from lmcache.logging import init_logger
from lmcache.v1.lap.region_model import (
    BlockMetadata,
    CacheRegion,
    RegionManager,
)
from lmcache.v1.lap.placement import (
    PlacementDecision,
    PlacementPolicy,
)

logger = init_logger(__name__)


@dataclass
class RemapBudget:
    """
    Budget constraints for remap operations.
    
    Attributes:
        max_bytes_per_cycle: Maximum bytes to move per cycle
        max_blocks_per_cycle: Maximum blocks to move per cycle
        max_ms_per_cycle: Maximum time per cycle (milliseconds)
        min_idle_time_ms: Minimum idle time before remap can run
        max_cpu_percent: Maximum CPU usage during remap
    """
    max_bytes_per_cycle: int = 100 * 1024 * 1024  # 100 MB
    max_blocks_per_cycle: int = 100
    max_ms_per_cycle: float = 100.0  # 100ms
    min_idle_time_ms: float = 50.0   # 50ms idle required
    max_cpu_percent: float = 20.0    # 20% CPU limit
    
    def is_within_budget(
        self,
        bytes_moved: int,
        blocks_moved: int,
        elapsed_ms: float,
    ) -> bool:
        """Check if current operation is within budget."""
        if bytes_moved >= self.max_bytes_per_cycle:
            return False
        if blocks_moved >= self.max_blocks_per_cycle:
            return False
        if elapsed_ms >= self.max_ms_per_cycle:
            return False
        return True


@dataclass
class RemapOperation:
    """
    A single remap operation.
    
    Attributes:
        block_id: The block to remap
        from_region: Source region
        to_region: Target region
        block_bytes: Size of the block
        reason: Reason for remap
    """
    block_id: int
    from_region: CacheRegion
    to_region: CacheRegion
    block_bytes: int = 0
    reason: str = ""
    
    def is_promotion(self) -> bool:
        """Check if this is a promotion (to higher priority region)."""
        return self.to_region.eviction_priority() < self.from_region.eviction_priority()
    
    def is_demotion(self) -> bool:
        """Check if this is a demotion (to lower priority region)."""
        return self.to_region.eviction_priority() > self.from_region.eviction_priority()


@dataclass
class RemapResult:
    """
    Result of a remap operation cycle.
    
    Attributes:
        operations: List of operations performed
        blocks_moved: Number of blocks moved
        bytes_moved: Total bytes moved
        promotions: Number of promotions
        demotions: Number of demotions
        latency_ms: Time taken
        budget_exhausted: Whether budget was exhausted
        errors: Any errors encountered
    """
    operations: List[RemapOperation] = field(default_factory=list)
    blocks_moved: int = 0
    bytes_moved: int = 0
    promotions: int = 0
    demotions: int = 0
    latency_ms: float = 0.0
    budget_exhausted: bool = False
    errors: List[str] = field(default_factory=list)
    
    def add_operation(self, op: RemapOperation) -> None:
        """Add an operation to the result."""
        self.operations.append(op)
        self.blocks_moved += 1
        self.bytes_moved += op.block_bytes
        if op.is_promotion():
            self.promotions += 1
        elif op.is_demotion():
            self.demotions += 1


class RemapPlanner:
    """
    Plans and executes budgeted remap operations.
    
    Remap is a background operation that reorganizes KV cache:
    1. Promote high-value blocks to Sink/Local
    2. Demote low-value blocks to Cold
    3. Strictly respect budget constraints
    
    Only runs during low-load windows to avoid impacting main path.
    """
    
    def __init__(
        self,
        region_manager: RegionManager,
        placement_policy: PlacementPolicy,
        budget: Optional[RemapBudget] = None,
        enable_promotion: bool = True,
        enable_demotion: bool = True,
    ):
        """
        Initialize the remap planner.
        
        Args:
            region_manager: The region manager
            placement_policy: Placement policy for decisions
            budget: Budget constraints (uses default if None)
            enable_promotion: Whether to enable promotions
            enable_demotion: Whether to enable demotions
        """
        self.region_manager = region_manager
        self.placement_policy = placement_policy
        self.budget = budget or RemapBudget()
        self.enable_promotion = enable_promotion
        self.enable_demotion = enable_demotion
        
        # Metrics
        self._total_remap_cycles = 0
        self._total_blocks_remapped = 0
        self._total_bytes_remapped = 0
        self._total_promotions = 0
        self._total_demotions = 0
        self._last_remap_time: Optional[float] = None
    
    def plan_remap_cycle(
        self,
    ) -> List[RemapOperation]:
        """
        Plan a remap cycle.
        
        Scans blocks and identifies candidates for promotion/demotion.
        
        Returns:
            List[RemapOperation]: Planned operations (within budget)
        """
        operations = []
        planned_bytes = 0
        planned_blocks = 0
        
        # Get placement recommendations
        recommendations = self.placement_policy.get_placement_recommendations()
        
        for block_id, (decision, target_region, score) in recommendations.items():
            # Check budget
            if planned_blocks >= self.budget.max_blocks_per_cycle:
                break
            if planned_bytes >= self.budget.max_bytes_per_cycle:
                break
            
            # Get current region
            metadata = self.region_manager.get_metadata(block_id)
            if metadata is None:
                continue
            
            current_region = metadata.region
            
            # Only consider promotions and demotions
            if decision == PlacementDecision.PROMOTE and self.enable_promotion:
                operations.append(RemapOperation(
                    block_id=block_id,
                    from_region=current_region,
                    to_region=target_region,
                    block_bytes=metadata.block_bytes,
                    reason=f"promotion:score={score:.2f}",
                ))
                planned_blocks += 1
                planned_bytes += metadata.block_bytes
            
            elif decision == PlacementDecision.DEMOTE and self.enable_demotion:
                operations.append(RemapOperation(
                    block_id=block_id,
                    from_region=current_region,
                    to_region=target_region,
                    block_bytes=metadata.block_bytes,
                    reason=f"demotion:score={score:.2f}",
                ))
                planned_blocks += 1
                planned_bytes += metadata.block_bytes
        
        return operations
    
    def execute_remap_cycle(
        self,
        operations: Optional[List[RemapOperation]] = None,
    ) -> RemapResult:
        """
        Execute a remap cycle.
        
        Args:
            operations: Operations to execute (plans if None)
            
        Returns:
            RemapResult: Result of the remap cycle
        """
        start_time = time.perf_counter()
        result = RemapResult()
        
        # Plan if not provided
        if operations is None:
            operations = self.plan_remap_cycle()
        
        for op in operations:
            # Check budget
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            if not self.budget.is_within_budget(
                result.bytes_moved + op.block_bytes,
                result.blocks_moved + 1,
                elapsed_ms,
            ):
                result.budget_exhausted = True
                break
            
            # Execute the move
            success = self.region_manager.move_block(
                op.block_id, op.to_region
            )
            
            if success:
                result.add_operation(op)
            else:
                result.errors.append(f"Failed to move block {op.block_id}")
        
        result.latency_ms = (time.perf_counter() - start_time) * 1000
        
        # Update metrics
        self._total_remap_cycles += 1
        self._total_blocks_remapped += result.blocks_moved
        self._total_bytes_remapped += result.bytes_moved
        self._total_promotions += result.promotions
        self._total_demotions += result.demotions
        self._last_remap_time = time.time()
        
        if result.operations:
            logger.debug(
                f"Remap cycle: {result.blocks_moved} blocks "
                f"({result.promotions} up, {result.demotions} down) "
                f"in {result.latency_ms:.2f}ms"
            )
        
        return result
    
    def should_run_remap(
        self,
        current_load: float = 0.0,
        idle_time_ms: float = 0.0,
    ) -> bool:
        """
        Check if remap should run.
        
        Args:
            current_load: Current system load (0-1)
            idle_time_ms: Time since last request (ms)
            
        Returns:
            bool: True if remap should run
        """
        # Check idle time
        if idle_time_ms < self.budget.min_idle_time_ms:
            return False
        
        # Check load
        if current_load > 0.5:  # Skip if load > 50%
            return False
        
        return True
    
    def run_if_idle(
        self,
        current_load: float = 0.0,
        idle_time_ms: float = 0.0,
    ) -> Optional[RemapResult]:
        """
        Run remap if conditions are met.
        
        Args:
            current_load: Current system load
            idle_time_ms: Time since last request
            
        Returns:
            Optional[RemapResult]: Result if remap ran, None otherwise
        """
        if not self.should_run_remap(current_load, idle_time_ms):
            return None
        
        return self.execute_remap_cycle()
    
    def get_remap_stats(self) -> Dict[str, Any]:
        """Get remap statistics."""
        return {
            "total_remap_cycles": self._total_remap_cycles,
            "total_blocks_remapped": self._total_blocks_remapped,
            "total_bytes_remapped": self._total_bytes_remapped,
            "total_promotions": self._total_promotions,
            "total_demotions": self._total_demotions,
            "last_remap_time": self._last_remap_time,
        }


class BackgroundRemapScheduler:
    """
    Background scheduler for remap operations.
    
    This class manages periodic remap scheduling:
    1. Check load conditions
    2. Schedule remap during idle windows
    3. Track and report metrics
    """
    
    def __init__(
        self,
        remap_planner: RemapPlanner,
        check_interval_seconds: float = 5.0,
        min_interval_between_remaps: float = 30.0,
    ):
        """
        Initialize the background scheduler.
        
        Args:
            remap_planner: The remap planner
            check_interval_seconds: Interval between checks
            min_interval_between_remaps: Minimum time between remaps
        """
        self.remap_planner = remap_planner
        self.check_interval_seconds = check_interval_seconds
        self.min_interval_between_remaps = min_interval_between_remaps
        
        # State
        self._last_check_time: Optional[float] = None
        self._last_request_time: float = time.time()
        self._is_running = False
    
    def on_request_start(self) -> None:
        """Called when a new request starts."""
        self._last_request_time = time.time()
    
    def on_request_end(self) -> None:
        """Called when a request ends."""
        pass  # Just update last_request_time via on_request_start
    
    def tick(self) -> Optional[RemapResult]:
        """
        Periodic tick to check for remap opportunity.
        
        Should be called periodically (e.g., every check_interval_seconds).
        
        Returns:
            Optional[RemapResult]: Result if remap ran, None otherwise
        """
        current_time = time.time()
        
        # Check interval
        if (self._last_check_time is not None and
            current_time - self._last_check_time < self.check_interval_seconds):
            return None
        
        self._last_check_time = current_time
        
        # Check time since last request
        idle_time_ms = (current_time - self._last_request_time) * 1000
        
        # Run remap if conditions met
        return self.remap_planner.run_if_idle(
            current_load=0.0,  # Would need actual load metric
            idle_time_ms=idle_time_ms,
        )
    
    def start(self) -> None:
        """Start the scheduler."""
        self._is_running = True
        logger.info("Background remap scheduler started")
    
    def stop(self) -> None:
        """Stop the scheduler."""
        self._is_running = False
        logger.info("Background remap scheduler stopped")
