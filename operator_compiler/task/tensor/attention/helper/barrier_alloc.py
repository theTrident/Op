import copy
from typing import List, Set, Dict
from dataclasses import dataclass, field
from contextlib import contextmanager
from collections import deque


@dataclass
class BarrierPool:
    """
    A pool to manage synchronization barriers for kernels.
    Implements a rotating allocation strategy where recently used barriers
    are moved to the end of the queue.
    """
    total_inner_barrier: int
    total_inter_barrier: int
    barriers_used: Set[int] = field(default_factory=set)
    inter_barriers_used: Set[int] = field(default_factory=set)
    barriers_mapping: Dict[str, List[int]] = field(default_factory=dict)
    inter_barriers_mapping: Dict[str, List[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Initialize barrier queues and validate input"""
        if self.total_inner_barrier <= 0:
            raise ValueError("inner barriers must be positive")
        if self.total_inter_barrier <= 0:
            raise ValueError("inter barriers must be positive")
        # Use deque for O(1) rotation
        self.barriers = deque(range(self.total_inner_barrier))
        self.inter_barriers = deque(range(self.total_inter_barrier))

    def _validate_kernel_name(self, kernel_name) -> None:
        """
        Validate kernel name
        
        Args:
            kernel_name: Name of the kernel to validate
            
        Raises:
            ValueError: If kernel name is invalid
        """
        if not kernel_name or not isinstance(kernel_name, str):
            raise ValueError("Invalid kernel name")

    @contextmanager
    def barrier_allocation(self, kernel_name, barrier_type = False):
        """
        Context manager for barrier allocation and automatic cleanup
        
        Args:
            kernel_name: Name of the kernel
            barrier_type: Type of barrier to allocate
        """
        try:
            yield
        finally:
            # Cleanup if necessary
            mapping = (self.inter_barriers_mapping if barrier_type == True else self.barriers_mapping)
            if kernel_name in mapping and not mapping[kernel_name]:
                del mapping[kernel_name]

    def _get_available_barrier(self, barrier_type = False):
        """
        Get the first available barrier index and rotate it to the end
        
        Args:
            barrier_type: Type of barrier to get (INTRA or INTER)
            
        Returns:
            Available barrier index
            
        Raises:
            ValueError: If no barrier is available
        """
        used_set = (self.inter_barriers_used if barrier_type == True else self.barriers_used)
        barrier_queue = (self.inter_barriers if barrier_type == True else self.barriers)

        # Try to find an available barrier
        queue_size = len(barrier_queue)
        for _ in range(queue_size):
            barrier = barrier_queue[0]
            # Rotate the queue
            barrier_queue.rotate(-1)

            if barrier not in used_set:
                return barrier

        raise ValueError(f"No available {barrier_type.name} barriers")

    def _release_barrier(self, barrier, barrier_type = False) -> None:
        """
        Release a barrier and move it to the end of the queue
        
        Args:
            barrier: Barrier index to release
            barrier_type: Type of barrier (INTRA or INTER)
        """
        used_set = (self.inter_barriers_used if barrier_type == True else self.barriers_used)
        barrier_queue = (self.inter_barriers if barrier_type == True else self.barriers)

        used_set.remove(barrier)

        # Move the released barrier to the end
        # Find its current position
        for i in range(len(barrier_queue)):
            if barrier_queue[i] == barrier:
                # Rotate to put this barrier at the end
                barrier_queue.rotate(-i - 1)
                break

    def set_barriers(self, kernel_name: str, times = 1, barrier_type = False) -> None:
        """Generate barriers for a kernel with rotation strategy"""
        self._validate_kernel_name(kernel_name)
        if times <= 0:
            raise ValueError("Number of barriers must be positive")

        used_set = (self.inter_barriers_used if barrier_type == True else self.barriers_used)
        mapping = (self.inter_barriers_mapping if barrier_type == True else self.barriers_mapping)

        if barrier_type == True:
            if self.total_inter_barrier - len(used_set) < times:
                raise ValueError(f"Not enough {barrier_type.name} barriers available")
        else:
            if self.total_inner_barrier - len(used_set) < times:
                raise ValueError(f"Not enough {barrier_type.name} barriers available")

        with self.barrier_allocation(kernel_name, barrier_type):
            barriers = []
            for _ in range(times):
                barrier = self._get_available_barrier(barrier_type)
                barriers.append(barrier)
                used_set.add(barrier)

            mapping[kernel_name] = barriers

        return barriers

    def wait_barriers(self, kernel_names: List[str], barrier_type = False) -> List[int]:
        """Get and release barriers with rotation strategy"""
        used_set = (self.inter_barriers_used if barrier_type == True else self.barriers_used)
        mapping = (self.inter_barriers_mapping if barrier_type == True else self.barriers_mapping)

        result = []
        for kernel in kernel_names:
            if not mapping.get(kernel):
                if barrier_type:
                    raise KeyError(f"No Inter barriers found for kernel: {kernel}")
                else:
                    raise KeyError(f"No barriers found for kernel: {kernel}")

            barrier = mapping[kernel].pop(0)
            self._release_barrier(barrier, barrier_type)
            result.append(barrier)

        return result

    def reset(self) -> None:
        """Reset the barrier pool to initial state"""
        self.barriers_used.clear()
        self.inter_barriers_used.clear()
        self.barriers_mapping.clear()
        self.inter_barriers_mapping.clear()
        # Reset the queues to original order
        self.barriers = deque(range(self.total_inner_barrier))
        self.inter_barriers = deque(range(self.total_inter_barrier))

    def save_context(self):
        """
        Save the current barrier state before entering a branch.
        """
        self.saved_state = {
            'barriers_used': copy.deepcopy(self.barriers_used),
            'inter_barriers_used': copy.deepcopy(self.inter_barriers_used),
            'barriers_mapping': copy.deepcopy(self.barriers_mapping),
            'inter_barriers_mapping': self.inter_barriers_mapping,
            'barriers': copy.deepcopy(self.barriers),
            'inter_barriers': copy.deepcopy(self.inter_barriers),
        }
        return self

    def exit_context(self):
        """
        Restore the saved barrier state when exiting the branch.
        """
        self.barriers_used = self.saved_state['barriers_used']
        self.inter_barriers_used = self.saved_state['inter_barriers_used']
        self.barriers_mapping = self.saved_state['barriers_mapping']
        self.inter_barriers_mapping = self.saved_state['inter_barriers_mapping']
        self.barriers = self.saved_state['barriers']
        self.inter_barriers = self.saved_state['inter_barriers']


class BarrierManager:

    def __init__(self, total_barrier=14):
        # At initialization, all sbarriers are empty, and wbarriers are empty
        self.sbarrier_used = set()  # Track assigned sbarriers
        self.inter_sbarrier_used = set()
        self.sbarriers = []  # Store assigned sbarriers
        self.inter_sbarriers = []
        self.wbarriers = []  # Store assigned wbarriers
        self.inter_wbarriers = []
        self.next_sbarrier = 0  # Track the next sbarrier to allocate
        self.next_inter_sbarrier = 0
        self.total_barrier = total_barrier
        self.tmp_barriers = [total_barrier + i for i in range(14 - total_barrier)]
        self.saved_barrier = []

    def gen_tmp_barrier(self, times):
        assert times < len(self.tmp_barriers), "not enought barriers"
        res = []
        if times < 0:
            return [self.tmp_barriers[times]]
        else:
            for time in range(times):
                cur_sbarrier = self.tmp_barriers[time]
                res.append(cur_sbarrier)
        return res

    def gen_sb(self, times=1, sb_index=-1):
        if times == -1:
            return []
        if sb_index != -1:
            return sb_index
        """
        Get one or more sbarriers, ensuring no duplicates. The range is 0 to 13.
        Allocation is based on the next available sbarrier, prioritizing higher numbers.
        """
        sbarriers = []
        for _ in range(times):
            # Find the next available sbarrier in sequence, ensuring it doesn't reuse lower numbers
            while self.next_sbarrier < self.total_barrier and self.next_sbarrier in self.sbarrier_used:
                self.next_sbarrier = (self.next_sbarrier + 1) % self.total_barrier  # Skip to the next available sbarrier

            if self.next_sbarrier < self.total_barrier:
                self.sbarrier_used.add(self.next_sbarrier)
                self.sbarriers.append(self.next_sbarrier)
                sbarriers.append(self.next_sbarrier)
                self.next_sbarrier = (self.next_sbarrier + 1) % self.total_barrier  # Move to the next sbarrier after allocation
            else:
                raise ValueError("No more sbarriers available for allocation")

        return sbarriers

    def gen_inter_sb(self, times=1):
        """
        Get one or more sbarriers, ensuring no duplicates. The range is 0 to 13.
        Allocation is based on the next available sbarrier, prioritizing higher numbers.
        """
        sbarriers = []
        for _ in range(times):
            # Find the next available sbarrier in sequence, ensuring it doesn't reuse lower numbers
            while self.next_inter_sbarrier < self.total_barrier and self.next_inter_sbarrier in self.inter_sbarrier_used:
                self.next_inter_sbarrier = (self.next_inter_sbarrier + 1) % self.total_barrier  # Skip to the next available sbarrier

            if self.next_inter_sbarrier < self.total_barrier:
                self.inter_sbarrier_used.add(self.next_inter_sbarrier)
                self.inter_sbarriers.append(self.next_inter_sbarrier)
                sbarriers.append(self.next_inter_sbarrier)
                self.next_inter_sbarrier = (self.next_inter_sbarrier + 1) % self.total_barrier  # Move to the next sbarrier after allocation
            else:
                raise ValueError("No more inter sbarriers available for allocation")

        return sbarriers

    def gen_wb(self, sbarrier_idx=None, times=1, handle_idxs=None):
        """
        Get wbarrier:
        - If sbarrier_idx is not specified, return the earliest `times` sbarriers in order.
        - If a negative sbarrier_idx is specified, return the corresponding sbarrier from the end.
        """
        if sbarrier_idx == None and times == -1:
            return []

        if handle_idxs != None:
            return handle_idxs

        if not self.sbarriers:
            raise ValueError("No sbarrier has been assigned yet")

        wbarriers = []
        if sbarrier_idx is None:
            # Return the earliest `times` sbarriers and remove them
            if times > len(self.sbarriers):
                raise ValueError(f"Only {len(self.sbarriers)} sbarriers available")
            for _ in range(times):
                wbarriers.append(self.sbarriers.pop(0))  # Remove and return the earliest sbarrier
        else:
            # Return and remove the sbarrier corresponding to the negative index
            wbarriers.append(self.sbarriers.pop(sbarrier_idx))

        # After wbarrier is used, free up the corresponding sbarrier for reuse
        for wb in wbarriers:
            self.sbarrier_used.discard(wb)  # Allow reuse of the sbarrier

        self.wbarriers.extend(wbarriers)
        return wbarriers

    def gen_inter_wb(self, sbarrier_idx=None, times=1):
        """
        Get wbarrier:
        - If sbarrier_idx is not specified, return the earliest `times` sbarriers in order.
        - If a negative sbarrier_idx is specified, return the corresponding sbarrier from the end.
        """
        if sbarrier_idx == None and times == -1:
            return []

        if not self.inter_sbarriers:
            raise ValueError("No sbarrier has been assigned yet")

        wbarriers = []
        if sbarrier_idx is None:
            # Return the earliest `times` sbarriers and remove them
            if times > len(self.inter_sbarriers):
                raise ValueError(f"Only {len(self.inter_sbarriers)} sbarriers available")
            for _ in range(times):
                wbarriers.append(self.inter_sbarriers.pop(0))  # Remove and return the earliest sbarrier
        else:
            # Return and remove the sbarrier corresponding to the negative index
            wbarriers.append(self.inter_sbarriers.pop(sbarrier_idx))

        # After wbarrier is used, free up the corresponding sbarrier for reuse
        for wb in wbarriers:
            self.inter_sbarrier_used.discard(wb)  # Allow reuse of the sbarrier

        self.inter_wbarriers.extend(wbarriers)
        return wbarriers

    def save_context(self):
        """
        Save the current barrier state before entering a branch.
        """
        self.saved_state = {
            'sbarrier_used': copy.deepcopy(self.sbarrier_used),
            'sbarriers': copy.deepcopy(self.sbarriers),
            'wbarriers': copy.deepcopy(self.wbarriers),
            'next_sbarrier': self.next_sbarrier,
            'inter_sbarrier_used': copy.deepcopy(self.inter_sbarrier_used),
            'inter_sbarriers': copy.deepcopy(self.inter_sbarriers),
            'inter_wbarriers': copy.deepcopy(self.inter_wbarriers),
            'next_inter_sbarrier': self.next_inter_sbarrier,
        }
        return self

    def exit_context(self):
        """
        Restore the saved barrier state when exiting the branch.
        """
        if self.saved_state is not None:
            self.sbarrier_used = self.saved_state['sbarrier_used']
            self.sbarriers = self.saved_state['sbarriers']
            self.wbarriers = self.saved_state['wbarriers']
            self.next_sbarrier = self.saved_state['next_sbarrier']
            self.inter_sbarrier_used = self.saved_state['inter_sbarrier_used']
            self.inter_sbarriers = self.saved_state['inter_sbarriers']
            self.inter_wbarriers = self.saved_state['inter_wbarriers']
            self.next_inter_sbarrier = self.saved_state['next_inter_sbarrier']
        self.saved_state = None  # Clear the saved state after restoring
