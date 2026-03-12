import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
from typing import List, Callable
from dataclasses import dataclass, field

from .format import format_cycle
from .logger import logger

# IMPORTANT: Check that this matches the name of your memory model file!
from .memory import Memory 

@dataclass
class kernel:
    kernel_id: int
    threads: int
    priority: int
    program: List[int] = field(default_factory=list)
    data: List[int] = field(default_factory=list)
    verify_func: Callable = None

async def setup(dut, kernel_configs, addr_bits):
    
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.device_control_write_enable.value = 0
    dut.device_control_data.value = 0

    # Pulse the reset line
    dut.reset.value = 1
    await RisingEdge(dut.clk)
    dut.reset.value = 0
    await RisingEdge(dut.clk)

    program_memory = Memory(dut, addr_bits=addr_bits, data_bits = 16, channels = 1, name = "program")
    data_memory = Memory(dut, addr_bits=addr_bits, data_bits = 8, channels = 4, name = "data")

    # Push every kernel into the hardware's Priority Queue
    for k in kernel_configs:
        # Pack the 24-bit struct: [8-bit ID] [8-bit Thread Count] [8-bit Priority]
            config_val = (k.kernel_id << 16) | (k.threads << 8) | k.priority
            
            dut.device_control_data.value = config_val
            dut.device_control_write_enable.value = 1
            await RisingEdge(dut.clk)
            while dut.device_control_write_valid.value != 1:
                await RisingEdge(dut.clk)

        
    # Drop the write enable once all kernels are loaded
    dut.device_control_write_enable.value = 0
    await RisingEdge(dut.clk)

    return program_memory, data_memory


class GPUHost:
    def __init__(self, page_addr_bits=8):
        self.kernels = []
        self.page_addr_bits = page_addr_bits
        self.kernel_page_map = {} 
        self.page_kernel_map = {}      # Tracks which kernel currently sits in a specific page
        self.verified_kernels = set()  # Tracks kernels already veified to avoid double-checking

    def add_kernel(self, threads, priority, program, data, verify_func):
        k_id = len(self.kernels)
        k = kernel(kernel_id=k_id, threads=threads, priority=priority, 
                   program=program, data=data, verify_func=verify_func)
        self.kernels.append(k)
        return k_id

    async def run_simulation(self, dut, program_memory, data_memory, timeout_cycles=10000):
        print('Starting Simulation Loop...')
        cycles = 0
        dut.host_mem_done.value = 0

        while dut.done.value != 1:
            data_memory.run()
            program_memory.run()

            if dut.host_mem_req.value == 1:
                k_id = int(dut.req_kernel_id.value)
                k_page = int(dut.req_mem_page.value)
                
                # Check if this memory page is already occupied by a different, unverified kernel
                if k_page in self.page_kernel_map:
                    old_k_id = self.page_kernel_map[k_page]
                    if old_k_id != k_id and old_k_id not in self.verified_kernels:
                        logger.info(f"Evicting Kernel {old_k_id} from Page {k_page}. Verifying data before overwrite...")
                        
                        old_kernel = self.kernels[old_k_id]
                        old_page_offset = k_page * (2 ** self.page_addr_bits)
                        
                        # Grade the old kernel before wiping its memory
                        old_kernel.verify_func(old_kernel.data, data_memory.memory, old_page_offset)
                        print(f"Kernel {old_k_id} Passed Verification (Evicted from Page {k_page})!")
                        
                        # Mark it as verified
                        self.verified_kernels.add(old_k_id)

                
                self.kernel_page_map[k_id] = k_page        # Save the page assignment so the verify function knows where to look
                self.page_kernel_map[k_page] = k_id        # Update the new occupant of this page
                
                print(f"Hardware requested Kernel {k_id} into Page {k_page}. Loading...")
                target_kernel = self.kernels[k_id]
                page_offset = k_page * (2 ** self.page_addr_bits)
                
                for offset, instr in enumerate(target_kernel.program):
                    program_memory.write(page_offset + offset, instr)
                    
                for offset, val in enumerate(target_kernel.data):
                    data_memory.write(page_offset + offset, val)

                # confirm host loaded memory to gpu
                dut.host_mem_done.value = 1
                await RisingEdge(dut.clk)
                dut.host_mem_done.value = 0 
            else:
                await cocotb.triggers.ReadOnly()
                format_cycle(dut, cycles)
                await RisingEdge(dut.clk)
            
            cycles += 1
            if cycles > timeout_cycles:
                logger.error("TIMEOUT: Hardware deadlocked. Saving VCD and exiting.")
                return False 
            
        logger.info(f"Completed in {cycles} cycles")
        return True 

    def verify_all(self, data_memory):
        print("--- Verifying remaining modules ---")
        for k in self.kernels:
            if k.kernel_id not in self.kernel_page_map:
                logger.info(f"Kernel {k.kernel_id} was never requested by hardware!")
                continue
            
            # Only verify if it wasn't already verfied by eviction logic
            if k.kernel_id not in self.verified_kernels:
                k_page = self.kernel_page_map[k.kernel_id]
                page_offset = k_page * (2 ** self.page_addr_bits)
                
                k.verify_func(k.data, data_memory.memory, page_offset)
                print(f"Kernel {k.kernel_id} Passed Verification!")
                self.verified_kernels.add(k.kernel_id)