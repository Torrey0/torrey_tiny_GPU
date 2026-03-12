import cocotb
from .helpers.setup import setup, GPUHost

def verify_matadd(original_data, gpu_memory, page_offset):
    # calculates the exact same math the GPU was supposed to do
    expected_results = [a + b for a, b in zip(original_data[0:8], original_data[8:16])]
    
    for i, expected in enumerate(expected_results):
        result = gpu_memory[page_offset + 16 + i]
        assert result == expected, f"Result mismatch at index {i}: expected {expected}, got {result}"

@cocotb.test()
async def test_matadd(dut):
    TOTAL_BUS_ADDR_BITS = 9
    
    program = [
        0b0101000011011110, # MUL R0, %blockIdx, %blockDim
        0b0011000000001111, # ADD R0, R0, %threadIdx
        0b1001000100000000, # CONST R1, #0
        0b1001001000001000, # CONST R2, #8
        0b1001001100010000, # CONST R3, #16
        0b0011010000010000, # ADD R4, R1, R0
        0b0111010001000000, # LDR R4, R4
        0b0011010100100000, # ADD R5, R2, R0
        0b0111010101010000, # LDR R5, R5
        0b0011011001000101, # ADD R6, R4, R5
        0b0011011100110000, # ADD R7, R3, R0
        0b1000000001110110, # STR R7, R6
        0b1111000000000000, # RET
    ]
    data = [
        0, 1, 2, 3, 4, 5, 6, 7, 
        0, 1, 2, 3, 4, 5, 6, 7  
    ]

    # Initialize our new driver
    host = GPUHost(page_addr_bits=8)
    
    # Append as many kernels as you want here!
    host.add_kernel(
        threads=8, 
        priority=3, 
        program=program, 
        data=data, 
        verify_func=verify_matadd # Pass the python model directly
    )

    program_memory, data_memory = await setup(
        dut=dut,
        kernel_configs=host.kernels,
        addr_bits=TOTAL_BUS_ADDR_BITS
    )

    # Let the Host take the wheel
    success = await host.run_simulation(dut, program_memory, data_memory)
    
    # Automatically loop through and verify every kernel that executed
    if success:
        host.verify_all(data_memory)