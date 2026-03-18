import cocotb
from .helpers.setup import setup, GPUHost

def verify_matadd(original_data, gpu_memory, page_offset):
    expected_results = [a + b for a, b in zip(original_data[0:8], original_data[8:16])]
    
    # In matadd program, baseC is 16
    for i, expected in enumerate(expected_results):
        result = gpu_memory[page_offset + 16 + i]
        assert result == expected, f"MatAdd Mismatch at index {i}: expected {expected}, got {result}"

def verify_matmul(original_data, gpu_memory, page_offset):
    matrix_a = [original_data[0:2], original_data[2:4]]
    matrix_b = [original_data[4:6], original_data[6:8]]
    
    expected_results = [
        matrix_a[0][0] * matrix_b[0][0] + matrix_a[0][1] * matrix_b[1][0],  # C[0,0]
        matrix_a[0][0] * matrix_b[0][1] + matrix_a[0][1] * matrix_b[1][1],  # C[0,1]
        matrix_a[1][0] * matrix_b[0][0] + matrix_a[1][1] * matrix_b[1][0],  # C[1,0]
        matrix_a[1][0] * matrix_b[0][1] + matrix_a[1][1] * matrix_b[1][1],  # C[1,1]
    ]
    
    # In matmul program, baseC is 8
    for i, expected in enumerate(expected_results):
        result = gpu_memory[page_offset + 8 + i]
        assert result == expected, f"MatMul Mismatch at index {i}: expected {expected}, got {result}"


# --- 2. The Testbench ---

@cocotb.test()
async def test_sched(dut):
    TOTAL_BUS_ADDR_BITS = 9 #8 bits per kernel, 2 kernels (so 1 bit for which kernel)
    
    # --- Assembly Programs ---
    matadd_program = [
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
    
    matmul_program = [
        0b0101000011011110, # MUL R0, %blockIdx, %blockDim
        0b0011000000001111, # ADD R0, R0, %threadIdx         ; i = blockIdx * blockDim + threadIdx
        0b1001000100000001, # CONST R1, #1                   ; increment
        0b1001001000000010, # CONST R2, #2                   ; N (matrix inner dimension)
        0b1001001100000000, # CONST R3, #0                   ; baseA (matrix A base address)
        0b1001010000000100, # CONST R4, #4                   ; baseB (matrix B base address)
        0b1001010100001000, # CONST R5, #8                   ; baseC (matrix C base address)
        0b0110011000000010, # DIV R6, R0, R2                 ; row = i // N
        0b0101011101100010, # MUL R7, R6, R2
        0b0100011100000111, # SUB R7, R0, R7                 ; col = i % N
        0b1001100000000000, # CONST R8, #0                   ; acc = 0
        0b1001100100000000, # CONST R9, #0                   ; k = 0
                            # LOOP:
        0b0101101001100010, #   MUL R10, R6, R2
        0b0011101010101001, #   ADD R10, R10, R9
        0b0011101010100011, #   ADD R10, R10, R3             ; addr(A[i]) = row * N + k + baseA
        0b0111101010100000, #   LDR R10, R10                 ; load A[i] from global memory
        0b0101101110010010, #   MUL R11, R9, R2
        0b0011101110110111, #   ADD R11, R11, R7
        0b0011101110110100, #   ADD R11, R11, R4             ; addr(B[i]) = k * N + col + baseB
        0b0111101110110000, #   LDR R11, R11                 ; load B[i] from global memory
        0b0101110010101011, #   MUL R12, R10, R11
        0b0011100010001100, #   ADD R8, R8, R12              ; acc = acc + A[i] * B[i]
        0b0011100110010001, #   ADD R9, R9, R1               ; increment k
        0b0010000010010010, #   CMP R9, R2
        0b0001100000001100, #   BRn LOOP                     ; loop while k < N
        0b0011100101010000, # ADD R9, R5, R0                 ; addr(C[i]) = baseC + i 
        0b1000000010011000, # STR R9, R8                     ; store C[i] in global memory
        0b1111000000000000  # RET                            ; end of kernel
    ]

    # --- Data Arrays ---
    matadd_data = [
        0, 1, 2, 3, 4, 5, 6, 7, 
        0, 1, 2, 3, 4, 5, 6, 7  
    ]

    matmul_data = [ 
        1, 2, 3, 4, # Matrix A (2 x 2)
        1, 2, 3, 4, # Matrix B (2 x 2)
    ]

    host = GPUHost(page_addr_bits=8)
    
    # Append the 5 kernels in a mixed order with varying priorities.
    # lower number priority is prioritized, so might expect: kernel 2 -> 4 -> 0 -> 3 ->1
    # However, the GPU gets kernel 0 first, and immediately schedules it, so we actually have: 0 -> 3 -> 2 -> 4 -> 1,
    # Which is totally valid
    
    # Kernel 0: Addition (Medium Priority)
    host.add_kernel(threads=8, priority=2, program=matadd_program, data=matadd_data, verify_func=verify_matadd)
    
    # Kernel 1: Multiplication (lowest Priority)
    host.add_kernel(threads=4, priority=0, program=matmul_program, data=matmul_data, verify_func=verify_matmul)
    
    # Kernel 2: Addition (high Priority)
    host.add_kernel(threads=8, priority=4, program=matadd_program, data=matadd_data, verify_func=verify_matadd)
    
    # Kernel 3: Multiplication (Highest Priority)
    host.add_kernel(threads=4, priority=5, program=matmul_program, data=matmul_data, verify_func=verify_matmul)
    
    # Kernel 4: Multiplication (Low Priority)
    host.add_kernel(threads=4, priority=3, program=matmul_program, data=matmul_data, verify_func=verify_matmul)


    # Setup the hardware and memory models
    program_memory, data_memory = await setup(
        dut=dut,
        kernel_configs=host.kernels,
        addr_bits=TOTAL_BUS_ADDR_BITS
    )

    # Let the Host run the full scheduled workload
    success = await host.run_simulation(dut, program_memory, data_memory, timeout_cycles=30000)
    
    # grade remaining kernels
    if success:
        host.verify_all(data_memory)