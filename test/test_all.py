import cocotb
from .helpers.setup import setup, GPUHost

def verify_matadd(original_data, gpu_memory, page_offset, threads=8):
    expected_results = [a + b for a, b in zip(original_data[0:8], original_data[8:16])]
    for i in range(threads):
        result = gpu_memory[page_offset + 16 + i]
        assert result == expected_results[i], f"MatAdd Mismatch at index {i}: expected {expected_results[i]}, got {result}"

def verify_matmul(original_data, gpu_memory, page_offset, threads=4):
    matrix_a = [original_data[0:2], original_data[2:4]]
    matrix_b = [original_data[4:6], original_data[6:8]]
    expected_results = [
        matrix_a[0][0] * matrix_b[0][0] + matrix_a[0][1] * matrix_b[1][0],  # C[0,0]
        matrix_a[0][0] * matrix_b[0][1] + matrix_a[0][1] * matrix_b[1][1],  # C[0,1]
        matrix_a[1][0] * matrix_b[0][0] + matrix_a[1][1] * matrix_b[1][0],  # C[1,0]
        matrix_a[1][0] * matrix_b[0][1] + matrix_a[1][1] * matrix_b[1][1],  # C[1,1]
    ]
    for i in range(threads):
        result = gpu_memory[page_offset + 8 + i]
        assert result == expected_results[i], f"MatMul Mismatch at index {i}: expected {expected_results[i]}, got {result}"

def verify_divergent_matadd(original_data, gpu_memory, page_offset, threads=8):
    for i in range(threads):
        a = original_data[i]
        b = original_data[8 + i]
        expected = (a + b) if i % 2 != 0 else a
        result = gpu_memory[page_offset + 16 + i]
        assert result == expected, f"Div MatAdd Mismatch at index {i}: expected {expected}, got {result}"

def verify_divergent_matmul(original_data, gpu_memory, page_offset, threads=4):
    matrix_a = [original_data[0:2], original_data[2:4]]
    matrix_b = [original_data[4:6], original_data[6:8]]
    for i in range(threads):
        if i % 2 != 0:
            row, col = i // 2, i % 2
            expected = matrix_a[row][0] * matrix_b[0][col] + matrix_a[row][1] * matrix_b[1][col]
        else:
            expected = 0 # Even threads skip multiplication
            
        result = gpu_memory[page_offset + 8 + i]
        assert result == expected, f"Div MatMul Mismatch at index {i}: expected {expected}, got {result}"

def verify_nested_loop_divergence(original_data, gpu_memory, page_offset, threads=7):
    for i in range(threads):
        expected = 0 
        k = i
        if i < 4:
            val = 10
            while val != expected:
                if k % 2 == 0:
                    expected = 10
                    if k == 0:
                        expected = 5
                else:
                    expected = 20
                k += 1
        else:
            expected = 30
            
        result = gpu_memory[page_offset + 16 + i]
        assert result == expected, f"Loop Div Mismatch at index {i}: expected {expected}, got {result}"

@cocotb.test()
async def test_all(dut):
    TOTAL_BUS_ADDR_BITS = 9
    
    # --- Assembly Programs ---
    matadd_program = [
        0b0101000011011110, # 0: MUL R0, %blockIdx, %blockDim
        0b0011000000001111, # 1: ADD R0, R0, %threadIdx
        0b1001000100000000, # 2: CONST R1, #0
        0b1001001000001000, # 3: CONST R2, #8
        0b1001001100010000, # 4: CONST R3, #16
        0b0011010000010000, # 5: ADD R4, R1, R0
        0b0111010001000000, # 6: LDR R4, R4
        0b0011010100100000, # 7: ADD R5, R2, R0
        0b0111010101010000, # 8: LDR R5, R5
        0b0011011001000101, # 9: ADD R6, R4, R5
        0b0011011100110000, # 10: ADD R7, R3, R0
        0b1000000001110110, # 11: STR R7, R6
        0b1111000000000000, # 12: RET
    ]
    
    matmul_program = [
        0b0101000011011110, # 0: MUL R0, %blockIdx, %blockDim
        0b0011000000001111, # 1: ADD R0, R0, %threadIdx 
        0b1001000100000001, # 2: CONST R1, #1           
        0b1001001000000010, # 3: CONST R2, #2           
        0b1001001100000000, # 4: CONST R3, #0           
        0b1001010000000100, # 5: CONST R4, #4           
        0b1001010100001000, # 6: CONST R5, #8           
        0b0110011000000010, # 7: DIV R6, R0, R2         
        0b0101011101100010, # 8: MUL R7, R6, R2
        0b0100011100000111, # 9: SUB R7, R0, R7         
        0b1001100000000000, # 10: CONST R8, #0          
        0b1001100100000000, # 11: CONST R9, #0          
        0b0101101001100010, # 12: MUL R10, R6, R2
        0b0011101010101001, # 13: ADD R10, R10, R9
        0b0011101010100011, # 14: ADD R10, R10, R3      
        0b0111101010100000, # 15: LDR R10, R10          
        0b0101101110010010, # 16: MUL R11, R9, R2
        0b0011101110110111, # 17: ADD R11, R11, R7
        0b0011101110110100, # 18: ADD R11, R11, R4      
        0b0111101110110000, # 19: LDR R11, R11          
        0b0101110010101011, # 20: MUL R12, R10, R11
        0b0011100010001100, # 21: ADD R8, R8, R12       
        0b0011100110010001, # 22: ADD R9, R9, R1        
        0b0010000010010010, # 23: CMP R9, R2
        0b0001100000001100, # 24: BRn 12                
        0b0011100101010000, # 25: ADD R9, R5, R0        
        0b1000000010011000, # 26: STR R9, R8            
        0b1111000000000000  # 27: RET                   
    ]

    div_matadd_program = [
        0b0101000011011110, # 0:  MUL R0, %blockIdx, %blockDim
        0b0011000000001111, # 1:  ADD R0, R0, %threadIdx
        0b1001000100000000, # 2:  CONST R1, #0
        0b1001001000001000, # 3:  CONST R2, #8
        0b1001001100010000, # 4:  CONST R3, #16
        0b0011010000010000, # 5:  ADD R4, R1, R0
        0b0111010001000000, # 6:  LDR R4, R4
        0b1001100000000010, # 7:  CONST R8, #2
        0b0110100100001000, # 8:  DIV R9, R0, R8
        0b0101101010011000, # 9:  MUL R10, R9, R8
        0b0010000000001010, # 10: CMP R0, R10
        0b0001010000010000, # 11: BRz 16            ; Skip matadd if even thread
        0b0011010100100000, # 12: ADD R5, R2, R0
        0b0111010101010000, # 13: LDR R5, R5
        0b0011011001000101, # 14: ADD R6, R4, R5
        0b0001111000010001, # 15: BRnzp 17
        0b0011011001000001, # 16: ADD R6, R4, R1
        0b0011011100110000, # 17: ADD R7, R3, R0
        0b1000000001110110, # 18: STR R7, R6
        0b1111000000000000  # 19: RET
    ]

    div_matmul_program = [
        0b0101000011011110, # 0:  MUL R0, %blockIdx, %blockDim
        0b0011000000001111, # 1:  ADD R0, R0, %threadIdx 
        0b1001100000000010, # 2:  CONST R8, #2
        0b0110100100001000, # 3:  DIV R9, R0, R8
        0b0101101010011000, # 4:  MUL R10, R9, R8
        0b0010000000001010, # 5:  CMP R0, R10
        0b0001010000011110, # 6:  BRz 30               ; Skip matmul if even thread
        0b1001000100000001, # 7:  CONST R1, #1         
        0b1001001000000010, # 8:  CONST R2, #2           
        0b1001001100000000, # 9:  CONST R3, #0           
        0b1001010000000100, # 10: CONST R4, #4           
        0b0110011000000010, # 11: DIV R6, R0, R2         
        0b0101011101100010, # 12: MUL R7, R6, R2
        0b0100011100000111, # 13: SUB R7, R0, R7         
        0b1001100000000000, # 14: CONST R8, #0          
        0b1001100100000000, # 15: CONST R9, #0          
        0b0101101001100010, # 16: MUL R10, R6, R2
        0b0011101010101001, # 17: ADD R10, R10, R9
        0b0011101010100011, # 18: ADD R10, R10, R3      
        0b0111101010100000, # 19: LDR R10, R10          
        0b0101101110010010, # 20: MUL R11, R9, R2
        0b0011101110110111, # 21: ADD R11, R11, R7
        0b0011101110110100, # 22: ADD R11, R11, R4      
        0b0111101110110000, # 23: LDR R11, R11          
        0b0101110010101011, # 24: MUL R12, R10, R11
        0b0011100010001100, # 25: ADD R8, R8, R12       
        0b0011100110010001, # 26: ADD R9, R9, R1        
        0b0010000010010010, # 27: CMP R9, R2
        0b0001100000010000, # 28: BRn 16                
        0b0001111000011111, # 29: BRnzp 31
        0b1001100000000000, # 30: CONST R8, #0         ; Even thread sets C to 0
        0b1001010100001000, # 31: CONST R5, #8           
        0b0011100101010000, # 32: ADD R9, R5, R0        
        0b1000000010011000, # 33: STR R9, R8            
        0b1111000000000000  # 34: RET
    ]

    nested_loop_program = [
        # SETUP 
        0b0101000011011110, # 0:  MUL R0, %blockIdx, %blockDim
        0b0011000000001111, # 1:  ADD R0, R0, %threadIdx       ; R0 = i
        0b1001011000000000, # 2:  CONST R6, #0                 ; R6 = 0
        0b0011000100000110, # 3:  ADD R1, R0, R6               ; R1 = k (starts as i)
        0b1001001000000000, # 4:  CONST R2, #0                 ; R2 = expected = 0
        0b1001001100001010, # 5:  CONST R3, #10                ; R3 = val = 10
        0b1001010000000100, # 6:  CONST R4, #4                 ; R4 = 4
        0b1001010100000010, # 7:  CONST R5, #2                 ; R5 = 2
        0b1001100100010100, # 8:  CONST R9, #20                ; R9 = 20
        0b1001101000011110, # 9:  CONST R10, #30               ; R10 = 30
        0b1001101100010000, # 10: CONST R11, #16               ; R11 = base C
        
        # (if i < 4)
        0b0010000000000100, # 11: CMP R0, R4                   ; CMP i, 4
        0b0001011000011100, # 12: BRzp 28                      ; If i >= 4, jump to ELSE_BLOCK
        
        # Loop: 
        0b0110011100010101, # 13: DIV R7, R1, R5               ; R7 = k / 2
        0b0101011101110101, # 14: MUL R7, R7, R5               ; R7 = (k / 2) * 2
        0b0010000000010111, # 15: CMP R1, R7                   ; CMP k, (k/2)*2
        0b0001001000010110, # 16: BRp 22                       ; If k != (k/2)*2 (odd), jump to ODD_BLOCK
        
        # Even Threads (k%2 == 0)
        0b0011001000110110, # 17: ADD R2, R3, R6               ; expected = 10
        0b0010000000010110, # 18: CMP R1, R6                   ; CMP k, 0
        0b0001001000010111, # 19: BRp 23                       ; if k > 0, jump to CONTINUE_MERGE
        0b1001001000000101, # 20: CONST R2, #5                 ; expected = 5
        0b0001111000010111, # 21: BRnzp 23                     ; jump to CONTINUE_MERGE
        
        # Odd threads (k%2 == 0)
        0b0011001010010110, # 22: ADD R2, R9, R6               ; expected = 20
        
        # bottom of loop, increment of k
        0b1001011100000001, # 23: CONST R7, #1                 ; R7 = 1
        0b0011000100010111, # 24: ADD R1, R1, R7               ; k = k + 1
        0b0010000000110010, # 25: CMP R3, R2                   ; CMP val(10), expected
        0b0001101000001101, # 26: BRnp 13                      ; If val != expected, loop back to 13
        0b0001111000011101, # 27: BRnzp 29                     ; Break out of loop, jump to WRITE
        
        # else for i > 4
        0b0011001010100110, # 28: ADD R2, R10, R6              ; expected = 30
        
        # Write expected to C[thread Number]
        0b0011110010110000, # 29: ADD R12, R11, R0             ; R12 = base C + i
        0b1000000011000010, # 30: STR R12, R2                  ; mem[R12] = expected
        0b1111000000000000  # 31: RET                          ; Done
    ]

    matadd_data = [
        0, 1, 2, 3, 4, 5, 6, 7, 
        0, 1, 2, 3, 4, 5, 6, 7  
    ]
    matmul_data = [ 
        1, 2, 3, 4, # Matrix A (2 x 2)
        1, 2, 3, 4, # Matrix B (2 x 2)
    ]
    # Nested doesn't read memory, just writes to C based on thread ID, so we can pass zeros
    nested_data = [0] * 16 

    host = GPUHost(page_addr_bits=8)
    
    # Kernel 0: Standard MatAdd (8 Threads)
    host.add_kernel(threads=8, priority=2, program=matadd_program, data=matadd_data, 
                    verify_func=lambda d, m, offset: verify_matadd(d, m, offset, threads=8))
    
    # Kernel 1: Standard MatMul (4 Threads)
    host.add_kernel(threads=4, priority=0, program=matmul_program, data=matmul_data, 
                    verify_func=lambda d, m, offset: verify_matmul(d, m, offset, threads=4))
    
    # Kernel 2: Divergent MatAdd (8 Threads)
    host.add_kernel(threads=8, priority=4, program=div_matadd_program, data=matadd_data, 
                    verify_func=lambda d, m, offset: verify_divergent_matadd(d, m, offset, threads=8))
    
    # Kernel 3: Divergent MatMul (4 Threads)
    host.add_kernel(threads=4, priority=5, program=div_matmul_program, data=matmul_data, 
                    verify_func=lambda d, m, offset: verify_divergent_matmul(d, m, offset, threads=4))
    
    # Kernel 4: Nested Divergence (7 Threads - NON MOD 4)
    host.add_kernel(threads=7, priority=1, program=nested_loop_program, data=nested_data, 
                    verify_func=lambda d, m, offset: verify_nested_loop_divergence(d, m, offset, threads=7))

    # Kernel 5: Nested Divergence (6 Threads - NON MOD 4)
    host.add_kernel(threads=6, priority=3, program=nested_loop_program, data=nested_data, 
                    verify_func=lambda d, m, offset: verify_nested_loop_divergence(d, m, offset, threads=6))
                    
    # Kernel 6: Standard MatAdd (7 Threads - NON MOD 4)
    host.add_kernel(threads=7, priority=6, program=matadd_program, data=matadd_data, 
                    verify_func=lambda d, m, offset: verify_matadd(d, m, offset, threads=7))


    # Setup the hardware and memory models
    program_memory, data_memory = await setup(
        dut=dut,
        kernel_configs=host.kernels,
        addr_bits=TOTAL_BUS_ADDR_BITS
    )

    # Bumped timeout to account for the heavy looping and nested branches
    success = await host.run_simulation(dut, program_memory, data_memory, timeout_cycles=80000)
    
    if success:
        host.verify_all(data_memory)