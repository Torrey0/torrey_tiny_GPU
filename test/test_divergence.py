import cocotb
from cocotb.triggers import RisingEdge
from .helpers.setup import setup
from .helpers.memory import Memory
from .helpers.format import format_cycle
from .helpers.logger import logger
from .helpers.setup import setup, GPUHost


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
async def test_divergent_matadd(dut):
    TOTAL_BUS_ADDR_BITS = 9
    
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
    
    # Nested doesn't read memory, just writes to C based on thread ID, so we can pass zeros
    nested_data = [0] * 16 

    host = GPUHost(page_addr_bits=8)
    
    host.add_kernel(threads=7, priority=1, program=nested_loop_program, data=nested_data, 
                verify_func=lambda d, m, offset: verify_nested_loop_divergence(d, m, offset, threads=7))

    program_memory, data_memory = await setup(
        dut=dut,
        kernel_configs=host.kernels,
        addr_bits=TOTAL_BUS_ADDR_BITS
    )

    success = await host.run_simulation(dut, program_memory, data_memory)
    
    if success:
        host.verify_all(data_memory)