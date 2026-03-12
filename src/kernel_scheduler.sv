`default_nettype none
`timescale 1ns/1ns
    
module kernel_scheduler import gpu_config_pkg::*; #(
    parameter int NUM_CORES = 4
)(
    input wire clk,
    input wire reset,

    input wire writeKernel,
    input kernel_config_t inputKernel,
    output logic insertValid,

    input logic [NUM_CORES-1:0] core_done,
    output logic [NUM_CORES-1:0] core_start,
    output logic [NUM_CORES-1:0] core_reset,
    output core_config_t core_config [NUM_CORES-1 : 0],

    output logic host_mem_req,
    output logic [7:0] req_kernel_id,
    output logic [MEM_PAGE_BITS:0] req_mem_page,
    input wire host_mem_done,

    output logic all_done
);

    logic readQueue, next_readQueue;
    kernel_config_t queueOut;
    logic queueEmpty, readComplete; 

    logic [BLOCKS_PER_KERNEL_BITS-1 : 0] blocks_dispatched, next_blocks_dispatched; 
    logic [BLOCKS_PER_KERNEL_BITS-1 : 0] queueOut_totalBlocks_floor;
    assign queueOut_totalBlocks_floor = (queueOut.thread_count)[THREADS_PER_KERNEL_BITS-1 -: BLOCKS_PER_KERNEL_BITS]; 

    logic [$clog2(NUM_CORES)-1:0] target_open_core, next_target_open_core;
    logic [MEM_PAGE_BITS:0] target_open_kernel, next_target_open_kernel;

    logic [NUM_KERNELS-1 : 0] open_kernel_pages, next_open_kernel_pages;

    priorityQueue p_queue (
        .clk(clk), .reset(reset), .readQueue(readQueue),
        .insertQueue(writeKernel), .inputItem(inputKernel),
        .readComplete(readComplete), .queueEmpty(queueEmpty), 
        .insertValid(insertValid), .outputItem(queueOut)
    );

    // --- The Core Ack Mask (Prevents Wakeup Race) ---
    logic [NUM_CORES-1:0] wait_for_core_ack;
    always_ff @(posedge clk) begin
        if (reset) begin
            wait_for_core_ack <= 0;
        end else begin
            for (int i = 0; i < NUM_CORES; i++) begin
                if (next_core_start[i]) begin
                    wait_for_core_ack[i] <= 1; 
                end else if (core_done[i] == 0) begin
                    wait_for_core_ack[i] <= 0; 
                end
            end
        end
    end
    
    logic [NUM_CORES-1:0] core_is_idle;
    assign core_is_idle = core_done & ~wait_for_core_ack;
    // ------------------------------------------------

    typedef enum logic [2:0] {
        IDLE = 0,
        CHECK_FOR_OPEN_KERNELS = 1,
        SELECT_KERNEL = 2,
        WAIT_FOR_HOST_PAGE = 3,
        SELECT_CORE = 4,
        RESET = 5,
        START = 6
    } k_sched_st;

    k_sched_st state, next_state;

    core_config_t next_core_config [NUM_CORES-1 : 0];
    logic [NUM_CORES-1 : 0] next_core_start, next_core_reset;
    logic next_all_done, next_host_mem_req;
    logic [7:0] next_req_kernel_id;
    logic [MEM_PAGE_BITS:0] next_req_mem_page;
    logic [3:0] minCycle, next_minCycle;

    always_ff @(posedge clk) begin
        if (reset) begin
            blocks_dispatched <= 0;
            target_open_kernel <= 0;
            target_open_core <= 0;
            state <= IDLE;
            readQueue <= 0;
            all_done <= 0;
            minCycle <= 0;
            host_mem_req <= 0;
            req_kernel_id <= 0;
            req_mem_page <= 0;
            open_kernel_pages <= '1; 

            for (int i = 0; i < NUM_CORES; i++) begin
                core_start[i] <= 0;
                core_reset[i] <= 1;
                core_config[i] <= '0;
            end
        end else begin
            blocks_dispatched <= next_blocks_dispatched;
            target_open_kernel <= next_target_open_kernel;
            target_open_core <= next_target_open_core;
            state <= next_state;
            readQueue <= next_readQueue;
            all_done <= next_all_done;
            host_mem_req <= next_host_mem_req;
            req_kernel_id <= next_req_kernel_id;
            req_mem_page <= next_req_mem_page;
            open_kernel_pages <= next_open_kernel_pages;
            minCycle <= next_minCycle;

            for (int i = 0; i < NUM_CORES; i++) begin
                core_start[i] <= next_core_start[i];
                core_reset[i] <= next_core_reset[i];
                core_config[i] <= next_core_config[i];
            end
        end
    end

    always_comb begin
        // --- DEFAULT ASSIGNMENTS (Crucial to prevent latches) ---
        next_state = state;
        next_blocks_dispatched = blocks_dispatched;
        next_target_open_kernel = target_open_kernel;
        next_target_open_core = target_open_core;
        next_readQueue = 0;       
        next_all_done = all_done;
        next_minCycle = minCycle;
        
        next_host_mem_req = host_mem_req;
        next_req_kernel_id = req_kernel_id;
        next_req_mem_page = req_mem_page;
        
        next_open_kernel_pages = open_kernel_pages; 

        for (int i = 0; i < NUM_CORES; i++) begin
            next_core_start[i] = 0;               
            next_core_reset[i] = 0;               
            next_core_config[i] = core_config[i]; 
        end
        // --------------------------------------------------------

        case(state)
            IDLE: begin
                // Only move forward if we have a kernel waiting in the queue
                if (!queueEmpty) begin
                    next_state = CHECK_FOR_OPEN_KERNELS;
                    next_readQueue = 1;
                end else if ((&core_is_idle) && minCycle == 7) begin
                    next_all_done = 1;
                end
            end

            CHECK_FOR_OPEN_KERNELS: begin
                for (int kernelIter = 0; kernelIter < NUM_KERNELS; kernelIter++) begin
                    next_open_kernel_pages[kernelIter] = 1; 
                    for(int i = 0; i < NUM_CORES; i++)begin
                        if(core_is_idle[i] == 0 && (core_config[i].kernel_mem_page == kernelIter)) begin
                            next_open_kernel_pages[kernelIter] = 0;
                        end 
                    end
                end

                if(|next_open_kernel_pages) begin
                    next_state = SELECT_KERNEL;
                end else begin
                    // Block here until a core finishes and frees up a memory page!
                    next_state = CHECK_FOR_OPEN_KERNELS; 
                end             
            end  

            SELECT_KERNEL: begin
                for(int i = 0; i < NUM_KERNELS; i++) begin
                    if(open_kernel_pages[i]) begin
                        next_target_open_kernel = i;
                    end
                end
                next_state = WAIT_FOR_HOST_PAGE;
            end

            WAIT_FOR_HOST_PAGE: begin
                next_host_mem_req = 1;
                next_req_kernel_id = queueOut.kernel_id;
                next_req_mem_page = target_open_kernel;

                if (host_mem_done) begin
                    next_host_mem_req = 0; 
                    next_state = SELECT_CORE;    
                end
            end

            SELECT_CORE: begin
                next_state = SELECT_CORE; 
                for(int i = 0; i < NUM_CORES; i++) begin
                    if(core_is_idle[i]) begin
                        next_target_open_core = i;
                        next_state = RESET;
                    end
                end
            end    

            RESET: begin
                next_core_reset[target_open_core] = 1;
                next_core_config[target_open_core].kernel_mem_page = target_open_kernel;
                next_core_config[target_open_core].block_ID = blocks_dispatched;

                if(blocks_dispatched == queueOut_totalBlocks_floor ) begin
                    next_core_config[target_open_core].thread_count = queueOut.thread_count[$clog2(THREADS_PER_BLOCK):0];
                end else begin
                    next_core_config[target_open_core].thread_count = THREADS_PER_BLOCK;    
                end

                next_blocks_dispatched = blocks_dispatched + 1;
                next_state = START; 
            end
            
            START: begin
                next_core_reset[target_open_core] = 0;
                next_core_start[target_open_core] = 1;
                
                if ((blocks_dispatched << $clog2(THREADS_PER_BLOCK)) >= queueOut.thread_count) begin
                    // Kernel is finished! Pop the queue and go to IDLE
                    next_blocks_dispatched = 0;
                    next_state = IDLE;
                end else begin
                    // Kernel has more blocks! Loop back to SELECT_CORE
                    next_state = SELECT_CORE; 
                end
            end

            default: next_state = IDLE;
        endcase
        if (minCycle != 7) begin
            next_minCycle = minCycle + 1;
        end
    end
endmodule