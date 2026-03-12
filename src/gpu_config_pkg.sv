// gpu_types_pkg.sv
package gpu_config_pkg;

    //config constants
    localparam NUM_KERNELS = 2;
    localparam THREADS_PER_BLOCK = 4; //must be power of 2, kernel_scheduler splices this
    localparam THREADS_PER_KERNEL_BITS = 8;
    localparam PRIORITY_BITS = 8;


    //computed config values
    localparam MEM_PAGE_BITS = $clog2(NUM_KERNELS-1);
    localparam BLOCKS_PER_KERNEL_BITS = THREADS_PER_KERNEL_BITS - $clog2(THREADS_PER_BLOCK);



    // Dispatcher internal struct. stored in priority queue
    typedef struct packed {
        logic [7:0] kernel_id; 
        logic [THREADS_PER_KERNEL_BITS-1:0] thread_count;
        logic [PRIORITY_BITS-1:0] kernel_priority;
    } kernel_config_t;

    //struct output by dispatcher, to tell cores how to execute
    typedef struct packed {
        logic [MEM_PAGE_BITS : 0] kernel_mem_page; //(what page # to go to for memory)
        logic [THREADS_PER_KERNEL_BITS-1 : 0] thread_count; //total number of threads for the kernel
        logic [BLOCKS_PER_KERNEL_BITS-1 : 0] block_ID; //blockID to run on
    } core_config_t;

endpackage