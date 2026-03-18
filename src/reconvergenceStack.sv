module reconvergenceStack import gpu_config_pkg::*; #(
    parameter PROGRAM_MEM_ADDR_BITS = 8,
    parameter THREADS_PER_BLOCK = 4 
) (
    input clk,
    input reset,
    input start,
    input update, //only update on execute phase
    input group_done, 
    input [$clog2(THREADS_PER_BLOCK):0] thread_count,

    input [PROGRAM_MEM_ADDR_BITS - 1 : 0] reset_pc,
    input [PROGRAM_MEM_ADDR_BITS - 1 : 0] next_pc [THREADS_PER_BLOCK-1 : 0], //enables automatically detecting when to branch
    output [PROGRAM_MEM_ADDR_BITS - 1 : 0] current_pc,

    output activeMaskOut [THREADS_PER_BLOCK - 1 : 0],
    output start_scheduler, //tell scheduler to start again after finishing a branch
    output logic done
);


typedef struct packed {
    logic [THREADS_PER_BLOCK - 1 : 0] activeMask; 
    logic [PROGRAM_MEM_ADDR_BITS - 1 : 0] PC;
} stackEntry;

stackEntry stack [THREADS_PER_BLOCK - 1 : 0];
stackEntry nextStack [THREADS_PER_BLOCK - 1 : 0];

logic next_restart_scheduler;
logic restart_scheduler;
logic next_done;
assign start_scheduler = start || restart_scheduler;

//entry0 of the stack is the actively running group
assign activeMaskOut = stack[0].activeMask;
assign current_pc = stack[0].PC;

always_ff @(posedge clk) begin
    if(reset) begin
        //initialize first entry
        for(int i = 0; i < THREADS_PER_BLOCK; i++) begin
            stack[0].activeMask[i] <= i < thread_count;
        end
        stack[0].PC <= reset_pc;
        done <= 1;
        //
        //0 initialize other entries
        for(int i = 1; i < THREADS_PER_BLOCK; i++) begin
            stack[i] <= '0;
        end
        restart_scheduler <= 0;
    end else begin
        stack <= nextStack;
        done <= next_done;
        restart_scheduler <= next_restart_scheduler;
    end
end

//used to find the two groups of PCs from next PC. if only one group then no divergence.
logic [PROGRAM_MEM_ADDR_BITS - 1 : 0] PC1;
logic [THREADS_PER_BLOCK - 1 : 0] PC1_mask;
logic [PROGRAM_MEM_ADDR_BITS - 1 : 0] PC2;
logic [THREADS_PER_BLOCK - 1 : 0] PC2_mask;

logic reconvergentBranch; //mark reconvergence, to prevent running divergence handling afterward

always_comb begin

    nextStack = stack;
    next_done = done;
    if(start) begin
        next_done = 0;  //indicate this core is no longer done (it has been started)
    end 
    next_restart_scheduler = 0;
    
    reconvergentBranch = 0; //flag to track if this branch is reconvergent
    //^if so, will not run divergence code
    if(update) begin
        //handle re-convergence
        if(stack[1].activeMask) begin //only run if there is currently divergence
            if(!group_done) begin
                for(int i = 0; i < THREADS_PER_BLOCK; i++) begin
                    if(nextStack[0].activeMask[i]) begin //if this is a currently running thread
                        if(next_pc[i] == stack[1].PC) begin //if this PC re-converges
                            reconvergentBranch = 1;
                            //add thread back to non-divergent group
                            nextStack[1].activeMask[i] = 1;
                            //remove from divergent group
                            nextStack[0].activeMask[i] = 0;
                        end else begin
                            //ensure the PC for non-reconverging threads is selected to execute. These threads will keep running as normal
                            nextStack[0].PC = next_pc[i];
                        end
                    end
                end
            end

            //check if all divergent threads in this group re-converged
            if(nextStack[0].activeMask == 0 || group_done) begin
                //if so, pop the active stack entry.
                for(int i = 0; i < THREADS_PER_BLOCK - 1; i++) begin
                    nextStack[i] = nextStack[i+1];
                end
                nextStack[THREADS_PER_BLOCK-1] = '0;
                if(group_done) begin    //re-start scheduler if this was triggered by scheduler finishing
                    next_restart_scheduler = 1;
                end
            end
        end else begin
            if(group_done) begin //done with everything. stack0 is done, and stack1 is empty
                next_done = 1;
            end
        end

        //handle divergence
        PC1 = 0;
        PC1_mask = 0;
        PC2 = 0;
        PC2_mask = 0;
        if(!reconvergentBranch && !group_done) begin
            for(int i = 0; i < THREADS_PER_BLOCK; i++) begin
                if(nextStack[0].activeMask[i]) begin //if this is a currently executing thread
                    if(PC1_mask == 0) begin
                        PC1_mask = 1 << i;
                        PC1 = next_pc[i];
                    end else if(next_pc[i] == PC1) begin
                        PC1_mask = PC1_mask | ( 1 << i); //extend PC1 mask
                    end else begin //this is a divergenct PC
                        PC2 = next_pc[i];
                        PC2_mask = PC2_mask | (1 << i); //extend PC2 mask
                    end
                end
            end

            if(PC2_mask != 0) begin //check if there is a divergent branch
                for(int i = 2; i < THREADS_PER_BLOCK; i++) begin
                    nextStack[i] = stack[i-1];  //shift stack over
                end
                //start executing the earlier PC, and hope it runs into the later PC
                if(PC1 < PC2) begin
                    nextStack[0].activeMask = PC1_mask;
                    nextStack[0].PC = PC1;
                    nextStack[1].activeMask = PC2_mask;
                    nextStack[1].PC = PC2;
                end else begin
                    nextStack[0].activeMask = PC2_mask;
                    nextStack[0].PC = PC2;
                    nextStack[1].activeMask = PC1_mask;
                    nextStack[1].PC = PC1; 
                end
            end else begin
                // If no divergence, assign the PC of the active thread group
                nextStack[0].PC = PC1; 
            end
        end
    end
end

endmodule