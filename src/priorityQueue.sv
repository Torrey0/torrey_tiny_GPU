
module priorityQueue import gpu_config_pkg::*; #(
    parameter int QUEUE_SIZE = 8
)(
    input clk,
    input reset,
    input readQueue,
    input insertQueue,
    input kernel_config_t inputItem,

    output logic readComplete,
    output logic queueEmpty,    //indicate the queue is empty, nothing to read
    output logic insertValid,   //will go high on following CC if insertion is sucessful
    output kernel_config_t outputItem
);
    logic next_readComplete;

    kernel_config_t [QUEUE_SIZE-1 : 0] queue;
    kernel_config_t [QUEUE_SIZE-1 : 0] nextQueue;

    logic [$clog2(QUEUE_SIZE) : 0] queueSize;
    logic [$clog2(QUEUE_SIZE) : 0] nextQueueSize;

    kernel_config_t nextOutputItem;

    assign queueEmpty = queueSize == 0;
    assign insertValid = (queueSize < QUEUE_SIZE) && !readQueue;

    always_ff @(posedge clk)begin
        if(reset) begin
            queueSize <= 0;
            outputItem <= '0;
            queue <= '0; //empty slots have priority 0, so always over-written
            readComplete <= 0;
        end else begin
            queue <= nextQueue;
            outputItem <= nextOutputItem;
            queueSize <= nextQueueSize;
            readComplete <= next_readComplete;
            // for(int i = 0; i < QUEUE_SIZE; i++) begin
            //     queue[i] <= nextQueue[i];
            // end
        end
    end

    logic [QUEUE_SIZE-1 : 0] pushup;
    always_comb begin
        for(int i = 0; i < QUEUE_SIZE; i++) begin
            nextQueue[i] = queue[i]; //default behav for no latch
        end
        nextOutputItem = outputItem;
        nextQueueSize = queueSize;
        next_readComplete = 0;

        pushup[QUEUE_SIZE - 1 : 0] = '0;
        if(readQueue) begin
            if(!queueEmpty) begin
                nextOutputItem = queue[0];
                for(int i = 0; i < QUEUE_SIZE-1; i++)begin
                    nextQueue[i] = queue[i+1];

                end
                nextQueueSize = queueSize - 1;
                next_readComplete = 1;
            end
        end else if (insertQueue && insertValid) begin
            nextQueueSize = queueSize + 1;
            for(int i = 0; i < QUEUE_SIZE-1; i++) begin
                if(queue[i].kernel_priority <= inputItem.kernel_priority) begin
                    nextQueue[i+1] = queue[i];
                    pushup[i] = 1;  //indicate queue[i] is getting pushed up
                end
            end

            //slot 0
            if(pushup[0]) begin
                nextQueue[0] = inputItem;
            end
            for(int i = 1; i < QUEUE_SIZE - 1; i++) begin
                if(~pushup[i-1] && pushup[i]) begin 
                    nextQueue[i] = inputItem;
                end
            end
        end
    end
    
endmodule