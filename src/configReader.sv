
// module gpu #(
//     parameter MAX_KERNEL_COUNT,
//     // ... other params ...
// ) (
//     input wire clk,
//     input wire reset,
    
//     // Configuration Stream
//     input wire config_write_enable, // "Valid" signal
//     input wire [7:0] config_data,   // The payload

//     //set config values for GPU
//     output logic gpu_config_t,
//     output logic doneReading
// );
//     // --- Internal State ---
//     reg [7:0] config_index; // Tracks which byte we are reading

//     always @(posedge clk) begin
//         if (reset) begin
//             config_index <= 0;
//             num_active_kernels <= 1;
//             doneReading <= 0;
//             for(int i = 0; i < MAX_KERNEL_COUNT; i++) begin
                
//             end
//             // Optional: loop to clear thread counts, or leave as X
//         end else if (config_write_enable) begin
            
//             // First Byte: Number of Kernels
//             if (config_index == 0) begin
//                 num_active_kernels <= config_data;
//                 config_index <= config_index + 1;
//             end 
            
//             // Subsequent Bytes: Thread Counts per Kernel
//             else if (config_index <= MAX_KERNEL_COUNT) begin
//                 // Store in the array. 
//                 // Note: config_index 1 corresponds to kernel 0, so we subtract 1.
//                 kernel_thread_counts[config_index - 1] <= config_data;
//                 config_index <= config_index + 1;
//             end else begin 
//                 doneReading <= 1;
//             end
            
//             // Protection: Ignore data if we exceed buffer size
//         end else begin
//             doneReading <= 1;
//         end
//     end

//     // --- Connecting to Logic ---
//     // You can access the specific thread count for core 'i' like this:
//     // wire [7:0] threads_for_core_0 = kernel_thread_counts[0];

// endmodule