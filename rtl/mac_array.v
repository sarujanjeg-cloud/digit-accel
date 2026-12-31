// mac_array.v
// The heart of the accelerator: LANES multiply-accumulate units side by side.
//
// What one lane does:
//   load = 1  ->  acc <= bias              (start a new neuron)
//   en   = 1  ->  acc <= acc + x * w       (add one pixel's contribution)
//
// Every lane gets the SAME input x on each clock, but its OWN weight w[n].
// So with 16 lanes, one clock does one multiply-add for 16 different
// neurons at once. That is the whole speed-up.
//
// Sizes:
//   x      7 bits, 0..127   (the pixel >> 1, or a hidden value)
//   w[n]   8 bits, signed   (-128..127, the int8 weight)
//   acc[n] 32 bits, signed  (the running sum for that neuron)

`default_nettype none

module mac_array #(
    parameter integer LANES = 16
) (
    input  wire                  clk,
    input  wire                  load,                 // start: acc = bias
    input  wire                  en,                   // add x * w to acc
    input  wire [6:0]            x,                    // shared input
    input  wire [8*LANES-1:0]    w,                    // one 8-bit weight per lane
    input  wire [32*LANES-1:0]   bias,                 // one 32-bit bias per lane
    output reg  [32*LANES-1:0]   acc                   // one 32-bit sum per lane
);

    // "generate" makes LANES copies of the hardware inside the loop.
    // n is not a variable at run time: it is just which copy this is.
    genvar n;
    generate
        for (n = 0; n < LANES; n = n + 1) begin : lane

            // Pick out this lane's 8 bits of w. "w[8*n +: 8]" means
            // "8 bits starting at bit 8*n": lane 0 gets bits 7..0,
            // lane 1 gets bits 15..8, and so on.
            wire signed [7:0]  w_n  = w[8*n +: 8];

            // The multiply. x is unsigned, so put a 0 on top to make it a
            // positive signed number, then multiply signed by signed.
            // 8-bit x 8-bit gives a 16-bit result.
            wire signed [15:0] prod = $signed({1'b0, x}) * w_n;

            // The accumulator register. Updates once per clock edge.
            always @(posedge clk) begin
                if (load)
                    acc[32*n +: 32] <= bias[32*n +: 32];
                else if (en)
                    // Copy the sign bit of prod into the top 16 bits
                    // (sign extension) so negatives stay negative at 32 bits.
                    acc[32*n +: 32] <= acc[32*n +: 32] + {{16{prod[15]}}, prod};
            end
        end
    endgenerate

endmodule

`default_nettype wire
