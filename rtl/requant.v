// requant.v
// The "shrink" step between the two layers.
//
// After layer 1, each neuron's total is a big 32-bit number. Layer 2 needs
// small inputs, 0..127. This block converts one total into one small value:
//
//   h = clamp( (acc * M + 2^(S-1)) >> S , 0, 127 )
//
//   * M then >> S   multiply by M / 2^S, a fraction (about 0.00034)
//   + 2^(S-1)       add a half first, so it rounds to nearest, not down
//   clamp at 0      negatives become 0: this IS the ReLU
//   clamp at 127    anything too big is capped
//
// It has no clock: the output changes as soon as the input does
// ("combinational" logic).
//
// M = 22595 and S = 26 come from model/train.py, step 5.

`default_nettype none

module requant #(
    parameter integer M = 22595,   // multiplier, fits in 15 bits
    parameter integer S = 26       // shift right by this many bits
) (
    input  wire signed [31:0] acc,  // big total from a lane
    output reg         [6:0]  h     // small result, 0..127
);

    localparam [31:0]        M_32  = M;
    localparam signed [16:0] M_S   = M_32[16:0];          // M as a signed number
    localparam signed [48:0] ROUND = 49'sd1 <<< (S - 1);  // the "add a half"

    // 32-bit acc times 17-bit M needs 49 bits so nothing overflows
    wire signed [48:0] scaled  = acc * M_S + ROUND;

    // >>> is an arithmetic shift: it keeps negative numbers negative
    wire signed [48:0] shifted = scaled >>> S;

    // Clamp to 0..127
    always @(*) begin
        if (shifted < 0)
            h = 7'd0;                 // ReLU: negative -> 0
        else if (shifted > 127)
            h = 7'd127;               // too big -> 127
        else
            h = shifted[6:0];         // fits: keep the bottom 7 bits
    end

endmodule

`default_nettype wire
