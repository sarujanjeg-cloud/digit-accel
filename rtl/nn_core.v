// nn_core.v
// The controller: feeds the lanes, runs both layers, picks the answer.
//
// The chip works through the network in "groups" of LANES neurons.
// With 16 lanes the hidden layer (32 neurons) is 2 groups, and the output
// layer (10 neurons) is 1 group. For each group it steps through 4 states:
//
//   BIAS   load every lane with its neuron's bias              1 clock
//   MAC    one input per clock: every lane does acc += x * w   784 clocks (layer 1)
//                                                               32 clocks (layer 2)
//   DRAIN  one extra clock for the last input to arrive        1 clock
//   WB     write back: hidden layer -> shrink and store         1 clock
//                      output layer -> store the 10 scores
//
// After the last group, ARGMAX looks through the 10 scores for the biggest.
//
// Why DRAIN? The weight memory takes one clock to answer. The weight asked
// for in clock N arrives in clock N+1, so the multiply-add always runs one
// clock behind. After asking for the last input, one more clock is needed
// to add it.
//
// Two versions, chosen with the SHARE_RQ parameter:
//   SHARE_RQ = 0 (v1): every lane has its own shrink unit. Hidden-layer WB
//                      takes 1 clock.
//   SHARE_RQ = 1 (v2): ONE shrink unit, shared. Hidden-layer WB feeds the
//                      lanes through it one per clock, so it takes LANES
//                      clocks. Much smaller chip, slightly slower.
//
// Total clocks per digit:
//   v1: groups1 x (784 + 3)             + groups2 x (32 + 3) + 10 = 1619 at 16 lanes
//   v2: groups1 x (784 + 3 + LANES - 1) + groups2 x (32 + 3) + 10 = 1649 at 16 lanes

`default_nettype none
`include "nn_config.vh"        // sizes and file names, made by model/export.py

module nn_core #(
    parameter integer SHARE_RQ = 1      // 1 = v2 (shared shrink unit), 0 = v1
) (
    input  wire        clk,
    input  wire        rst_n,         // reset, active low
    // control
    input  wire        start,         // pulse to begin
    output wire        busy,          // high while working
    output reg         done,          // one-clock pulse when finished
    // image input: 196 words, 4 pixels per word
    input  wire        in_we,         // write enable
    input  wire [7:0]  in_addr,       // word number 0..195
    input  wire [31:0] in_wdata,      // pixel 4j in bits 7:0, 4j+1 in 15:8, ...
    output wire [31:0] in_rdata,
    // results
    output reg  [3:0]  class_id,      // the answer, 0..9
    output reg  [31:0] cycles,        // clocks the last digit took
    input  wire [3:0]  logit_sel,     // which score to read
    output wire [31:0] logit          // that score
);

    // ---- sizes from nn_config.vh ------------------------------------------
    localparam integer LANES = `NN_LANES;
    localparam integer N_IN  = `NN_N_IN;      // 784
    localparam integer N_HID = `NN_N_HID;     // 32
    localparam integer N_OUT = `NN_N_OUT;     // 10
    localparam integer G1    = `NN_GROUPS1;   // groups in the hidden layer
    localparam integer G2    = `NN_GROUPS2;   // groups in the output layer
    localparam integer IN_WORDS = N_IN / 4;   // 196

    // the same numbers at fixed widths, so comparisons have matching sizes
    localparam [31:0]  IN_WORDS_32 = IN_WORDS;
    localparam [31:0]  N_OUT_32    = N_OUT;
    localparam [31:0]  N_IN_32     = N_IN;
    localparam [31:0]  N_HID_32    = N_HID;
    localparam [7:0]   IN_WORDS_B  = IN_WORDS_32[7:0];
    localparam [3:0]   N_OUT_B     = N_OUT_32[3:0];
    localparam [3:0]   LAST_K      = N_OUT_B - 4'd1;
    localparam [15:0]  N_IN_W      = N_IN_32[15:0];
    localparam [15:0]  N_HID_W     = N_HID_32[15:0];
    localparam integer W1_AW       = $clog2(G1 * N_IN);    // address widths
    localparam integer W2_AW       = $clog2(G2 * N_HID);

    // ---- memories ---------------------------------------------------------
    // Weights: one word per input per group, holding all LANES weights.
    reg [8*LANES-1:0]  w1_mem [0:G1*N_IN-1];
    reg [32*LANES-1:0] b1_mem [0:G1-1];
    reg [8*LANES-1:0]  w2_mem [0:G2*N_HID-1];
    reg [32*LANES-1:0] b2_mem [0:G2-1];

    initial begin                       // load the trained weights from files
        $readmemh(`NN_W1_HEX, w1_mem);
        $readmemh(`NN_B1_HEX, b1_mem);
        $readmemh(`NN_W2_HEX, w2_mem);
        $readmemh(`NN_B2_HEX, b2_mem);
    end

    // The image, written from outside before start
    reg [31:0] in_mem [0:IN_WORDS-1];
    always @(posedge clk)
        if (in_we && in_addr < IN_WORDS_B)
            in_mem[in_addr] <= in_wdata;
    assign in_rdata = (in_addr < IN_WORDS_B) ? in_mem[in_addr] : 32'd0;

    // Results of each layer
    reg [6:0]          hidden [0:N_HID-1];   // 32 small values after layer 1
    reg signed [31:0]  logits [0:N_OUT-1];   // 10 scores after layer 2
    assign logit = (logit_sel < N_OUT_B) ? logits[logit_sel] : 32'd0;

    // ---- the state machine ------------------------------------------------
    localparam [2:0] S_IDLE = 3'd0, S_BIAS = 3'd1, S_MAC = 3'd2,
                     S_DRAIN = 3'd3, S_WB = 3'd4, S_ARGMAX = 3'd5;

    reg  [2:0]  state;
    reg         layer;          // 0 = hidden layer, 1 = output layer
    reg  [5:0]  group;          // which group of LANES neurons
    reg  [9:0]  idx;            // which input, 0..783 (or 0..31)
    reg  [3:0]  am_k;           // argmax: which score is being compared
    reg  [31:0] cyc;            // clock counter
    reg  [5:0]  wb_k;           // v2: which lane is being shrunk and stored

    localparam [31:0] LANES_32  = LANES;
    localparam [5:0]  LAST_LANE = LANES_32[5:0] - 6'd1;

    wire [9:0]  n_in     = layer ? N_HID[9:0] : N_IN[9:0];
    wire [5:0]  n_groups = layer ? G2[5:0]    : G1[5:0];

    assign busy = (state != S_IDLE);

    // ---- fetch: weights and input for the lanes ---------------------------
    // These are registered, so what is asked for now arrives next clock.
    reg [8*LANES-1:0] w_q;      // weights for all lanes
    reg [6:0]         x_q;      // the one shared input
    reg               mac_en;   // "w_q and x_q are valid: add them"

    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0] in_word = in_mem[idx[9:2]];   // the word holding pixel idx
    wire [15:0] w1_sum  = {10'd0, group} * N_IN_W  + {6'd0, idx};
    wire [15:0] w2_sum  = {10'd0, group} * N_HID_W + {6'd0, idx};
    /* verilator lint_on UNUSEDSIGNAL */
    wire [W1_AW-1:0] w1_addr = w1_sum[W1_AW-1:0];
    wire [W2_AW-1:0] w2_addr = w2_sum[W2_AW-1:0];

    always @(posedge clk) begin
        if (layer == 1'b0) begin
            // Layer 1: inputs are pixels. Pick byte idx%4 of the word and
            // drop its lowest bit (pixel >> 1) to get 0..127.
            w_q <= w1_mem[w1_addr];
            case (idx[1:0])
                2'd0: x_q <= in_word[7:1];
                2'd1: x_q <= in_word[15:9];
                2'd2: x_q <= in_word[23:17];
                default: x_q <= in_word[31:25];
            endcase
        end else begin
            // Layer 2: inputs are the 32 hidden values
            w_q <= w2_mem[w2_addr];
            x_q <= hidden[idx[4:0]];
        end
    end

    /* verilator lint_off WIDTH */
    wire [32*LANES-1:0] bias = layer ? b2_mem[group] : b1_mem[group];
    /* verilator lint_on WIDTH */
    wire [32*LANES-1:0] acc;

    // ---- the lanes (part 1) -------------------------------------------------
    mac_array #(.LANES(LANES)) u_mac (
        .clk  (clk),
        .load (state == S_BIAS),
        .en   (mac_en),
        .x    (x_q),
        .w    (w_q),
        .bias (bias),
        .acc  (acc)
    );

    // ---- the shrink unit(s) (part 2) ----------------------------------------
    wire [7*LANES-1:0] h_lane;      // v1: one result per lane
    wire [6:0]         h_shared;    // v2: the result for lane wb_k
    genvar n;
    generate
        if (SHARE_RQ != 0) begin : rq_shared
            // v2: ONE shrink unit. A multiplexer picks lane wb_k's total.
            requant #(.M(`NN_M1), .S(`NN_S1)) u_rq (
                .acc (acc[32*wb_k +: 32]),
                .h   (h_shared)
            );
            assign h_lane = {7*LANES{1'b0}};
        end else begin : rq_lanes
            // v1: one shrink unit per lane, all working at once
            for (n = 0; n < LANES; n = n + 1) begin : rq
                requant #(.M(`NN_M1), .S(`NN_S1)) u_rq (
                    .acc (acc[32*n +: 32]),
                    .h   (h_lane[7*n +: 7])
                );
            end
            assign h_shared = 7'd0;
        end
    endgenerate

    // Is write-back finished this clock? v1 always; v2 once the last lane is done.
    wire wb_last = layer || (SHARE_RQ == 0) || (wb_k == LAST_LANE);
    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0] hid_idx = group * LANES + {26'd0, wb_k};   // neuron being stored
    /* verilator lint_on UNUSEDSIGNAL */

    // ---- control ------------------------------------------------------------
    integer k;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            layer    <= 1'b0;
            group    <= 6'd0;
            idx      <= 10'd0;
            am_k     <= 4'd0;
            wb_k     <= 6'd0;
            mac_en   <= 1'b0;
            done     <= 1'b0;
            class_id <= 4'd0;
            cycles   <= 32'd0;
            cyc      <= 32'd0;
            for (k = 0; k < N_HID; k = k + 1) hidden[k] <= 7'd0;
            for (k = 0; k < N_OUT; k = k + 1) logits[k] <= 32'sd0;
        end else begin
            done   <= 1'b0;
            mac_en <= (state == S_MAC);       // data asked for now is valid next clock
            if (state != S_IDLE)
                cyc <= cyc + 32'd1;

            case (state)
                S_IDLE: if (start) begin
                    layer <= 1'b0;
                    group <= 6'd0;
                    cyc   <= 32'd1;
                    state <= S_BIAS;
                end

                S_BIAS: begin                 // lanes load their bias this clock
                    idx   <= 10'd0;
                    state <= S_MAC;
                end

                S_MAC: begin                  // ask for input idx, then move on
                    if (idx == n_in - 10'd1)
                        state <= S_DRAIN;
                    else
                        idx <= idx + 10'd1;
                end

                S_DRAIN: state <= S_WB;       // the last input gets added

                S_WB: begin
                    // Store this group's results
                    if (layer == 1'b0 && SHARE_RQ != 0) begin
                        // v2: one lane per clock through the shared unit
                        if (hid_idx < N_HID)
                            hidden[hid_idx[4:0]] <= h_shared;
                    end else begin
                        // v1 hidden layer, or the output layer: all lanes at once
                        for (k = 0; k < LANES; k = k + 1) begin
                            if (layer == 1'b0) begin
                                if (group * LANES + k < N_HID)
                                    hidden[group * LANES + k] <= h_lane[7*k +: 7];
                            end else begin
                                if (group * LANES + k < N_OUT)
                                    logits[group * LANES + k] <= acc[32*k +: 32];
                            end
                        end
                    end
                    // Next lane, next group, next layer, or finish
                    if (!wb_last) begin
                        wb_k <= wb_k + 6'd1;            // v2: stay in WB, next lane
                    end else if (group == n_groups - 6'd1) begin
                        wb_k  <= 6'd0;
                        group <= 6'd0;
                        if (layer == 1'b0) begin
                            layer <= 1'b1;            // on to the output layer
                            state <= S_BIAS;
                        end else begin
                            am_k     <= 4'd1;         // both layers done
                            class_id <= 4'd0;
                            state    <= S_ARGMAX;
                        end
                    end else begin
                        wb_k  <= 6'd0;
                        group <= group + 6'd1;
                        state <= S_BIAS;
                    end
                end

                S_ARGMAX: begin
                    // Compare one score per clock against the best so far.
                    // ">" not ">=" so the lower digit wins a tie, like Python.
                    if (logits[am_k] > logits[class_id])
                        class_id <= am_k;
                    if (am_k == LAST_K) begin
                        state  <= S_IDLE;
                        done   <= 1'b1;
                        cycles <= cyc + 32'd1;
                    end else begin
                        am_k <= am_k + 4'd1;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
