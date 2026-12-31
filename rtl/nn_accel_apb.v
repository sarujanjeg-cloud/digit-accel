// nn_accel_apb.v
// Lets a CPU use the accelerator over AMBA APB, Arm's simple peripheral bus.
//
// To the CPU, the chip looks like a block of memory addresses (registers).
// Writing to or reading from an address does something:
//
//   Offset      Name     Access  What it does
//   0x000       CTRL     W       bit 0: START (write 1 to begin)
//                                bit 1: IRQ_EN (1 = raise irq when finished)
//   0x004       STATUS   R/W1C   bit 0: BUSY   bit 1: DONE (write 1 to clear)
//   0x008       RESULT   R       the answer, 0..9
//   0x00C       CYCLES   R       clocks the last digit took
//   0x010       ID       R       0x4E4E LL VV  (LL = lanes, VV = version 1 or 2)
//   0x040+4k    LOGITk   R       score for digit k, k = 0..9
//   0x400+4j    IMAGEj   R/W     pixels 4j..4j+3, first pixel in bits 7:0
//
// A CPU uses it like this:
//   1. write the 196 IMAGE words
//   2. write 1 to CTRL           (start)
//   3. read STATUS until DONE is 1, or wait for the irq
//   4. read RESULT
//
// Errors (PSLVERR) are returned for addresses that don't exist, writes to
// read-only registers, and image writes or START while it is busy.

`default_nettype none
`include "nn_config.vh"

module nn_accel_apb #(
    parameter integer SHARE_RQ = 1     // 1 = v2 (shared shrink unit), 0 = v1
) (
    // The APB bus, driven by the CPU
    input  wire        PCLK,        // clock
    input  wire        PRESETn,     // reset, active low
    input  wire        PSEL,        // "this transfer is for you"
    input  wire        PENABLE,     // second clock of a transfer
    input  wire        PWRITE,      // 1 = write, 0 = read
    input  wire [11:0] PADDR,       // register address
    input  wire [31:0] PWDATA,      // data being written
    output reg  [31:0] PRDATA,      // data being read
    output wire        PREADY,      // "done": always 1 here, no waiting
    output reg         PSLVERR,     // "that was an error"
    output wire        irq          // interrupt to the CPU
);

    localparam [11:0] A_CTRL = 12'h000, A_STATUS = 12'h004, A_RESULT = 12'h008,
                      A_CYCLES = 12'h00C, A_ID = 12'h010,
                      A_LOGIT0 = 12'h040, A_IMAGE0 = 12'h400;
    localparam integer N_OUT    = `NN_N_OUT;
    localparam integer IN_WORDS = `NN_N_IN / 4;
    localparam [7:0]  LANES_B   = `NN_LANES;
    localparam [7:0]  VERSION   = (SHARE_RQ != 0) ? 8'h02 : 8'h01;
    localparam [31:0] ID_VALUE  = {16'h4E4E, LANES_B, VERSION};
    localparam integer LOGIT_END_I = 64 + 4 * N_OUT;
    localparam integer IMAGE_END_I = 1024 + 4 * IN_WORDS;
    localparam [11:0] A_LOGIT_END = LOGIT_END_I[11:0];
    localparam [11:0] A_IMAGE_END = IMAGE_END_I[11:0];

    assign PREADY = 1'b1;               // every transfer finishes in 2 clocks

    // An APB transfer takes 2 clocks: SETUP (PSEL=1, PENABLE=0) then
    // ACCESS (PSEL=1, PENABLE=1). The write happens in the ACCESS clock.
    wire access = PSEL & PENABLE;
    wire wr     = access & PWRITE;

    // Which block does the address fall in?
    wire is_logit = (PADDR >= A_LOGIT0) && (PADDR < A_LOGIT_END) && (PADDR[1:0] == 2'b00);
    wire is_image = (PADDR >= A_IMAGE0) && (PADDR < A_IMAGE_END) && (PADDR[1:0] == 2'b00);
    /* verilator lint_off UNUSEDSIGNAL */
    wire [11:0] logit_off = PADDR - A_LOGIT0;   // word number is in bits 5:2
    wire [11:0] image_off = PADDR - A_IMAGE0;   // word number is in bits 9:2
    /* verilator lint_on UNUSEDSIGNAL */

    reg  irq_en;
    reg  done_flag;
    wire busy, core_done;
    wire [3:0]  class_id;
    wire [31:0] cycles, logit, in_rdata;

    // START and image writes are only allowed while idle
    wire start_ok = wr && PADDR == A_CTRL && PWDATA[0] && !busy;
    wire img_we   = wr && is_image && !busy;

    // ---- the accelerator from session 2 -----------------------------------
    nn_core #(.SHARE_RQ(SHARE_RQ)) u_core (
        .clk       (PCLK),
        .rst_n     (PRESETn),
        .start     (start_ok),
        .busy      (busy),
        .done      (core_done),
        .in_we     (img_we),
        .in_addr   (image_off[9:2]),
        .in_wdata  (PWDATA),
        .in_rdata  (in_rdata),
        .class_id  (class_id),
        .cycles    (cycles),
        .logit_sel (logit_off[5:2]),
        .logit     (logit)
    );

    // ---- IRQ_EN and the DONE flag -------------------------------------------
    always @(posedge PCLK or negedge PRESETn) begin
        if (!PRESETn) begin
            irq_en    <= 1'b0;
            done_flag <= 1'b0;
        end else begin
            if (wr && PADDR == A_CTRL)
                irq_en <= PWDATA[1];
            if (core_done)
                done_flag <= 1'b1;            // finished: set DONE
            else if (start_ok)
                done_flag <= 1'b0;            // new start clears DONE
            else if (wr && PADDR == A_STATUS && PWDATA[1])
                done_flag <= 1'b0;            // CPU writes 1 to clear it
        end
    end

    assign irq = done_flag & irq_en;

    // ---- reads and errors ---------------------------------------------------
    always @(*) begin
        PRDATA  = 32'd0;
        PSLVERR = 1'b0;
        case (PADDR)
            A_CTRL:   PRDATA = {30'd0, irq_en, 1'b0};
            A_STATUS: PRDATA = {30'd0, done_flag, busy};
            A_RESULT: begin PRDATA = {28'd0, class_id}; PSLVERR = wr; end   // read-only
            A_CYCLES: begin PRDATA = cycles;            PSLVERR = wr; end   // read-only
            A_ID:     begin PRDATA = ID_VALUE;          PSLVERR = wr; end   // read-only
            default:
                if (is_logit) begin
                    PRDATA  = logit;
                    PSLVERR = wr;                     // read-only
                end else if (is_image) begin
                    PRDATA  = in_rdata;
                    PSLVERR = wr & busy;              // can't change it mid-run
                end else begin
                    PSLVERR = 1'b1;                   // no such register
                end
        endcase
        if (PADDR == A_CTRL && wr && PWDATA[0] && busy)
            PSLVERR = 1'b1;                           // START while busy
        if (!access)
            PSLVERR = 1'b0;                           // only report in ACCESS
    end

endmodule

`default_nettype wire
