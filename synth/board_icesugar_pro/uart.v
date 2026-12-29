// 8N1 UART receiver & transmitter for iCESugar-Pro (25 MHz / 115200 = 217).
module uart_rx #(
  parameter DIV = 217
) (
  input clk,
  input rst,
  input rx,
  output reg [7:0] data,
  output reg valid
);
  reg [1:0] state;
  reg [15:0] cnt;
  reg [2:0] bitn;
  reg [7:0] shift;
  reg rx_meta, rx_s;

  always @(posedge clk) begin
    if (rst) begin
      rx_meta <= 1'b1;
      rx_s <= 1'b1;
      state <= 2'd0;
      cnt <= 16'd0;
      bitn <= 3'd0;
      valid <= 1'b0;
      data <= 8'd0;
      shift <= 8'd0;
    end else begin
      rx_meta <= rx;
      rx_s <= rx_meta;
      valid <= 1'b0;
      if (state == 2'd0) begin
        cnt <= 16'd0;
        bitn <= 3'd0;
        if (rx_s == 1'b0) state <= 2'd1;
      end else if (state == 2'd1) begin
        if (cnt == (DIV / 2)) begin
          cnt <= 16'd0;
          if (rx_s == 1'b0) state <= 2'd2;
          else state <= 2'd0;
        end else cnt <= cnt + 16'd1;
      end else if (state == 2'd2) begin
        if (cnt == DIV - 1) begin
          cnt <= 16'd0;
          shift <= {rx_s, shift[7:1]};
          if (bitn == 3'd7) state <= 2'd3;
          else bitn <= bitn + 3'd1;
        end else cnt <= cnt + 16'd1;
      end else begin
        if (cnt == DIV - 1) begin
          cnt <= 16'd0;
          state <= 2'd0;
          data <= shift;
          valid <= 1'b1;
        end else cnt <= cnt + 16'd1;
      end
    end
  end
endmodule

module uart_tx #(
  parameter DIV = 217
) (
  input clk,
  input rst,
  input [7:0] data,
  input send,
  output reg tx,
  output reg busy
);
  reg [15:0] cnt;
  reg [3:0] bitn;
  reg [9:0] shift;

  always @(posedge clk) begin
    if (rst) begin
      tx <= 1'b1;
      busy <= 1'b0;
      cnt <= 16'd0;
      bitn <= 4'd0;
      shift <= 10'd0;
    end else if (!busy) begin
      if (send) begin
        shift <= {1'b1, data, 1'b0};
        busy <= 1'b1;
        cnt <= 16'd0;
        bitn <= 4'd0;
      end
    end else begin
      if (cnt == DIV - 1) begin
        cnt <= 16'd0;
        tx <= shift[0];
        shift <= {1'b1, shift[9:1]};
        if (bitn == 4'd9) busy <= 1'b0;
        else bitn <= bitn + 4'd1;
      end else cnt <= cnt + 16'd1;
    end
  end
endmodule
