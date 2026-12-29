# Full 34,112-weight TinyStories Transformer Storyteller on the iCESugar-Pro
# (Lattice ECP5 LFE5U-25F-6BG256C).
#
#   make gen   -- emit talk_lm_bram.v, top.v, testbenches, and 16-bit BRAM hex ROMs
#   make sim   -- verify 40-char story in Icarus byte-for-byte vs qref.py + UART top
#   make bit   -- yosys -> nextpnr-ecp5 -> ecppack => babytalk_lm.bit
#   make prog  -- flash onto /Volumes/iCELink/ (or `icesprog babytalk_lm.bit`)

OSS_BIN  = /Users/jamescouch/tools/fpga/suite/oss-cad-suite/bin
pick     = $(shell [ -x "$(OSS_BIN)/$(1)" ] && echo "$(OSS_BIN)/$(1)" || command -v $(1))
IVERILOG = $(call pick,iverilog)
VVP      = $(call pick,vvp)
YOSYS    = $(call pick,yosys)
NEXTPNR  = $(call pick,nextpnr-ecp5)
ECPPACK  = $(call pick,ecppack)

SRCS = uart.v talk_lm_bram.v top.v

gen:
	python3 gen_board_lm.py

sim: gen
	$(IVERILOG) -g2005 -o tb_core.vvp talk_lm_bram.v tb_core.v
	$(VVP) tb_core.vvp | tee core_sim.out
	@grep -q "BRAM STORY OK" core_sim.out
	$(IVERILOG) -g2005 -o tb_top.vvp $(SRCS) tb_top.v
	$(VVP) tb_top.vvp | tee top_sim.out
	@grep -q "UART BOARD TOP OK" top_sim.out

babytalk_lm.json: $(SRCS) taught_w16.hex elut16.hex rlut16.hex glut16.hex ascii2idx.hex idx2ascii.hex
	$(YOSYS) -q -l yosys.log -p "read_verilog $(SRCS); synth_ecp5 -top top -json $@"

babytalk_lm_out.config: babytalk_lm.json icesugar-pro.lpf
	$(NEXTPNR) --25k --package CABGA256 --speed 6 \
	  --json $< --textcfg $@ --lpf icesugar-pro.lpf --freq 25 \
	  --report babytalk_lm.report.json \
	  || { rm -f $@; exit 1; }

babytalk_lm.bit: babytalk_lm_out.config
	$(ECPPACK) --compress $< $@

bit: babytalk_lm.bit

prog: babytalk_lm.bit
	cp babytalk_lm.bit /Volumes/iCELink/

clean:
	rm -f *.vvp *.out yosys.log babytalk_lm.json babytalk_lm_out.config \
	  babytalk_lm.report.json babytalk_lm.bit

.PHONY: gen sim bit prog clean
