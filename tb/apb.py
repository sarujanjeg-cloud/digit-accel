"""A pretend CPU for the tests: does APB reads and writes, like a real
Cortex-M would when software touches the accelerator's registers.

Every transfer is 2 clocks:
  SETUP   PSEL=1, PENABLE=0, address (and data for a write) on the bus
  ACCESS  PSEL=1, PENABLE=1, the peripheral does the read or write
"""

from cocotb.triggers import ReadOnly, RisingEdge


class ApbError(Exception):
    pass


class ApbMaster:
    def __init__(self, dut, clk):
        self.dut = dut
        self.clk = clk
        dut.PSEL.value = 0
        dut.PENABLE.value = 0
        dut.PWRITE.value = 0
        dut.PADDR.value = 0
        dut.PWDATA.value = 0

    async def _transfer(self, addr, write, data=0):
        d = self.dut
        await RisingEdge(self.clk)          # SETUP
        d.PSEL.value = 1
        d.PENABLE.value = 0
        d.PWRITE.value = int(write)
        d.PADDR.value = addr
        d.PWDATA.value = data if write else 0
        await RisingEdge(self.clk)          # ACCESS
        d.PENABLE.value = 1
        while True:
            await ReadOnly()                # let the logic settle, then look
            if int(d.PREADY.value):
                rdata = 0 if write else int(d.PRDATA.value)
                err = int(d.PSLVERR.value)
                break
            await RisingEdge(self.clk)
        await RisingEdge(self.clk)          # transfer completes on this edge
        d.PSEL.value = 0
        d.PENABLE.value = 0
        d.PWRITE.value = 0
        return rdata, err

    async def write(self, addr, data, expect_error=False):
        _, err = await self._transfer(addr, True, data)
        if bool(err) != expect_error:
            raise ApbError(f"write 0x{addr:03x}: PSLVERR={err}, expected {int(expect_error)}")

    async def read(self, addr, expect_error=False):
        rdata, err = await self._transfer(addr, False)
        if bool(err) != expect_error:
            raise ApbError(f"read 0x{addr:03x}: PSLVERR={err}, expected {int(expect_error)}")
        return rdata
