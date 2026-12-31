/* Lays out the compiled program as one flat block starting at address 0,
   so the emulator can load it straight into its memory. */
ENTRY(nn_infer)
SECTIONS
{
  . = 0x00000000;
  .text   : { *(.text*) }
  .rodata : { *(.rodata*) }
  .data   : { *(.data*) }
  .bss    : { *(.bss*) *(COMMON) }
}
