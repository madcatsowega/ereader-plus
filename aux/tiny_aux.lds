ENTRY(_start)

MEMORY
{
    /* Low 8 KB of 32 KB TCSM1 for unified AUX firmware (~4.6 KB) + stack (~3.4 KB).
     * Upper 24 KB (0xF4002000..0xF4007FFF) is the zero-wait DMAGP1 tile arena. */
    TCSM1 (rwx) : ORIGIN = 0xF4000000, LENGTH = 8K
}

SECTIONS
{
    .text : {
        *(.text.entry)
        *(.text .text.*)
    } > TCSM1

    .rodata : ALIGN(4) {
        *(.rodata .rodata.*)
    } > TCSM1

    .data : ALIGN(4) {
        *(.data .data.*)
    } > TCSM1

    .bss (NOLOAD) : ALIGN(4) {
        __bss_start = .;
        *(.bss .bss.* COMMON)
        __bss_end = .;
    } > TCSM1

    _stack_top = ORIGIN(TCSM1) + LENGTH(TCSM1) - 16;

    /DISCARD/ : {
        *(.reginfo)
        *(.MIPS.abiflags)
        *(.comment)
        *(.note.*)
        *(.eh_frame)
    }
}
