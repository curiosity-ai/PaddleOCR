# The AMX tile kernels behind Core/AmxKernels.cs, which .NET has no intrinsics for.
# ./generate.sh assembles this file and rewrites the byte arrays there; edit here, not there.
#
# C[32 rows][16 * groups] (+)= A[32 rows][K] * B, where
#   A  row-major, 32 rows `aStride` bytes apart, 64 bytes of each row per step
#      (32 bfloat16 or 64 int8), read where it lies, or already cut into tiles (stride 64, `aStep` 2 KiB);
#   B  packed in groups of 16 columns: per step a 1 KiB tile whose row j holds, for each of the 16
#      columns, the j-th 4 bytes of that step (2 bfloat16 or 4 int8). The "split" kernels expect two
#      tiles a step, whose products with the same A tile are both accumulated: a value held as the
#      sum of two bfloat16s.
#
# void kernel(Args* a) -- System V; clobbers only caller-saved registers and the tiles, and leaves the
# tile state released. The fields a kernel consumes are advanced in place.
        .set CONFIG, 0          # 64-byte tile configuration
        .set A0, 8              # rows 0-15
        .set A1, 16             # rows 16-31
        .set ASTRIDE, 24
        .set B, 32
        .set BGROUP, 40         # bytes from one group of 16 columns to the next
        .set BSTEP, 48          # bytes from one step's tiles to the next
        .set COUNT, 56          # pairs of groups (2x2 kernels) or groups (2x1 kernels)
        .set STEPS, 64
        .set TAIL, 72           # two zero-padded A tiles for the last partial step, or null
        .set C, 80
        .set CSTRIDE, 88
        .set ACCUMULATE, 96     # nonzero adds to what C holds
        .set PREFETCH, 104      # bytes ahead of A to prefetch (2x1 kernels only)
        .set ASTEP, 112         # bytes from one step of A to the next: 64 where a row is contiguous

        .macro product op, c, a, b
        \op     %\b, %\a, %\c
        .endm

        .macro step22 op, split
        tileloadd (%r9,%rsi), %tmm6
        product \op, tmm0, tmm4, tmm6
        tileloadd (%r10,%rsi), %tmm7
        product \op, tmm1, tmm4, tmm7
        product \op, tmm2, tmm5, tmm6
        product \op, tmm3, tmm5, tmm7
        .if \split
        tileloadd 1024(%r9,%rsi), %tmm6
        product \op, tmm0, tmm4, tmm6
        tileloadd 1024(%r10,%rsi), %tmm7
        product \op, tmm1, tmm4, tmm7
        product \op, tmm2, tmm5, tmm6
        product \op, tmm3, tmm5, tmm7
        .endif
        .endm

        .macro kernel22 name, op, split
        .globl \name
        .p2align 6
\name:
        mov     CONFIG(%rdi), %rax
        ldtilecfg (%rax)
        mov     $64, %esi
        mov     ASTRIDE(%rdi), %r8
1:      mov     C(%rdi), %rdx
        mov     CSTRIDE(%rdi), %r11
        mov     %r11, %rcx
        shl     $4, %rcx
        add     %rdx, %rcx
        cmpq    $0, ACCUMULATE(%rdi)
        je      2f
        tileloadd (%rdx,%r11), %tmm0
        tileloadd 64(%rdx,%r11), %tmm1
        tileloadd (%rcx,%r11), %tmm2
        tileloadd 64(%rcx,%r11), %tmm3
        jmp     3f
2:      tilezero %tmm0
        tilezero %tmm1
        tilezero %tmm2
        tilezero %tmm3
3:      mov     A0(%rdi), %rax
        mov     A1(%rdi), %rcx
        mov     B(%rdi), %r9
        mov     %r9, %r10
        add     BGROUP(%rdi), %r10
        mov     STEPS(%rdi), %r11
        test    %r11, %r11
        jz      5f
4:      tileloadd (%rax,%r8), %tmm4
        tileloadd (%rcx,%r8), %tmm5
        step22  \op, \split
        add     ASTEP(%rdi), %rax
        add     ASTEP(%rdi), %rcx
        add     BSTEP(%rdi), %r9
        add     BSTEP(%rdi), %r10
        dec     %r11
        jnz     4b
5:      mov     TAIL(%rdi), %rax
        test    %rax, %rax
        jz      6f
        tileloadd (%rax,%rsi), %tmm4
        tileloadd 1024(%rax,%rsi), %tmm5
        step22  \op, \split
6:      mov     CSTRIDE(%rdi), %r11
        mov     %r11, %rcx
        shl     $4, %rcx
        add     %rdx, %rcx
        tilestored %tmm0, (%rdx,%r11)
        tilestored %tmm1, 64(%rdx,%r11)
        tilestored %tmm2, (%rcx,%r11)
        tilestored %tmm3, 64(%rcx,%r11)
        addq    $128, C(%rdi)
        mov     BGROUP(%rdi), %rax
        add     %rax, %rax
        add     %rax, B(%rdi)
        decq    COUNT(%rdi)
        jnz     1b
        tilerelease
        ret
        .endm

        .macro step21 op, split
        tileloadd (%r9,%rsi), %tmm6
        product \op, tmm0, tmm4, tmm6
        product \op, tmm2, tmm5, tmm6
        .if \split
        tileloadd 1024(%r9,%rsi), %tmm6
        product \op, tmm0, tmm4, tmm6
        product \op, tmm2, tmm5, tmm6
        .endif
        .endm

        .macro kernel21 name, op, split
        .globl \name
        .p2align 6
\name:
        mov     CONFIG(%rdi), %rax
        ldtilecfg (%rax)
        mov     $64, %esi
        mov     ASTRIDE(%rdi), %r8
1:      mov     C(%rdi), %rdx
        mov     CSTRIDE(%rdi), %r11
        mov     %r11, %rcx
        shl     $4, %rcx
        add     %rdx, %rcx
        cmpq    $0, ACCUMULATE(%rdi)
        je      2f
        tileloadd (%rdx,%r11), %tmm0
        tileloadd (%rcx,%r11), %tmm2
        jmp     3f
2:      tilezero %tmm0
        tilezero %tmm2
3:      mov     A0(%rdi), %rax
        mov     A1(%rdi), %rcx
        mov     B(%rdi), %r9
        mov     STEPS(%rdi), %r11
        test    %r11, %r11
        jz      5f
4:      cmpq    $0, PREFETCH(%rdi)
        je      7f
        mov     PREFETCH(%rdi), %rdx
        add     %rax, %rdx
        mov     $4, %r10d
8:      prefetcht0 (%rdx)
        prefetcht0 (%rdx,%r8)
        prefetcht0 (%rdx,%r8,2)
        lea     (%rdx,%r8,4), %rdx
        neg     %r8
        prefetcht0 (%rdx,%r8)
        neg     %r8
        prefetcht0 (%rdx)
        prefetcht0 (%rdx,%r8)
        prefetcht0 (%rdx,%r8,2)
        lea     (%rdx,%r8,4), %rdx
        neg     %r8
        prefetcht0 (%rdx,%r8)
        neg     %r8
        dec     %r10d
        jnz     8b
7:      tileloadd (%rax,%r8), %tmm4
        tileloadd (%rcx,%r8), %tmm5
        step21  \op, \split
        add     ASTEP(%rdi), %rax
        add     ASTEP(%rdi), %rcx
        add     BSTEP(%rdi), %r9
        dec     %r11
        jnz     4b
5:      mov     TAIL(%rdi), %rax
        test    %rax, %rax
        jz      6f
        tileloadd (%rax,%rsi), %tmm4
        tileloadd 1024(%rax,%rsi), %tmm5
        step21  \op, \split
6:      mov     C(%rdi), %rdx
        mov     CSTRIDE(%rdi), %r11
        mov     %r11, %rcx
        shl     $4, %rcx
        add     %rdx, %rcx
        tilestored %tmm0, (%rdx,%r11)
        tilestored %tmm2, (%rcx,%r11)
        addq    $64, C(%rdi)
        mov     BGROUP(%rdi), %rax
        add     %rax, B(%rdi)
        decq    COUNT(%rdi)
        jnz     1b
        tilerelease
        ret
        .endm

        .text
        kernel22 Bf16Pair, tdpbf16ps, 0
        kernel22 Bf16PairSplit, tdpbf16ps, 1
        kernel21 Bf16Single, tdpbf16ps, 0
        kernel21 Bf16SingleSplit, tdpbf16ps, 1
        kernel22 Int8Pair, tdpbssd, 0
        kernel21 Int8Single, tdpbssd, 0
End:
        .globl End
