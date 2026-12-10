"""Topic family: buffered vs unbuffered stream I/O correctness.

Four structurally DISTINCT skeletons (complexity 0..3, clamped internally), all
on-topic for "String & I/O Safety: Buffered vs unbuffered I/O correctness
(fflush, line buffering)". Every level uses a real `tmpfile()` stream, installs
an explicit userspace buffer with `setvbuf`, and makes `fflush` load-bearing:
the bytes written into a buffered stream are not guaranteed visible to a
read-back through the same stream until they are flushed (ISO C11 7.21.5.2).

  complexity 0 -- baseline: fully-buffered (_IOFBF) tmpfile, write n bytes with
                  fputc, fflush, rewind, sum the bytes read back with fgetc.
  complexity 1 -- + a SECOND write/flush stage: after the first flush+readback,
                  seek to end, append a second batch of bytes, flush again, then
                  read the WHOLE file back and sum only bytes passing a filter.
  complexity 2 -- block fwrite into a fully-buffered stream + a SECOND computed
                  quantity: read back with fread into a fixed array and fold both
                  a running checksum and a count-of-bytes-over-threshold into the
                  result (richer per-record processing).
  complexity 3 -- LINE-buffered (_IOLBF) stream with a heap setvbuf buffer:
                  write '\\n'-terminated decimal records, flush, rewind, read the
                  whole file into a malloc'd array, then parse the lines back into
                  integers and reduce them (heap buffer + heap readback + a parse
                  pass; every malloc paired with free).

Every level: self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers), entry fn `long f_{idx}(unsigned int seed)` returning a scalar,
discriminating (>=4 asserts, >=2 distinct expected values from a Python oracle
that EXACTLY mirrors the C bit-for-bit), F6-overflow-safe (every byte masked to
[0,256), record counts capped < 32, sums bounded well inside long), checks every
library call's return and returns -1 on I/O failure, and frees every malloc.
"""


def family_topic_82(idx, complexity=0):
    """Return a verified strict-C quadruplet for the buffered-I/O family.

    Args:
      idx: sample index; parameterizes the entry-fn name and per-idx constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex, all on-topic for buffered vs
        unbuffered I/O correctness.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    if complexity == 0:
        return _level0(idx, fn)
    if complexity == 1:
        return _level1(idx, fn)
    if complexity == 2:
        return _level2(idx, fn)
    return _level3(idx, fn)


_TOPIC = "String & I/O Safety: Buffered vs unbuffered I/O correctness (fflush, line buffering)"

# Family-wide seeds. Distinct seeds give distinct sums => discriminating.
_SEEDS = [0, 1, 2, 777, 50]


def _byte(seed, i, step):
    """One record byte, masked to [0, 256). Mirrors the C `& 0xFF`."""
    return (seed + step * i) & 0xFF


def _oracle_topic_82(seed, idx, complexity):
    """Canonical scalar oracle shared by generation, tests, and mutations."""
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        n = 3 + (idx % 7)
        step = 7 + (idx % 13)
        return sum(_byte(seed, i, step) for i in range(n))
    if complexity == 1:
        n_a = 3 + (idx % 5)
        n_b = 2 + (idx % 4)
        step_a = 5 + (idx % 11)
        step_b = 3 + (idx % 9)
        parity = idx % 2
        data = [
            *(_byte(seed, i, step_a) for i in range(n_a)),
            *(_byte(seed, i, step_b) for i in range(n_b)),
        ]
        return sum(
            byte + position
            for position, byte in enumerate(data)
            if byte % 2 == parity
        )
    if complexity == 2:
        n = 4 + (idx % 8)
        step = 5 + (idx % 17)
        threshold = 100 + (idx % 50)
        weight = 1 + (idx % 5)
        data = [_byte(seed, i, step) for i in range(n)]
        return sum(data) + weight * sum(byte >= threshold for byte in data)

    n = 4 + (idx % 6)
    step = 3 + (idx % 13)
    base = 10 + (idx % 40)
    values = [((seed & 0xFF) + base + step * i) % 90 for i in range(n)]
    return sum(value + i for i, value in enumerate(values) if value % 2 == 0)


# --------------------------------------------------------------------------- #
# complexity 0 -- baseline: fully-buffered write, fflush, rewind, sum readback #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    n_base = 3 + (idx % 7)          # 3..9 records
    step = 7 + (idx % 13)          # 7..19

    exps = [_oracle_topic_82(seed, idx, 0) for seed in _SEEDS]
    code = (
        "#include <stdio.h>\n"
        "\n"
        "long %s(unsigned int seed) {\n" % fn +
        "    FILE *stream = tmpfile();\n"
        "    if (stream == NULL) return -1;\n"
        "    char iobuf[256];\n"
        "    if (setvbuf(stream, iobuf, _IOFBF, sizeof iobuf) != 0) {\n"
        "        (void)fclose(stream);\n"
        "        return -1;\n"
        "    }\n"
        "    unsigned int n = %du;\n" % n_base +
        "    unsigned int byte_cursor = seed & 0xFFu;\n"
        "    for (unsigned int i = 0; i < n; ++i) {\n"
        "        int byte = (int)byte_cursor;\n"
        "        if (fputc(byte, stream) == EOF) { (void)fclose(stream); return -1; }\n"
        "        byte_cursor += %du;\n" % step +
        "        if (byte_cursor >= 256u) byte_cursor -= 256u;\n"
        "    }\n"
        "    /* Fully-buffered: bytes may still sit in iobuf. Force them out (ISO C11 7.21.5.2). */\n"
        "    if (fflush(stream) != 0) { (void)fclose(stream); return -1; }\n"
        "    rewind(stream);\n"
        "    long sum = 0;\n"
        "    for (unsigned int i = 0; i < n; ++i) {\n"
        "        int got = fgetc(stream);\n"
        "        if (got == EOF) { (void)fclose(stream); return -1; }\n"
        "        sum += (long)(unsigned char)got;\n"
        "    }\n"
        "    (void)fclose(stream);\n"
        "    return sum;\n"
        "}\n"
    )
    reasoning = (
        "f_%d demonstrates fully-buffered (_IOFBF) stream correctness. Per ISO C11 7.21.3p3 "
        "a fully-buffered stream transmits bytes to the host environment as a block only when the "
        "buffer fills, so after writing %d small records the bytes are still in the userspace iobuf. "
        "ISO C11 7.21.5.2 (fflush) specifies that fflush on an output stream delivers any unwritten "
        "buffered data to the host environment; this is load-bearing before a read-back through the "
        "SAME stream after rewind, otherwise the freshly-written-but-unflushed bytes are not "
        "guaranteed observable. Each byte is masked with &0xFF (a valid unsigned char, no conversion "
        "overflow per SEI CERT INT31-C); the running sum of at most 9 bytes each <=255 is at most "
        "2295, far inside long range, so per SEI CERT INT32-C no integer overflow can occur. A bounded "
        "unsigned byte cursor advances by %d and reduces once after each write, exactly implementing "
        "the masked sequence without an index product. Every library call's return is checked and -1 is "
        "returned on any failure; the setvbuf buffer has automatic storage so there is no leak. "
        "rewind clears the error/EOF indicators before the read pass. Deterministic in seed: the same "
        "seed yields the same byte sequence and the same sum." % (idx, n_base, step)
    )
    instruction = (
        "Implement long %s(unsigned int seed): open a tmpfile, install a fully-buffered userspace "
        "buffer with setvbuf(_IOFBF), write %d bytes ((seed + %d*i) & 0xFF) with fputc, fflush, "
        "rewind, then sum the bytes read back with fgetc; return the sum or -1 on I/O failure." %
        (fn, n_base, step)
    )
    return _pack(fn, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# complexity 1 -- + a SECOND write/flush stage, then a filtered full-file sum  #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    n_a = 3 + (idx % 5)            # first batch 3..7
    n_b = 2 + (idx % 4)            # second batch 2..5
    step_a = 5 + (idx % 11)        # 5..15
    step_b = 3 + (idx % 9)         # 3..11
    parity = idx % 2               # keep bytes whose value%2 == parity

    exps = [_oracle_topic_82(seed, idx, 1) for seed in _SEEDS]
    code = (
        "#include <stdio.h>\n"
        "\n"
        "/* Write `count` bytes ((seed + step*i) & 0xFF) into a buffered stream. */\n"
        "static int write_batch_%d(FILE *stream, unsigned int seed, unsigned int count, unsigned int step) {\n" % idx +
        "    for (unsigned int i = 0; i < count; ++i) {\n"
        "        int byte = (int)((unsigned char)((seed + step * i) & 0xFFu));\n"
        "        if (fputc(byte, stream) == EOF) return -1;\n"
        "    }\n"
        "    return 0;\n"
        "}\n"
        "\n"
        "long %s(unsigned int seed) {\n" % fn +
        "    FILE *stream = tmpfile();\n"
        "    if (stream == NULL) return -1;\n"
        "    char iobuf[256];\n"
        "    if (setvbuf(stream, iobuf, _IOFBF, sizeof iobuf) != 0) {\n"
        "        (void)fclose(stream);\n"
        "        return -1;\n"
        "    }\n"
        "    unsigned int n_a = %du, n_b = %du;\n" % (n_a, n_b) +
        "    /* Stage 1: first batch, fflush, rewind, drain it via fgetc (correctness check). */\n"
        "    if (write_batch_%d(stream, seed, n_a, %du) != 0) { (void)fclose(stream); return -1; }\n" % (idx, step_a) +
        "    if (fflush(stream) != 0) { (void)fclose(stream); return -1; }\n"
        "    rewind(stream);\n"
        "    for (unsigned int i = 0; i < n_a; ++i) {\n"
        "        if (fgetc(stream) == EOF) { (void)fclose(stream); return -1; }\n"
        "    }\n"
        "    /* Stage 2: seek to end, append a second batch, flush again. */\n"
        "    if (fseek(stream, 0L, SEEK_END) != 0) { (void)fclose(stream); return -1; }\n"
        "    if (write_batch_%d(stream, seed, n_b, %du) != 0) { (void)fclose(stream); return -1; }\n" % (idx, step_b) +
        "    if (fflush(stream) != 0) { (void)fclose(stream); return -1; }\n"
        "    /* Read the WHOLE file back; filter+transform: sum (b+index) over matching parity. */\n"
        "    rewind(stream);\n"
        "    unsigned int total_n = n_a + n_b;\n"
        "    long total = 0;\n"
        "    for (unsigned int i = 0; i < total_n; ++i) {\n"
        "        int got = fgetc(stream);\n"
        "        if (got == EOF) { (void)fclose(stream); return -1; }\n"
        "        int b = (int)(unsigned char)got;\n"
        "        if (b %% 2 == %d) total += (long)b + (long)i;\n" % parity +
        "    }\n"
        "    (void)fclose(stream);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d extends the baseline with a TWO-STAGE write/flush pipeline over one buffered "
        "(_IOFBF) tmpfile. Stage 1 writes %d bytes, fflushes (ISO C11 7.21.5.2 -- without it the "
        "fully-buffered writes per 7.21.3p3 are not guaranteed delivered before the read-back), "
        "rewinds, and drains them. Stage 2 fseeks to SEEK_END, appends %d more bytes, fflushes again, "
        "then rewinds and reads the WHOLE file, running a filter+transform pass that sums (byte + "
        "position) over only the bytes whose value has parity %d (value%%2==%d). Each byte is masked "
        "&0xFF so it is a valid unsigned char (SEI CERT INT31-C); with at most 12 bytes each <=255 and "
        "positions <12, the transformed sum is at most ~3120, far inside long range, so per SEI CERT "
        "INT32-C no overflow occurs (the only multiplies, step*i with i<12, are bounded). Every "
        "fputc/fflush/fseek/fgetc return is checked and -1 returned on failure; the setvbuf buffer is "
        "automatic (no leak). Deterministic in seed." % (idx, n_a, n_b, parity, parity)
    )
    instruction = (
        "Implement long %s(unsigned int seed) over one fully-buffered tmpfile: write %d bytes, fflush, "
        "rewind and drain them; then fseek to end, append %d more bytes, fflush, rewind and read the "
        "whole file, returning the sum of (byte + position) over bytes whose value%%2==%d (or -1 on "
        "I/O failure)." %
        (fn, n_a, n_b, parity)
    )
    return _pack(fn, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# complexity 2 -- block fwrite/fread + a SECOND computed quantity folded in    #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    n = 4 + (idx % 8)             # 4..11 records
    step = 5 + (idx % 17)         # 5..21
    thr = 100 + (idx % 50)        # threshold in [100, 150)
    weight = 1 + (idx % 5)        # over-threshold count weight 1..5

    exps = [_oracle_topic_82(seed, idx, 2) for seed in _SEEDS]
    code = (
        "#include <stdio.h>\n"
        "\n"
        "long %s(unsigned int seed) {\n" % fn +
        "    FILE *stream = tmpfile();\n"
        "    if (stream == NULL) return -1;\n"
        "    char iobuf[256];\n"
        "    if (setvbuf(stream, iobuf, _IOFBF, sizeof iobuf) != 0) {\n"
        "        (void)fclose(stream);\n"
        "        return -1;\n"
        "    }\n"
        "    unsigned int n = %du;\n" % n +
        "    unsigned char rec[%d];\n" % n +
        "    unsigned int byte_cursor = seed & 0xFFu;\n"
        "    for (unsigned int i = 0; i < n; ++i) {\n"
        "        rec[i] = (unsigned char)byte_cursor;\n"
        "        byte_cursor += %du;\n" % step +
        "        if (byte_cursor >= 256u) byte_cursor -= 256u;\n"
        "    }\n"
        "    /* Block-write all records, then flush so the fully-buffered bytes are delivered. */\n"
        "    if (fwrite(rec, 1, n, stream) != n) { (void)fclose(stream); return -1; }\n"
        "    if (fflush(stream) != 0) { (void)fclose(stream); return -1; }\n"
        "    rewind(stream);\n"
        "    unsigned char back[%d];\n" % n +
        "    if (fread(back, 1, n, stream) != n) { (void)fclose(stream); return -1; }\n"
        "    /* Fold TWO quantities: a byte checksum and a count of bytes over threshold. */\n"
        "    long checksum = 0;\n"
        "    long weighted_over = 0;\n"
        "    for (unsigned int i = 0; i < n; ++i) {\n"
        "        int b = (int)back[i];\n"
        "        checksum += (long)b;\n"
        "        if (b >= %d) weighted_over += %dL;\n" % (thr, weight) +
        "    }\n"
        "    (void)fclose(stream);\n"
        "    return checksum + weighted_over;\n"
        "}\n"
    )
    reasoning = (
        "f_%d uses BLOCK I/O on a fully-buffered (_IOFBF) tmpfile and folds two quantities "
        "into the result. It builds %d record bytes (each masked &0xFF, a valid unsigned char per SEI "
        "CERT INT31-C), block-writes them with one fwrite, then fflushes -- load-bearing per ISO C11 "
        "7.21.5.2 because a fully-buffered stream (7.21.3p3) need not deliver the bytes to the host "
        "environment until its buffer fills, so the fread read-back after rewind could otherwise miss "
        "them. It reads the block back with fread (checking the returned element count) into a fixed "
        "array, then in one pass accumulates a checksum (sum of bytes) AND a weighted count of bytes >= "
        "the threshold %d, adding the fixed weight %d only when the predicate holds. Bounds: at most 11 "
        "bytes <=255 give checksum <=2805 and the weighted count <=55; the total stays far inside long "
        "range and per SEI CERT INT32-C cannot overflow. A bounded unsigned cursor emits the masked byte "
        "sequence without an index product. Every "
        "fwrite/fflush/fread return is checked; the setvbuf buffer is automatic (no leak). "
        "Deterministic in seed." % (idx, n, thr, weight)
    )
    instruction = (
        "Implement long %s(unsigned int seed): build %d bytes ((seed + %d*i) & 0xFF), block-write them "
        "to a fully-buffered tmpfile with fwrite, fflush, rewind, fread them back, and return the byte "
        "checksum plus %d times the count of bytes >= %d (or -1 on I/O failure)." %
        (fn, n, step, weight, thr)
    )
    return _pack(fn, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# complexity 3 -- LINE-buffered stream + heap setvbuf buffer + heap readback   #
#                 + a decimal-line parse pass.                                 #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    n = 4 + (idx % 6)            # 4..9 lines
    step = 3 + (idx % 13)        # 3..15
    base = 10 + (idx % 40)       # value base 10..49 (each value in [0,100) -> <=2 digits)
    span = 90                    # value span so values are bounded < 100

    exps = [_oracle_topic_82(seed, idx, 3) for seed in _SEEDS]
    # A line is at most "99\n" = 3 chars; +1 for the final NUL margin.
    cap = n * 4 + 1
    code = (
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "\n"
        "/* Parse one bounded decimal record; advance *p past it and its newline. */\n"
        "static int parse_line_%d(const char **p) {\n" % idx +
        "    static const unsigned decimal_tens[10] = {\n"
        "        0u, 10u, 20u, 30u, 40u, 50u, 60u, 70u, 80u, 90u\n"
        "    };\n"
        "    if (**p < '0' || **p > '9') return -1;\n"
        "    unsigned first = (unsigned)(**p - '0');\n"
        "    ++(*p);\n"
        "    unsigned v = first;\n"
        "    if (**p >= '0' && **p <= '9') {\n"
        "        unsigned second = (unsigned)(**p - '0');\n"
        "        v = decimal_tens[first] + second;\n"
        "        ++(*p);\n"
        "    }\n"
        "    if (**p == '\\n') ++(*p);\n"
        "    return (int)v;\n"
        "}\n"
        "\n"
        "long %s(unsigned int seed) {\n" % fn +
        "    FILE *stream = tmpfile();\n"
        "    if (stream == NULL) return -1;\n"
        "    /* Heap-allocated userspace buffer for a LINE-buffered (_IOLBF) stream. */\n"
        "    char *iobuf = malloc(256);\n"
        "    if (iobuf == NULL) { (void)fclose(stream); return -1; }\n"
        "    if (setvbuf(stream, iobuf, _IOLBF, 256) != 0) {\n"
        "        free(iobuf);\n"
        "        (void)fclose(stream);\n"
        "        return -1;\n"
        "    }\n"
        "    unsigned int n = %du;\n" % n +
        "    unsigned int value_cursor = (seed & 0xFFu) + %du;\n" % base +
        "    while (value_cursor >= %du) value_cursor -= %du;\n" % (span, span) +
        "    /* Write n newline-terminated decimal records; each value in [0,100). */\n"
        "    for (unsigned int i = 0; i < n; ++i) {\n"
        "        int v = (int)value_cursor;\n"
        "        if (fprintf(stream, \"%%d\\n\", v) < 0) {\n"
        "            free(iobuf); (void)fclose(stream); return -1;\n"
        "        }\n"
        "        value_cursor += %du;\n" % step +
        "        if (value_cursor >= %du) value_cursor -= %du;\n" % (span, span) +
        "    }\n"
        "    /* A line-buffered stream flushes on '\\n', but force a full flush before read-back. */\n"
        "    if (fflush(stream) != 0) { free(iobuf); (void)fclose(stream); return -1; }\n"
        "    rewind(stream);\n"
        "    /* Read the whole file into a heap buffer, then parse the lines back. */\n"
        "    size_t cap = %d;\n" % cap +
        "    char *text = malloc(%d);\n" % (cap + 1) +
        "    if (text == NULL) { free(iobuf); (void)fclose(stream); return -1; }\n"
        "    size_t got = fread(text, 1, cap, stream);\n"
        "    text[got] = '\\0';\n"
        "    (void)fclose(stream);\n"
        "    free(iobuf);\n"
        "    const char *cur = text;\n"
        "    long total = 0;\n"
        "    for (unsigned int i = 0; i < n; ++i) {\n"
        "        int v = parse_line_%d(&cur);\n" % idx +
        "        if (v < 0) { free(text); return -1; }\n"
        "        if (((unsigned)v & 1u) == 0u) total += (long)v + (long)i;\n"
        "    }\n"
        "    free(text);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d exercises a LINE-buffered (_IOLBF) stream with a HEAP setvbuf buffer and a heap "
        "read-back. Per ISO C11 7.21.3p3 a line-buffered stream transmits bytes when a newline is "
        "written, but to be safe before reading the whole file back through the same stream it calls "
        "fflush (7.21.5.2), which delivers any remaining buffered data. It writes %d newline-terminated "
        "decimal records with fprintf. A bounded unsigned cursor starts at ((seed&0xFF) + %d) %% %d, "
        "advances by %d, and reduces after every record, so every value is in [0,100) and is at most two "
        "digits (SEI CERT INT31-C: bounded). After rewind it "
        "reads the file into a malloc'd text buffer (sized for at most 3 chars per line + margin), NUL-"
        "terminates it, then a hand-written bounded decimal parser uses a ten-entry tens table instead "
        "of signed decimal amplification (ISO C11 6.5.7 char-to-int conversion) and re-reads each line, "
        "summing (value + index) over even-valued lines. With n<=9, values <100 and "
        "indices <9 the total is at most ~500, far inside long range, so per SEI CERT INT32-C no "
        "overflow occurs. Both heap allocations (the setvbuf buffer and the read-back text) are freed on "
        "every path including the I/O-failure paths, per SEI CERT MEM31-C, so there is no leak. The "
        "setvbuf buffer outlives all stream use and is freed only after fclose, as required when the "
        "caller supplies the buffer. Deterministic in seed." % (idx, n, base, span, step)
    )
    instruction = (
        "Implement long %s(unsigned int seed): on a line-buffered tmpfile (with a heap setvbuf "
        "buffer), write %d newline-terminated decimals (((seed&0xFF)+%d+%d*i)%%%d), fflush, rewind, "
        "read the whole file into a heap buffer, parse the lines back, and return the sum of "
        "(value+index) over even-valued lines (or -1 on I/O failure); free every allocation." %
        (fn, n, base, step, span)
    )
    return _pack(fn, exps, code, reasoning, instruction)


# --- shared quadruplet assembly --------------------------------------------- #

def _pack(fn, exps, code, reasoning, instruction):
    asserts = "\n".join(
        "    assert(%s(%du) == %dL);" % (fn, s, e) for s, e in zip(_SEEDS, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "long %s(unsigned int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": _TOPIC,
    }


def gen_topic_82_tests(idx, complexity=0):
    """Spec-derived seeds for buffered-I/O long-return behavior."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_82(seed, idx, complexity),
            discriminates_because=f"buffered-io-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_82.gen_tests = gen_topic_82_tests


def _double_success_return(code, idx, complexity):
    """Double only the tier's successful result, preserving error returns."""
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        expression = "sum"
    elif complexity == 2:
        expression = "checksum + weighted_over"
    else:
        expression = "total"
    needle = "    return %s;\n" % expression
    if code.count(needle) != 1:
        raise ValueError("topic-82 successful return is not unique")
    return code.replace(
        needle,
        "    return (%s) * 2;\n" % expression,
        1,
    )


def _boolean_success_return(code, idx, complexity):
    """Collapse only the tier's successful aggregate to a Boolean result."""
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        expression = "sum"
    elif complexity == 2:
        expression = "checksum + weighted_over"
    else:
        expression = "total"
    needle = "    return %s;\n" % expression
    if code.count(needle) != 1:
        raise ValueError("topic-82 successful return is not unique")
    return code.replace(
        needle,
        "    return (long)(_Bool)(%s);\n" % expression,
        1,
    )


def _boolean_result_oracle(seed, idx, complexity):
    """Mirror C ``_Bool`` conversion of the successful aggregate."""
    return int(_oracle_topic_82(seed, idx, complexity) != 0)


def gen_topic_82_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified arithmetic and result-width negatives for buffered I/O."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_82(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(unsigned int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_82(seed, idx, complexity),
            sample_inputs=sample_inputs,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: _double_success_return(
                    code, idx, complexity,
                ),
                "type_unsafe_cast": lambda code: _boolean_success_return(
                    code, idx, complexity,
                ),
            },
            oracle_mutation_hooks={
                "type_unsafe_cast": lambda seed: _boolean_result_oracle(
                    seed, idx, complexity,
                ),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "wrong_arithmetic_op", "type_unsafe_cast",
        ],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_82.gen_negatives = gen_topic_82_negatives
