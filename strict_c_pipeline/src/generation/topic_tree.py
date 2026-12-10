from typing import List, Dict

TOPIC_TREE = {
    "Memory Management": [
        "Dynamic Allocation (malloc/free)",
        "Custom Pool Allocators",
        "Stack vs Heap visualization",
        "Buffer Overflow Prevention",
        "Memory Leaks & Valgrind"
    ],
    "Data Structures": [
        "Linked Lists (Singly, Doubly, Circular)",
        "Binary Search Trees (AVL, Red-Black)",
        "Hash Tables (Open Addressing, Chaining)",
        "Priority Queues (Heaps)",
        "Graphs (Adjacency Lists/Matrices)"
    ],
    "Pointer Manipulation": [
        "Pointer Arithmetic",
        "Function Pointers & Callbacks",
        "Void Pointers and Generic Programming",
        "Multi-dimensional Arrays and Pointers",
        "Double Pointers (Pointer to Pointer)"
    ],
    "Systems & POSIX": [
        "File I/O (open/read/write/close)",
        "Process Creation (fork/exec/wait)",
        "Signal Handling",
        "Socket Programming (TCP/UDP)",
        "Multi-threading (pthreads/mutex/cond)"
    ],
    "Bit-level Hacks": [
        "Bit Manipulation (AND, OR, XOR, NOT)",
        "Endianness Detection & Conversion",
        "Compact Structs & Bitfields",
        "Fast Math with Bitshifts",
        "Masking and Flags"
    ],
    "R&D and Experimentation": [
        "Benchmarking cache-locality performance",
        "Comparing memory allocators (jemalloc vs glibc)",
        "Hypothesis testing for race condition isolation",
        "Profiling C code with perf and gprof",
        "Designing experiments for custom JIT compilers"
    ],
    "Systems Troubleshooting": [
        "Root Cause Analysis: Heisenbugs in pthreads",
        "Analyzing Core Dumps for Stack Corruption",
        "Debugging dangling pointers in complex graphs",
        "Isolating deadlocks in signal-safe code",
        "Memory leak tracing in long-running daemons"
    ],
    "Architectural Plan & Design": [
        "Designing Plugin Architectures with dlopen",
        "Planning high-concurrency event loops (epoll)",
        "Micro-kernel filesystem layout design",
        "Designing zero-copy network protocols",
        "Planning abstract hardware abstraction layers (HAL)"
    ],
    "C11 Memory Model & Concurrency": [
        "Atomic memory ordering (sequentially consistent vs relaxed)",
        "Implementing mutexes using atomic_compare_exchange",
        "Reasoning about happens-before relationships",
        "Fences and synchronization primitives",
        "Thread-local storage (thread_local) performance"
    ],
    "Security-Critical C (MISRA/CERT)": [
        "Eliminating recursion in safety-critical stacks",
        "Single-exit function patterns for auditability",
        "Deterministic memory allocation (No malloc after init)",
        "Hardening against Side-Channel Timing Attacks",
        "Formal proof patterns for buffer safety"
    ],
    "Low-Level Kernel/Embedded Logic": [
        "Writing interrupt service routines (ISR) in strict C",
        "MMU page table mapping logic",
        "Direct Memory Access (DMA) descriptor management",
        "Inline assembly integration standards",
        "Device driver state-machine design"
    ],
    "Mechanical Sympathy (Hardware-Mind)": [
        "Reasoning about Branch Prediction and Speculative Execution",
        "Cache-line alignment and False Sharing mitigation",
        "Memory barrier logic for non-coherent DMA",
        "Instruction-Level Parallelism (ILP) optimization logic",
        "Optimizing for NUMA (Non-Uniform Memory Access) topology"
    ],
    "C Code Archaeology": [
        "Interpreting 1989 K&R C intent for C11 modernization",
        "Deconstructing legacy 'Bit-Twiddling' hacks for logical parity",
        "Mapping original programmer intent in undocumented C logic",
        "Identifying 'Logical Rot' in 20-year-old subsystems",
        "Maintaining binary-level behavioral parity during refactoring"
    ],
    "Linking, Loading & ABI": [
        "Internal vs external linkage (static/extern) and identifier shadowing",
        "Reasoning about Static vs Dynamic linking trade-offs",
        "Shared Object versioning (soname) and symbol versioning",
        "Global Offset Table (GOT) and Procedure Linkage Table (PLT) logic",
        "Application Binary Interface (ABI) stability and padding"
    ],
    "Preprocessor & Metaprogramming": [
        "X-Macros for code generation and maintenance",
        "Generic selection (_Generic) for type-generic programming",
        "Variadic macros and preprocessor stringification logic",
        "Conditional compilation for cross-platform portability",
        "Advanced Preprocessor-based DSL (Domain Specific Languages)"
    ],
    "Advanced Tooling & Observability": [
        "Using eBPF to trace C function entry/exit in kernels",
        "Valgrind suppression logic and custom tool drivers",
        "LLVM Pass development for custom static analysis",
        "Reverse Debugging logic and checkpointing"
    ],
    "SIMD & Vectorization": [
        "Manual loop vectorization with SSE/AVX intrinsics",
        "Aligned vs unaligned vector loads and stores",
        "restrict-qualified pointers and auto-vectorization hints",
        "Horizontal reductions (sum/min/max) with SIMD lanes",
        "Portable data-parallel reductions via loop unrolling and restrict-qualified pointers"
    ],
    "Type System & Integer Semantics": [
        "Integer promotion and the usual arithmetic conversions",
        "Signed overflow (INT32-C) vs well-defined unsigned wraparound",
        "Compile-time invariants with _Static_assert",
        "Strict aliasing and effective types",
        "Implicit conversion hazards (the Essential Type Model)"
    ],
    "String & I/O Safety": [
        "Bounded string handling per STR31-C (snprintf, length checks)",
        "Format-string vulnerability prevention",
        "Safe parsing of untrusted input (strtol vs atoi)",
        "Null-termination guarantees and off-by-one analysis",
        "Buffered vs unbuffered I/O correctness (fflush, line buffering)"
    ],
    "Standard Library & Numerics": [
        "qsort/bsearch with correct comparator contracts",
        "memmove vs memcpy and overlapping-region rules",
        "IEEE 754 NaN/Inf handling and numerically stable summation",
        "<time.h> monotonic vs wall-clock reasoning",
        "Locale-independent parsing and formatting"
    ],
    # --- Verification-maximal task shapes: each squeezes crisp signal from the oracle ---
    "Diagnostic-Driven Repair": [
        "Repairing a -Wanalyzer-use-after-free from the diagnostic",
        "Fixing -Werror=stringop-overflow buffer writes",
        "Resolving an ASan heap-buffer-overflow report",
        "Correcting a UBSan signed-integer-overflow finding",
        "Repairing a -Wanalyzer-malloc-leak on an error path",
        "Eliminating -Werror=return-type and -Wimplicit-fallthrough"
    ],
    "Output Prediction & Execution Tracing": [
        "Predicting printf output involving pointer arithmetic",
        "Tracing the final state of a linked-list mutation",
        "Computing the return value of a recursive function",
        "Predicting sizeof and struct padding results",
        "Tracing control flow through nested loops and breaks",
        "Evaluating bitwise expressions to their exact result"
    ],
    "Behavior-Preserving Refactoring": [
        "Extracting a helper without changing observable behavior",
        "Replacing recursion with an output-equivalent iteration",
        "Loop transformations (unrolling/fusion) that preserve results",
        "Converting function-like macros to equivalent inline functions",
        "Swapping array for linked-list storage with stable I/O"
    ],
    "Undefined Behavior Cartography": [
        "Classifying signed overflow vs defined unsigned wraparound",
        "Detecting out-of-bounds and one-past-the-end pointer UB",
        "Identifying strict-aliasing violations",
        "Spotting use-of-uninitialized-value paths",
        "Diagnosing unsequenced modification (sequence-point) UB",
        "Distinguishing implementation-defined from undefined behavior"
    ]
}

def get_all_topics() -> List[str]:
    topics = []
    for category, subtopics in TOPIC_TREE.items():
        for sub in subtopics:
            topics.append(f"{category}: {sub}")
    return topics
