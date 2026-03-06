"""Add prompt_simple and prompt_standalone columns to layer0_task_prompts.csv."""

import csv
from pathlib import Path

CSV_PATH = Path(__file__).parent / "layer0_task_prompts.csv"

# Simple prompts - task only, no design decisions, no API names
SIMPLE = {
    "L0-001": "Create the directory structure for a C project called jane. It needs directories for public headers, source files (organized by component: test framework, data structures, hash, allocator, concurrency), tests mirroring the source layout, build output, and docs. Include a Makefile skeleton and README.",
    "L0-002": "Create a Makefile for the jane C project. It must support per-module compilation, test compilation, sanitizer builds, Valgrind test runs, incremental builds with dependency tracking, and cleaning. Adding a new module should require minimal Makefile edits.",
    "L0-003": "Create the common headers for the jane C project. Define fixed-width integer types, error code conventions, an assertion macro that prints location before aborting, compiler attribute macros, branch prediction hints, and a static assert wrapper. C11 standard.",
    "L0-010": "Build a test runner for the jane C project. It should register test functions by name, execute them, capture pass/fail/skip status, report results with file and line info, and isolate failures so one bad test does not block others. Must depend only on libc.",
    "L0-011": "Build an assertion macro library for the jane test framework. Provide type-safe assertions for integers, unsigned integers, pointers, strings, memory regions, floats with epsilon, hex values, and boolean conditions. Support both non-fatal and fatal modes.",
    "L0-012": "Add setup/teardown support to the jane test framework. Per-test setUp/tearDown that run before/after each test, and per-suite setup/teardown that run once. Teardown must run even after test failures.",
    "L0-013": "Add pluggable output formatters to the jane test framework. Support plain text (default), TAP (Test Anything Protocol), and JUnit XML. Selectable at runtime via function call or environment variable.",
    "L0-014": "Add optional memory tracking to the jane test framework. When enabled, track all malloc/calloc/realloc/free calls and report unfreed memory as test failures. Detect double-free and use-after-free via freed-block poisoning.",
    "L0-015": "Build the self-test suite for the jane test framework. It must exercise every assertion macro, every output formatter, the setup/teardown lifecycle, and the memory tracking. The framework tests itself.",
    "L0-020": "Implement a generic dynamic array for the jane C project. Fixed element size, geometric growth. Support push, pop, get, set, insert at index, remove at index, clear, and sort. Write tests.",
    "L0-021": "Implement a dynamic byte buffer for the jane C project. Support append, prepend, read with position tracking, peek, compact (reclaim consumed space), and reserve. Write tests.",
    "L0-022": "Implement a dynamic string for the jane C project. Null-terminated with O(1) length tracking. Support append, insert, replace, substring, trim, split, join, printf-style format append, find, compare, and duplicate. Write tests.",
    "L0-023": "Implement an intrusive singly linked list for the jane C project. The list node is embedded in the user struct. Support push front/back, pop front, remove, reverse, count, and iteration via macro. Write tests.",
    "L0-024": "Implement a ring buffer queue for the jane C project. Fixed-capacity circular buffer storing fixed-size elements. Support enqueue, dequeue, peek, full/empty checks. Write tests.",
    "L0-025": "Implement a binary heap for the jane C project. Array-backed, supporting both min-heap and max-heap via comparator. Support push, pop, peek, and heapify from existing array. Write tests.",
    "L0-026": "Implement an intrusive doubly linked list for the jane C project. Sentinel node design for O(1) removal without predecessor pointer. Support push/pop front/back, remove, splice, forward and reverse iteration. Write tests.",
    "L0-030": "Implement the XXH32 hash algorithm for the jane C project following the xxHash specification. Support one-shot hashing and streaming mode. Write tests using known test vectors.",
    "L0-031": "Implement the XXH64 hash algorithm for the jane C project following the xxHash specification. 64-bit variant. Support one-shot and streaming mode. Write tests using known test vectors.",
    "L0-032": "Implement the XXH3 hash family for the jane C project following the xxHash specification. Both 64-bit and 128-bit variants. Support one-shot and streaming. Include scalar fallback. Write tests using known test vectors.",
    "L0-033": "Implement CRC32 (IEEE polynomial) for the jane C project. Table-driven implementation. Support incremental and one-shot computation. Write tests using known test vectors.",
    "L0-034": "Build a cross-validation test suite for all jane hash functions using published test vectors. Verify streaming matches one-shot, aligned matches unaligned, and multiple seed values produce expected results.",
    "L0-040": "Implement a hash map for the jane C project. Open addressing with Robin Hood hashing. Arbitrary byte-sequence keys and values. Automatic resize on load factor thresholds. Support insert, lookup, delete, and iteration. Write tests.",
    "L0-041": "Implement a string-keyed hash map wrapper for the jane C project. Wraps the generic hash map, handles string duplication on insert and string comparison. Write tests.",
    "L0-050": "Implement an arena (bump) allocator for the jane C project. Allocate from large blocks by advancing a pointer. No individual frees -- free the entire arena at once. Support alignment and reset for reuse. Write tests.",
    "L0-051": "Implement a pool (slab) allocator for the jane C project. Fixed-size object allocation with O(1) alloc and free via embedded freelist. Write tests.",
    "L0-052": "Implement a general-purpose allocator for the jane C project. Route small allocations to size-class pools, medium to page-based allocation, large to mmap. Provide alloc/calloc/realloc/free/stats. Write tests.",
    "L0-053": "Build a stress test harness for the jane allocator. Test sequential bulk alloc/free, random interleaving, mixed size classes, realloc, alignment, arena reuse, and pool cycling. Measure fragmentation.",
    "L0-060": "Implement a structured logging module for the jane C project. Severity levels (TRACE through FATAL), configurable output sinks (stderr, file, callback), thread-safe, with source location in output. FATAL must abort. Write tests.",
    "L0-061": "Implement an INI file parser for the jane C project. Support sections, key-value pairs, comments, and quoted values. Callback-based API. Return line number on parse error. Write tests.",
    "L0-062": "Implement a command-line option parser for the jane C project. Support long and short options, options with values, boolean flags, positional arguments, and auto-generated usage text. Write tests.",
    "L0-063": "Implement high-resolution timer utilities for the jane C project. Monotonic clock for timing, wall clock for timestamps, a timer struct for elapsed measurement, sleep, and ISO 8601 formatting. Write tests.",
    "L0-064": "Implement a memory-mapped file I/O wrapper for the jane C project. Support read-only and read-write mapping of entire files, with sync for write maps. Write tests.",
    "L0-065": "Implement a performance counter framework for the jane C project. Track operation count, total time, min/max/mean/p50/p99 latency using reservoir sampling. Write tests.",
    "L0-066": "Implement signal handling utilities for the jane C project. Handle SIGINT/SIGTERM for graceful shutdown with cleanup callbacks. Handle crash signals by printing signal info before re-raising. POSIX only, no GNU extensions. Write tests.",
    "L0-070": "Implement a pthreads mutex wrapper for the jane C project. Error-checking mode in debug builds, normal mode in release. No recursive mutex support. Write tests.",
    "L0-071": "Implement a pthreads condition variable wrapper for the jane C project. Support wait, timed wait, signal, and broadcast. Write tests.",
    "L0-072": "Implement a pthreads thread wrapper for the jane C project. Support create, join, detach, self-identification, yield, and CPU count query. Write tests.",
    "L0-073": "Implement typed atomic operations for the jane C project wrapping C11 atomics. Explicit memory ordering on every operation. Support load, store, exchange, CAS, and fetch-add/sub for 32-bit, 64-bit, and pointer types. Write tests.",
    "L0-074": "Implement a bounded lock-free MPMC queue for the jane C project. Ring buffer with atomic coordination. Non-blocking enqueue and dequeue. Write tests with multiple producer and consumer threads.",
    "L0-075": "Implement a bounded lock-free SPSC queue for the jane C project. Optimized for the single-producer single-consumer case. Prevent false sharing with cache-line padding. Write tests.",
    "L0-076": "Implement a spinlock for the jane C project. Test-and-set with exponential backoff. Write tests under contention.",
    "L0-077": "Implement a reader-writer lock for the jane C project. Allow concurrent readers or a single exclusive writer. Writer-preferring policy to prevent writer starvation. Write tests.",
    "L0-078": "Implement epoch-based memory reclamation for the jane C project. Allow lock-free data structures to safely defer deallocation until all threads have passed an epoch boundary. Write tests.",
    "L0-079": "Implement a lock-free hash map for the jane C project. Concurrent insert, lookup, and delete. Use epoch-based reclamation for safe deletion. Support cooperative resize. Write tests under contention.",
    "L0-080": "Implement a fixed-size thread pool for the jane C project. Workers pull tasks from a shared queue. Support submit, wait-for-all, and graceful shutdown. Write tests.",
    "L0-081": "Implement a thread barrier for the jane C project. N threads block until all N arrive, then all proceed. Write tests with multiple phases.",
    "L0-082": "Build a comprehensive concurrency stress test suite for all jane primitives. Test every lock, queue, map, pool, barrier, and epoch under maximum contention for configurable duration. Must pass ThreadSanitizer, Helgrind, and ASan.",
}

# Standalone prompts - fully generic, no jane-specific context
STANDALONE = {
    "L0-001": "Create the directory structure for a C11 project. It needs directories for public headers, source files (organized by component: test framework, data structures, hash, allocator, concurrency), tests mirroring the source layout, build output, and docs. Include a Makefile skeleton and README.",
    "L0-002": "Create a Makefile for a C project. It must support per-module compilation, test compilation, sanitizer builds, Valgrind test runs, incremental builds with dependency tracking, and cleaning. Adding a new module should require minimal Makefile edits.",
    "L0-003": "Create common headers for a C project. Define fixed-width integer types, error code conventions, an assertion macro that prints location before aborting, compiler attribute macros, branch prediction hints, and a static assert wrapper. C11 standard.",
    "L0-010": "Build a test runner in C. It should register test functions by name, execute them, capture pass/fail/skip status, report results with file and line info, and isolate failures so one bad test does not block others. Must depend only on libc.",
    "L0-011": "Build an assertion macro library for a C test framework. Provide type-safe assertions for integers, unsigned integers, pointers, strings, memory regions, floats with epsilon, hex values, and boolean conditions. Support both non-fatal and fatal modes.",
    "L0-012": "Add setup/teardown support to a C test framework. Per-test setUp/tearDown that run before/after each test, and per-suite setup/teardown that run once. Teardown must run even after test failures.",
    "L0-013": "Add pluggable output formatters to a C test framework. Support plain text (default), TAP (Test Anything Protocol), and JUnit XML. Selectable at runtime via function call or environment variable.",
    "L0-014": "Add optional memory tracking to a C test framework. When enabled, track all malloc/calloc/realloc/free calls and report unfreed memory as test failures. Detect double-free and use-after-free via freed-block poisoning.",
    "L0-015": "Build the self-test suite for a C test framework. It must exercise every assertion macro, every output formatter, the setup/teardown lifecycle, and the memory tracking. The framework tests itself.",
    "L0-020": "Implement a generic dynamic array in C. Fixed element size, geometric growth. Support push, pop, get, set, insert at index, remove at index, clear, and sort. Write tests.",
    "L0-021": "Implement a dynamic byte buffer in C. Support append, prepend, read with position tracking, peek, compact (reclaim consumed space), and reserve. Write tests.",
    "L0-022": "Implement a dynamic string in C. Null-terminated with O(1) length tracking. Support append, insert, replace, substring, trim, split, join, printf-style format append, find, compare, and duplicate. Write tests.",
    "L0-023": "Implement an intrusive singly linked list in C. The list node is embedded in the user struct. Support push front/back, pop front, remove, reverse, count, and iteration via macro. Write tests.",
    "L0-024": "Implement a ring buffer queue in C. Fixed-capacity circular buffer storing fixed-size elements. Support enqueue, dequeue, peek, full/empty checks. Write tests.",
    "L0-025": "Implement a binary heap in C. Array-backed, supporting both min-heap and max-heap via comparator. Support push, pop, peek, and heapify from existing array. Write tests.",
    "L0-026": "Implement an intrusive doubly linked list in C. Sentinel node design for O(1) removal without predecessor pointer. Support push/pop front/back, remove, splice, forward and reverse iteration. Write tests.",
    "L0-030": "Implement the XXH32 hash algorithm in C following the xxHash specification. Support one-shot hashing and streaming mode. Write tests using known test vectors.",
    "L0-031": "Implement the XXH64 hash algorithm in C following the xxHash specification. 64-bit variant. Support one-shot and streaming mode. Write tests using known test vectors.",
    "L0-032": "Implement the XXH3 hash family in C following the xxHash specification. Both 64-bit and 128-bit variants. Support one-shot and streaming. Include scalar fallback. Write tests using known test vectors.",
    "L0-033": "Implement CRC32 (IEEE polynomial) in C. Table-driven implementation. Support incremental and one-shot computation. Write tests using known test vectors.",
    "L0-034": "Build a cross-validation test suite for hash functions (XXH32, XXH64, XXH3, CRC32) using published test vectors. Verify streaming matches one-shot, aligned matches unaligned, and multiple seed values produce expected results.",
    "L0-040": "Implement a hash map in C. Open addressing with Robin Hood hashing. Arbitrary byte-sequence keys and values. Automatic resize on load factor thresholds. Support insert, lookup, delete, and iteration. Write tests.",
    "L0-041": "Implement a string-keyed hash map wrapper in C. Wraps a generic hash map, handles string duplication on insert and string comparison. Write tests.",
    "L0-050": "Implement an arena (bump) allocator in C. Allocate from large blocks by advancing a pointer. No individual frees -- free the entire arena at once. Support alignment and reset for reuse. Write tests.",
    "L0-051": "Implement a pool (slab) allocator in C. Fixed-size object allocation with O(1) alloc and free via embedded freelist. Write tests.",
    "L0-052": "Implement a general-purpose allocator in C. Route small allocations to size-class pools, medium to page-based allocation, large to mmap. Provide alloc/calloc/realloc/free/stats. Write tests.",
    "L0-053": "Build a stress test harness for a C allocator. Test sequential bulk alloc/free, random interleaving, mixed size classes, realloc, alignment, arena reuse, and pool cycling. Measure fragmentation.",
    "L0-060": "Implement a structured logging module in C. Severity levels (TRACE through FATAL), configurable output sinks (stderr, file, callback), thread-safe, with source location in output. FATAL must abort. Write tests.",
    "L0-061": "Implement an INI file parser in C. Support sections, key-value pairs, comments, and quoted values. Callback-based API. Return line number on parse error. Write tests.",
    "L0-062": "Implement a command-line option parser in C. Support long and short options, options with values, boolean flags, positional arguments, and auto-generated usage text. Write tests.",
    "L0-063": "Implement high-resolution timer utilities in C. Monotonic clock for timing, wall clock for timestamps, a timer struct for elapsed measurement, sleep, and ISO 8601 formatting. Write tests.",
    "L0-064": "Implement a memory-mapped file I/O wrapper in C. Support read-only and read-write mapping of entire files, with sync for write maps. Write tests.",
    "L0-065": "Implement a performance counter framework in C. Track operation count, total time, min/max/mean/p50/p99 latency using reservoir sampling. Write tests.",
    "L0-066": "Implement signal handling utilities in C. Handle SIGINT/SIGTERM for graceful shutdown with cleanup callbacks. Handle crash signals by printing signal info before re-raising. POSIX only, no GNU extensions. Write tests.",
    "L0-070": "Implement a pthreads mutex wrapper in C. Error-checking mode in debug builds, normal mode in release. No recursive mutex support. Write tests.",
    "L0-071": "Implement a pthreads condition variable wrapper in C. Support wait, timed wait, signal, and broadcast. Write tests.",
    "L0-072": "Implement a pthreads thread wrapper in C. Support create, join, detach, self-identification, yield, and CPU count query. Write tests.",
    "L0-073": "Implement typed atomic operations in C wrapping C11 atomics. Explicit memory ordering on every operation. Support load, store, exchange, CAS, and fetch-add/sub for 32-bit, 64-bit, and pointer types. Write tests.",
    "L0-074": "Implement a bounded lock-free MPMC queue in C. Ring buffer with atomic coordination. Non-blocking enqueue and dequeue. Write tests with multiple producer and consumer threads.",
    "L0-075": "Implement a bounded lock-free SPSC queue in C. Optimized for the single-producer single-consumer case. Prevent false sharing with cache-line padding. Write tests.",
    "L0-076": "Implement a spinlock in C. Test-and-set with exponential backoff. Write tests under contention.",
    "L0-077": "Implement a reader-writer lock in C. Allow concurrent readers or a single exclusive writer. Writer-preferring policy to prevent writer starvation. Write tests.",
    "L0-078": "Implement epoch-based memory reclamation in C. Allow lock-free data structures to safely defer deallocation until all threads have passed an epoch boundary. Write tests.",
    "L0-079": "Implement a lock-free hash map in C. Concurrent insert, lookup, and delete. Use epoch-based reclamation for safe deletion. Support cooperative resize. Write tests under contention.",
    "L0-080": "Implement a fixed-size thread pool in C. Workers pull tasks from a shared queue. Support submit, wait-for-all, and graceful shutdown. Write tests.",
    "L0-081": "Implement a thread barrier in C. N threads block until all N arrive, then all proceed. Write tests with multiple phases.",
    "L0-082": "Build a comprehensive concurrency stress test suite for C concurrency primitives. Test every lock, queue, map, pool, barrier, and epoch under maximum contention for configurable duration. Must pass ThreadSanitizer, Helgrind, and ASan.",
}


def main():
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    task_ids = {r["task_id"] for r in rows}

    # Verify coverage for both dicts
    for label, prompts in [("simple", SIMPLE), ("standalone", STANDALONE)]:
        missing = [r["task_id"] for r in rows if r["task_id"] not in prompts]
        if missing:
            raise ValueError(f"Missing {label} prompts for: {missing}")

        extra = [k for k in prompts if k not in task_ids]
        if extra:
            raise ValueError(f"Extra {label} prompts for: {extra}")

    # Build fieldnames: base columns + prompt_simple + prompt_standalone
    base_fields = [f for f in rows[0].keys() if f not in ("prompt_simple", "prompt_standalone")]
    fieldnames = base_fields + ["prompt_simple", "prompt_standalone"]

    # Write updated CSV
    with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            row["prompt_simple"] = SIMPLE[row["task_id"]]
            row["prompt_standalone"] = STANDALONE[row["task_id"]]
            writer.writerow(row)

    print(f"Updated {len(rows)} rows with prompt_simple and prompt_standalone columns")

    standalone_lengths = [len(STANDALONE[r["task_id"]]) for r in rows]
    simple_lengths = [len(SIMPLE[r["task_id"]]) for r in rows]
    detailed_lengths = [len(r["prompt"]) for r in rows]
    print(f"Standalone: min={min(standalone_lengths)}, max={max(standalone_lengths)}, avg={sum(standalone_lengths) // len(standalone_lengths)}")
    print(f"Simple:     min={min(simple_lengths)}, max={max(simple_lengths)}, avg={sum(simple_lengths) // len(simple_lengths)}")
    print(f"Detailed:   min={min(detailed_lengths)}, max={max(detailed_lengths)}, avg={sum(detailed_lengths) // len(detailed_lengths)}")
    print(f"Compression (detailed/simple):     {sum(detailed_lengths) / sum(simple_lengths):.1f}x")
    print(f"Compression (detailed/standalone): {sum(detailed_lengths) / sum(standalone_lengths):.1f}x")


if __name__ == "__main__":
    main()
