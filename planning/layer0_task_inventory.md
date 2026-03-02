# Layer 0 Task Inventory: Jane's Foundation Layer

## Overview

This inventory covers every component, module, and task Jane must build to complete Layer 0 (Foundations). Layer 0 depends only on libc. Everything above -- storage (L1), text processing (L2), inference/training (L3), self-hosting (L4) -- depends on Layer 0 being solid. The test framework from this layer validates every subsequent layer.

**Target environment:** Air-gapped machine (1× RTX 5090 training + N× RTX 5060 inference, see `hardware_split_inference_training.md`) running Ubuntu Server 24.04 LTS. C11 standard (`-std=c11 -pedantic`). Compiled libraries (not header-only). Make as initial build system.

**Total estimated scope:** ~60-75K LOC across 5 build targets (test framework, data structures, hash functions, memory allocator, concurrency primitives).

**Validation baseline for every task:** Compile with `-Wall -Werror -std=c11 -pedantic`, pass ASan (`-fsanitize=address,undefined`), pass Valgrind (`valgrind --leak-check=full --error-exitcode=1`), zero warnings, zero leaks.

---

## Section 0: Project Scaffolding

These tasks establish the directory structure, build system, and shared headers before any implementation begins.

---

### L0-001: Establish project directory structure

- **Component:** scaffolding
- **Module:** project_layout
- **Description:** Create the canonical directory layout that all Layer 0 (and subsequent) modules follow. This is the physical structure on disk. Every module will live in this tree.
- **Key artifacts:**
  ```
  jane/
    include/           # Public headers (installed/exported)
      jane/            # Namespaced: #include "jane/array.h"
    src/               # Implementation .c files, organized by component
      test_framework/
      data_structures/
      hash/
      allocator/
      concurrency/
    tests/             # Test files, one per module
      test_framework/
      data_structures/
      hash/
      allocator/
      concurrency/
    build/             # Build output (gitignored)
    docs/              # API documentation and specs
    Makefile           # Top-level build system
    README.md          # Project overview
  ```
- **Dependencies:** None (first task)
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc directory layout (flat modules), Unity (src/tests split)
- **Validation criteria:** `ls` confirms all directories exist. Makefile skeleton compiles a trivial `main.c` that returns 0. Both `-fsanitize=address` and Valgrind report clean on the trivial binary.

---

### L0-002: Configure the build system (Makefile)

- **Component:** scaffolding
- **Module:** build_system
- **Description:** Create a Makefile that supports: per-module compilation, test compilation, sanitizer builds (`make SANITIZE=1`), Valgrind test runs (`make valgrind`), incremental builds, `make clean`, and dependency tracking via `-MMD -MP`. The Makefile must handle adding new modules with minimal boilerplate -- ideally a single line per new module.
- **Key targets:**
  - `make` / `make all` -- build all libraries
  - `make test` -- compile and run all tests
  - `make test-asan` -- compile with ASan+UBSan and run all tests
  - `make test-valgrind` -- run all tests under Valgrind
  - `make MODULE=array` -- build a single module
  - `make test-MODULE=array` -- test a single module
  - `make clean` -- remove all build artifacts
- **Dependencies:** L0-001
- **Difficulty:** Moderate
- **Blueprint reference:** tezc/sc CMakeLists.txt (per-module pattern), Unity Makefile, xxHash Makefile
- **Validation criteria:** Adding a new `.c/.h` pair and its test requires editing at most 2 lines in the Makefile. Parallel build (`make -j$(nproc)`) succeeds. Incremental rebuild after touching one `.c` file recompiles only that file and re-links.

---

### L0-003: Create common headers (types, error codes, platform abstraction)

- **Component:** scaffolding
- **Module:** common
- **Description:** Define the project-wide common headers that every module includes. This is the API contract baseline. Includes: fixed-width integer typedefs (via `<stdint.h>`), boolean type, return code conventions (success = 0, errors < 0), a common assertion macro that logs file/line before aborting, alignment macros, compiler attribute macros (`JANE_UNUSED`, `JANE_NORETURN`, `JANE_INLINE`, `JANE_LIKELY/UNLIKELY`), and platform detection (`JANE_LINUX`, `JANE_POSIX`).
- **Key functions/macros:**
  - `jane_common.h`: `JANE_OK`, `JANE_ERR`, `JANE_ERR_NOMEM`, `JANE_ERR_INVALID`, `JANE_ERR_OVERFLOW`, `JANE_ERR_NOT_FOUND`
  - `jane_assert(expr)` -- assert with file/line/function, calls `abort()`
  - `JANE_UNUSED`, `JANE_NORETURN`, `JANE_INLINE`, `JANE_ALIGNOF`, `JANE_ALIGNAS`
  - `JANE_LIKELY(x)`, `JANE_UNLIKELY(x)` -- branch prediction hints
  - `jane_static_assert(expr, msg)` -- wraps `_Static_assert`
- **Dependencies:** L0-001, L0-002
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `sc_lib.h`, mimalloc `mimalloc-types.h`, Concurrency Kit `ck_cc.h`
- **Validation criteria:** A test file includes `jane_common.h`, uses every macro and error code, compiles cleanly with `-Wall -Werror -pedantic`. Static assertions fire at compile time for deliberately invalid cases. The assertion macro prints file, line, and function name before aborting.

---

## Section 1: Test Framework

The test framework must be the first real component built because everything else needs tests. It must be able to test itself (the self-testing property from Unity). This is the most critical Layer 0 component.

---

### L0-010: Test runner core -- registration, execution, and reporting

- **Component:** test_framework
- **Module:** test_runner
- **Description:** Build the core test runner that discovers, registers, executes, and reports on test functions. Each test is a function pointer registered with a name string. The runner executes all registered tests, captures pass/fail/skip status, and prints a summary. Test isolation: each test runs with its own setup/teardown if provided. Failure in one test does not prevent other tests from running. Output format should be human-readable with clear pass/fail indicators, test name, file, and line number.
- **Key functions/APIs:**
  - `jane_test_run_all(void)` -- run all registered tests, return exit code
  - `jane_test_register(const char *name, void (*test_fn)(void))` -- register a test
  - `jane_test_suite_begin(const char *suite_name)` -- begin a named test suite
  - `jane_test_suite_end(void)` -- end current suite and print suite summary
  - `JANE_TEST(name)` -- macro to declare and auto-register a test function
  - `JANE_TEST_SUITE(name)` -- macro for test suite declaration
  - Internal: test result counters (pass, fail, skip, total), failure detail storage
- **Dependencies:** L0-003
- **Difficulty:** Moderate
- **Blueprint reference:** Unity `unity.c` (test runner core), Unity `unity_internals.h` (data structures)
- **Validation criteria:** A test file with 5 tests (3 pass, 1 fail, 1 skip) produces correct summary output. Exit code is 0 when all tests pass, nonzero when any test fails. The framework compiles and runs without any other Layer 0 components (depends only on libc).

---

### L0-011: Assertion macros -- equality, comparison, string, pointer, memory

- **Component:** test_framework
- **Module:** test_assertions
- **Description:** Build the full assertion macro library. Each assertion macro takes an expression, evaluates it, and on failure records the file, line, expected value, actual value, and a human-readable message. Failures are reported but do not halt the current test (non-fatal assertions by default), with an option for fatal assertions that abort the current test. Type-safe: separate macros for integers, unsigned integers, pointers, strings, floats (with epsilon), booleans, hex values, and memory regions.
- **Key functions/macros:**
  - `JANE_ASSERT_TRUE(condition)` / `JANE_ASSERT_FALSE(condition)`
  - `JANE_ASSERT_EQ_INT(expected, actual)` / `JANE_ASSERT_NE_INT(a, b)`
  - `JANE_ASSERT_EQ_UINT(expected, actual)`
  - `JANE_ASSERT_EQ_PTR(expected, actual)` / `JANE_ASSERT_NULL(ptr)` / `JANE_ASSERT_NOT_NULL(ptr)`
  - `JANE_ASSERT_EQ_STR(expected, actual)` / `JANE_ASSERT_NE_STR(a, b)`
  - `JANE_ASSERT_EQ_MEM(expected, actual, len)` -- byte-by-byte memory comparison
  - `JANE_ASSERT_EQ_FLOAT(expected, actual, epsilon)`
  - `JANE_ASSERT_EQ_HEX(expected, actual)` -- prints values in hex
  - `JANE_ASSERT_LT(a, b)` / `JANE_ASSERT_LE(a, b)` / `JANE_ASSERT_GT(a, b)` / `JANE_ASSERT_GE(a, b)`
  - `JANE_ASSERT_FATAL(condition)` -- halts current test on failure (via `longjmp`)
  - `JANE_SKIP(message)` -- skip current test with reason
- **Dependencies:** L0-010
- **Difficulty:** Moderate
- **Blueprint reference:** Unity `unity.h` (assertion macros), Unity `unity.c` (type-specific formatting)
- **Validation criteria:** Each assertion macro is tested for both pass and fail cases. Failed assertions print the expected and actual values in the correct type format (decimal for int, hex for HEX, quoted for strings). Fatal assertions halt the test but allow subsequent tests to run. String assertions handle NULL inputs without crashing.

---

### L0-012: Setup/teardown and test fixtures

- **Component:** test_framework
- **Module:** test_fixtures
- **Description:** Add setup/teardown support. Each test suite can register `setUp` and `tearDown` function pointers that run before/after each test in the suite. Additionally, support suite-level `suiteSetUp` and `suiteTearDown` that run once per suite. This enables fixture-based testing where tests share common initialization (e.g., allocating a data structure, opening a file).
- **Key functions/APIs:**
  - `jane_test_set_setup(void (*setUp)(void))` -- register per-test setup
  - `jane_test_set_teardown(void (*tearDown)(void))` -- register per-test teardown
  - `jane_test_set_suite_setup(void (*suiteSetUp)(void))` -- one-time suite init
  - `jane_test_set_suite_teardown(void (*suiteTearDown)(void))` -- one-time suite cleanup
  - Fixtures ensure teardown runs even when a test fails (via `longjmp`-based recovery from fatal assertions)
- **Dependencies:** L0-010, L0-011
- **Difficulty:** Moderate
- **Blueprint reference:** Unity `unity_fixture.c/h` (fixture lifecycle)
- **Validation criteria:** A test suite with setUp/tearDown confirms setUp runs before each test and tearDown runs after each test (including after failures). Suite setup/teardown runs exactly once. Teardown runs even after fatal assertion failures.

---

### L0-013: Test output formatters (TAP, JUnit XML, plain text)

- **Component:** test_framework
- **Module:** test_output
- **Description:** Add pluggable output formatters. The default is plain text (human-readable). Add TAP (Test Anything Protocol) for machine-readable piping. Add JUnit XML for integration with CI tools (future use). The formatter is selected at runtime via a function call or environment variable (`JANE_TEST_OUTPUT=tap|xml|text`).
- **Key functions/APIs:**
  - `jane_test_set_output(enum jane_test_format fmt)` -- set output format
  - `enum jane_test_format { JANE_TEST_FMT_TEXT, JANE_TEST_FMT_TAP, JANE_TEST_FMT_XML }`
  - Internal: `jane_test_formatter` struct with function pointers for `begin`, `test_start`, `test_end`, `suite_start`, `suite_end`, `summary`
- **Dependencies:** L0-010, L0-011
- **Difficulty:** Easy
- **Blueprint reference:** Unity output configuration, TAP specification (testanything.org)
- **Validation criteria:** Same test suite produces correct output in all three formats. TAP output parses as valid TAP. XML output is well-formed XML. Text output is the default when no format is specified.

---

### L0-014: Memory tracking and leak detection in tests

- **Component:** test_framework
- **Module:** test_memory
- **Description:** Add optional memory tracking to the test framework. When enabled, wraps `malloc`/`calloc`/`realloc`/`free` with tracking versions that record allocations and deallocations. At the end of each test, reports any unfreed memory as a test failure. This provides fast in-process leak detection (complementing but not replacing ASan/Valgrind). Also detects double-free and use of freed memory via a simple freed-block poisoning scheme (fill freed blocks with a pattern like `0xDE`).
- **Key functions/APIs:**
  - `jane_test_enable_memory_tracking(void)` / `jane_test_disable_memory_tracking(void)`
  - `jane_test_malloc(size_t size)` / `jane_test_calloc(count, size)` / `jane_test_realloc(ptr, size)` / `jane_test_free(ptr)`
  - `JANE_TEST_MALLOC(size)` -- macro that redirects `malloc` when tracking is enabled
  - `jane_test_memory_report(void)` -- print allocation summary, return unfreed count
  - Internal: allocation list (linked list of {ptr, size, file, line} records)
- **Dependencies:** L0-010, L0-011
- **Difficulty:** Moderate
- **Blueprint reference:** Unity `unity_memory.c/h`, Writing Solid Code (Maguire) debug malloc chapter
- **Validation criteria:** A test that allocates memory without freeing it is flagged as a leak. A test that double-frees triggers a clear error. The tracking overhead is acceptable (< 2x slowdown vs. untracked). The tracker itself has no leaks (verified by Valgrind).

---

### L0-015: Self-test suite for the test framework

- **Component:** test_framework
- **Module:** test_self_test
- **Description:** The test framework must test itself. Build a comprehensive self-test suite that exercises every assertion macro, every output formatter, setup/teardown lifecycle, memory tracking, and error recovery. This is the final validation of the test framework -- if the self-test passes, the framework is ready for use by all other components.
- **Key test cases:**
  - Every assertion macro passes when it should and fails when it should
  - Failed assertions produce correct file/line/value output
  - Fatal assertions halt the test but not the suite
  - Setup runs before each test; teardown runs after each test (including after failures)
  - Suite setup runs once before all tests; suite teardown runs once after all tests
  - Memory tracking catches leaks, double-frees, and use-after-free
  - TAP, XML, and text formatters produce correct output
  - Zero tests registered produces correct empty summary
  - Exactly one test registered works correctly
  - Test names with special characters are handled correctly
- **Dependencies:** L0-010, L0-011, L0-012, L0-013, L0-014
- **Difficulty:** Moderate
- **Blueprint reference:** Unity self-test suite (`test/`)
- **Validation criteria:** All self-tests pass. The self-test suite itself passes ASan and Valgrind clean. The self-test exercises every public API of the test framework at least once.

---

## Section 2: Data Structures Library (Dependency Order)

Each module is a standalone `.h/.c` pair with its own test file. The ordering below respects dependencies -- modules that depend on others come later. Each module follows the tezc/sc pattern: standalone, independently testable, minimal dependencies.

### Phase 2A: Foundation Data Structures (no custom hash or allocator needed)

---

### L0-020: Dynamic array

- **Component:** data_structures
- **Module:** array
- **Description:** Generic dynamic array with geometric growth (factor 2). Stores elements of a fixed size set at creation. Supports push, pop, get, set, insert at index, remove at index, clear, resize, and iteration. The array owns its memory and frees it on destroy. All operations are bounds-checked in debug builds.
- **Key functions/APIs:**
  - `jane_array_create(size_t elem_size, size_t initial_capacity)` -- returns `jane_array *`
  - `jane_array_destroy(jane_array *a)` -- free all memory
  - `jane_array_push(jane_array *a, const void *elem)` -- append, grow if needed
  - `jane_array_pop(jane_array *a, void *out)` -- remove last, copy to out
  - `jane_array_get(const jane_array *a, size_t index)` -- returns `void *` to element
  - `jane_array_set(jane_array *a, size_t index, const void *elem)` -- overwrite element
  - `jane_array_insert(jane_array *a, size_t index, const void *elem)` -- insert, shift right
  - `jane_array_remove(jane_array *a, size_t index)` -- remove, shift left
  - `jane_array_count(const jane_array *a)` -- current element count
  - `jane_array_capacity(const jane_array *a)` -- current capacity
  - `jane_array_clear(jane_array *a)` -- reset count to 0 without freeing
  - `jane_array_sort(jane_array *a, int (*cmp)(const void *, const void *))` -- in-place sort
- **Dependencies:** L0-003, L0-015 (test framework complete)
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `array/` module, Crafting Interpreters `memory.c` (geometric growth)
- **Validation criteria:** Push 10,000 elements, verify all are retrievable. Insert/remove at arbitrary indices maintains order. Growth factor is exactly 2x. Destroy frees all memory (Valgrind clean). Sort produces a correctly ordered array.

---

### L0-021: Dynamic byte buffer

- **Component:** data_structures
- **Module:** buffer
- **Description:** Byte buffer for accumulating raw bytes. Supports append, prepend, read, write at offset, compact (remove consumed bytes from front), and reserve. Used for I/O buffering, message assembly, and serialization. The buffer tracks both a read position and a write position.
- **Key functions/APIs:**
  - `jane_buf_create(size_t initial_capacity)` -- returns `jane_buf *`
  - `jane_buf_destroy(jane_buf *b)`
  - `jane_buf_append(jane_buf *b, const void *data, size_t len)` -- append bytes
  - `jane_buf_prepend(jane_buf *b, const void *data, size_t len)` -- prepend bytes
  - `jane_buf_read(jane_buf *b, void *out, size_t len)` -- read from read position, advance
  - `jane_buf_peek(const jane_buf *b, size_t offset, size_t len)` -- peek without advancing
  - `jane_buf_compact(jane_buf *b)` -- shift remaining data to front, reclaim consumed space
  - `jane_buf_reserve(jane_buf *b, size_t additional)` -- ensure capacity for additional bytes
  - `jane_buf_clear(jane_buf *b)` -- reset read/write positions
  - `jane_buf_data(const jane_buf *b)` -- raw pointer to buffer contents
  - `jane_buf_len(const jane_buf *b)` -- bytes available for reading
  - `jane_buf_capacity(const jane_buf *b)` -- total allocated capacity
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `buf/` module, cmark `buffer.c`
- **Validation criteria:** Append + read cycle works correctly. Compact reclaims space. Buffer grows correctly under repeated appends. Zero-length operations are no-ops. Valgrind clean.

---

### L0-022: Dynamic string

- **Component:** data_structures
- **Module:** string
- **Description:** Null-terminated dynamic string with length tracking. Stores both the length and the null terminator, so `strlen()` is O(1) and the string is always C-compatible. Supports append, insert, replace, substring, trim, split, join, format (printf-style), compare, and search. All operations maintain the null terminator invariant.
- **Key functions/APIs:**
  - `jane_str_create(const char *init)` -- create from C string (or `jane_str_create_empty()`)
  - `jane_str_destroy(jane_str *s)`
  - `jane_str_append(jane_str *s, const char *suffix)` -- append C string
  - `jane_str_append_n(jane_str *s, const char *data, size_t len)` -- append N bytes
  - `jane_str_append_fmt(jane_str *s, const char *fmt, ...)` -- printf-style append
  - `jane_str_insert(jane_str *s, size_t pos, const char *text)` -- insert at position
  - `jane_str_replace(jane_str *s, const char *find, const char *replace)` -- first occurrence
  - `jane_str_replace_all(jane_str *s, const char *find, const char *replace)` -- all occurrences
  - `jane_str_substr(const jane_str *s, size_t start, size_t len)` -- returns new `jane_str *`
  - `jane_str_trim(jane_str *s)` -- trim whitespace from both ends
  - `jane_str_split(const jane_str *s, const char *delim, size_t *count)` -- returns `jane_str **`
  - `jane_str_join(const jane_str **parts, size_t count, const char *delim)` -- returns `jane_str *`
  - `jane_str_find(const jane_str *s, const char *needle)` -- returns index or -1
  - `jane_str_cmp(const jane_str *a, const jane_str *b)` -- strcmp-like
  - `jane_str_eq(const jane_str *a, const jane_str *b)` -- boolean equality
  - `jane_str_cstr(const jane_str *s)` -- returns `const char *` (null-terminated)
  - `jane_str_len(const jane_str *s)` -- O(1) length
  - `jane_str_dup(const jane_str *s)` -- deep copy
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Moderate
- **Blueprint reference:** tezc/sc `str/` module, sds (antirez/sds from gguf-tools), cmark `buffer.c`
- **Validation criteria:** All string operations maintain null-terminator invariant. Format append produces correct output for %d, %s, %f, %zu. Replace handles overlapping patterns. Split/join round-trips correctly. Empty string operations do not crash. Valgrind clean.

---

### L0-023: Singly linked list

- **Component:** data_structures
- **Module:** linked_list
- **Description:** Intrusive singly linked list. The list node is embedded in the user struct (intrusive design), avoiding separate allocation per node. Supports push front, push back, pop front, remove by node, iterate, count, and reverse. The intrusive design means zero overhead per element beyond the `next` pointer.
- **Key functions/APIs:**
  - `struct jane_list_node { struct jane_list_node *next; }` -- embedded in user struct
  - `struct jane_list { struct jane_list_node *head; struct jane_list_node *tail; size_t count; }`
  - `jane_list_init(jane_list *list)` -- initialize empty list
  - `jane_list_push_front(jane_list *list, jane_list_node *node)`
  - `jane_list_push_back(jane_list *list, jane_list_node *node)`
  - `jane_list_pop_front(jane_list *list)` -- returns `jane_list_node *`
  - `jane_list_remove(jane_list *list, jane_list_node *node, jane_list_node *prev)` -- remove given predecessor
  - `jane_list_count(const jane_list *list)` -- O(1)
  - `jane_list_is_empty(const jane_list *list)` -- boolean
  - `jane_list_reverse(jane_list *list)` -- in-place reverse
  - `JANE_LIST_FOREACH(list, node)` -- iteration macro
  - `JANE_LIST_ENTRY(node, type, member)` -- container_of macro to get user struct from node
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `list/` module, Linux kernel `list.h` (intrusive design)
- **Validation criteria:** Push 1,000 elements, iterate and verify order. Pop front returns elements in FIFO order. Remove from middle maintains list integrity. Reverse produces correct order. Empty list operations do not crash. No memory leaks (intrusive list does not own memory -- the test must allocate/free the nodes).

---

### L0-024: Ring buffer queue

- **Component:** data_structures
- **Module:** queue
- **Description:** Fixed-capacity ring buffer (circular buffer) queue. Stores elements of fixed size. Supports enqueue (add to back), dequeue (remove from front), peek (look at front without removing), full/empty checks. Grows by doubling when full (or alternatively, returns an error on full -- configurable at creation). Thread-safe variant deferred to concurrency section.
- **Key functions/APIs:**
  - `jane_queue_create(size_t elem_size, size_t capacity)` -- returns `jane_queue *`
  - `jane_queue_destroy(jane_queue *q)`
  - `jane_queue_enqueue(jane_queue *q, const void *elem)` -- add to back; grows or returns error
  - `jane_queue_dequeue(jane_queue *q, void *out)` -- remove from front, copy to out
  - `jane_queue_peek(const jane_queue *q)` -- returns `const void *` to front element
  - `jane_queue_count(const jane_queue *q)` -- current element count
  - `jane_queue_capacity(const jane_queue *q)` -- current capacity
  - `jane_queue_is_full(const jane_queue *q)` -- boolean
  - `jane_queue_is_empty(const jane_queue *q)` -- boolean
  - `jane_queue_clear(jane_queue *q)` -- reset without freeing
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `queue/` module
- **Validation criteria:** Enqueue/dequeue cycle of 10,000 elements works correctly. Ring buffer wraps around correctly (enqueue N, dequeue N/2, enqueue N again -- verifies wrap). Full queue either grows or returns error per config. Empty dequeue returns error. Valgrind clean.

---

### L0-025: Binary heap (min-heap and max-heap)

- **Component:** data_structures
- **Module:** heap
- **Description:** Array-backed binary heap supporting both min-heap and max-heap modes (selected at creation via comparator). Supports push, pop (extract min/max), peek, and heapify from an existing array. Used for priority queues and scheduling.
- **Key functions/APIs:**
  - `jane_heap_create(size_t elem_size, size_t initial_capacity, int (*cmp)(const void *, const void *))` -- returns `jane_heap *`
  - `jane_heap_destroy(jane_heap *h)`
  - `jane_heap_push(jane_heap *h, const void *elem)` -- insert and bubble up
  - `jane_heap_pop(jane_heap *h, void *out)` -- extract root, copy to out, re-heapify
  - `jane_heap_peek(const jane_heap *h)` -- returns `const void *` to root
  - `jane_heap_count(const jane_heap *h)` -- current element count
  - `jane_heap_is_empty(const jane_heap *h)` -- boolean
  - `jane_heap_heapify(jane_heap *h, const void *data, size_t count)` -- build heap from array, O(n)
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `heap/` module
- **Validation criteria:** Min-heap pops elements in ascending order. Max-heap pops in descending order. Push 10,000 random integers, pop all -- verifies correct order. Heapify from array produces valid heap. Single-element and empty heap operations work correctly. Valgrind clean.

---

### L0-026: Doubly linked list

- **Component:** data_structures
- **Module:** dlist
- **Description:** Intrusive doubly linked list. Enables O(1) removal without needing a predecessor pointer (unlike the singly linked variant). Supports push front, push back, pop front, pop back, remove by node (O(1) given the node), iterate forward and backward, splice (merge two lists), and count.
- **Key functions/APIs:**
  - `struct jane_dlist_node { struct jane_dlist_node *prev, *next; }` -- embedded in user struct
  - `struct jane_dlist { jane_dlist_node head; size_t count; }` -- sentinel node design
  - `jane_dlist_init(jane_dlist *list)` -- initialize with sentinel
  - `jane_dlist_push_front(jane_dlist *list, jane_dlist_node *node)`
  - `jane_dlist_push_back(jane_dlist *list, jane_dlist_node *node)`
  - `jane_dlist_pop_front(jane_dlist *list)` -- returns `jane_dlist_node *`
  - `jane_dlist_pop_back(jane_dlist *list)` -- returns `jane_dlist_node *`
  - `jane_dlist_remove(jane_dlist_node *node)` -- O(1) unlink
  - `jane_dlist_is_empty(const jane_dlist *list)` -- boolean
  - `jane_dlist_count(const jane_dlist *list)` -- O(1)
  - `jane_dlist_splice(jane_dlist *dst, jane_dlist *src)` -- move all from src to end of dst
  - `JANE_DLIST_FOREACH(list, node)` -- forward iteration macro
  - `JANE_DLIST_FOREACH_REVERSE(list, node)` -- backward iteration macro
  - `JANE_DLIST_ENTRY(node, type, member)` -- container_of macro
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `list/` module (doubly linked variant), Linux kernel `list.h`
- **Validation criteria:** All list operations maintain link integrity (forward and backward traversals produce consistent results). Remove from middle, front, and back all work. Splice transfers all elements. Sentinel design means no NULL checks in traversal. Valgrind clean.

---

## Section 3: Hash Functions

Hash functions must be built before the hash map, because the hash map depends on them for key hashing. xxHash is the blueprint.

---

### L0-030: XXH32 -- 32-bit hash function

- **Component:** hash
- **Module:** xxh32
- **Description:** Implement the XXH32 hash algorithm following the formal specification in xxHash's `doc/xxhash_spec.md`. This is a non-cryptographic hash optimized for speed. Must handle: arbitrary-length input, streaming mode (update/digest), seed parameter, and alignment-independent operation.
- **Key functions/APIs:**
  - `uint32_t jane_xxh32(const void *input, size_t len, uint32_t seed)` -- one-shot hash
  - `jane_xxh32_state *jane_xxh32_create(void)` -- create streaming state
  - `void jane_xxh32_destroy(jane_xxh32_state *state)`
  - `int jane_xxh32_reset(jane_xxh32_state *state, uint32_t seed)` -- reset state with seed
  - `int jane_xxh32_update(jane_xxh32_state *state, const void *input, size_t len)` -- feed data
  - `uint32_t jane_xxh32_digest(const jane_xxh32_state *state)` -- finalize and return hash
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Moderate
- **Blueprint reference:** xxHash `xxhash.h` (API), `doc/xxhash_spec.md` (algorithm spec)
- **Validation criteria:** Produces identical output to the reference xxHash implementation for the same inputs and seeds. Known test vectors from the xxHash spec all match. Streaming mode (multiple updates) produces the same hash as one-shot mode for the same input. Empty input produces a valid hash. ASan and Valgrind clean.

---

### L0-031: XXH64 -- 64-bit hash function

- **Component:** hash
- **Module:** xxh64
- **Description:** Implement the XXH64 hash algorithm following the formal specification. Uses 64-bit arithmetic for better performance on 64-bit platforms and wider hash output. Same API pattern as XXH32 but with 64-bit types.
- **Key functions/APIs:**
  - `uint64_t jane_xxh64(const void *input, size_t len, uint64_t seed)` -- one-shot hash
  - `jane_xxh64_state *jane_xxh64_create(void)` -- create streaming state
  - `void jane_xxh64_destroy(jane_xxh64_state *state)`
  - `int jane_xxh64_reset(jane_xxh64_state *state, uint64_t seed)` -- reset state with seed
  - `int jane_xxh64_update(jane_xxh64_state *state, const void *input, size_t len)` -- feed data
  - `uint64_t jane_xxh64_digest(const jane_xxh64_state *state)` -- finalize and return hash
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Moderate
- **Blueprint reference:** xxHash `xxhash.h` (API), `doc/xxhash_spec.md` (algorithm spec)
- **Validation criteria:** Matches reference xxHash implementation on all test vectors. Streaming and one-shot modes agree. Handles unaligned input correctly. Performance is within 2x of the reference C implementation. ASan and Valgrind clean.

---

### L0-032: XXH3 -- 128-bit / 64-bit high-performance hash

- **Component:** hash
- **Module:** xxh3
- **Description:** Implement the XXH3 algorithm family (both 64-bit and 128-bit variants). XXH3 is the most modern xxHash variant, optimized for both short and long inputs. Uses vectorized operations where available (SSE2/AVX2 on x86-64). This is the primary hash function for content-addressable storage and integrity checks. The implementation should include a scalar fallback and optionally SSE2 acceleration.
- **Key functions/APIs:**
  - `uint64_t jane_xxh3_64(const void *input, size_t len, uint64_t seed)` -- 64-bit one-shot
  - `jane_xxh128_t jane_xxh3_128(const void *input, size_t len, uint64_t seed)` -- 128-bit one-shot
  - `jane_xxh3_state *jane_xxh3_create(void)` -- streaming state (128-bit)
  - `void jane_xxh3_destroy(jane_xxh3_state *state)`
  - `int jane_xxh3_reset(jane_xxh3_state *state, uint64_t seed)`
  - `int jane_xxh3_update(jane_xxh3_state *state, const void *input, size_t len)`
  - `uint64_t jane_xxh3_64_digest(const jane_xxh3_state *state)` -- finalize 64-bit
  - `jane_xxh128_t jane_xxh3_128_digest(const jane_xxh3_state *state)` -- finalize 128-bit
  - `jane_xxh128_t` -- struct `{ uint64_t low64; uint64_t high64; }`
- **Dependencies:** L0-003, L0-015, L0-030 (shares internal primitives), L0-031
- **Difficulty:** Hard
- **Blueprint reference:** xxHash `xxhash.h` (API), `doc/xxhash_spec.md` (algorithm spec), `xxh_x86dispatch.c/h` (SIMD dispatch)
- **Validation criteria:** Matches reference xxHash for all test vectors (both 64-bit and 128-bit). Scalar fallback produces correct results. Optional SSE2 path produces identical results to scalar. Short inputs (0-240 bytes) and long inputs (> 240 bytes) both handled correctly. Streaming/one-shot agreement. ASan and Valgrind clean.

---

### L0-033: CRC32 utility

- **Component:** hash
- **Module:** crc32
- **Description:** CRC32 implementation (IEEE polynomial) for data integrity checks. Not a general-purpose hash (use xxHash for that), but needed for file integrity verification and compatibility with existing formats (ZIP, gzip, PNG). Table-driven implementation for performance.
- **Key functions/APIs:**
  - `uint32_t jane_crc32(uint32_t crc, const void *data, size_t len)` -- incremental CRC32
  - `uint32_t jane_crc32_final(uint32_t crc)` -- finalize (XOR invert)
  - `uint32_t jane_crc32_compute(const void *data, size_t len)` -- one-shot convenience
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `crc32/` module, miniz CRC32 implementation
- **Validation criteria:** Matches known CRC32 test vectors (e.g., CRC32("123456789") = 0xCBF43926). Incremental computation (multiple calls) produces same result as one-shot. Empty input produces CRC32 of 0. ASan and Valgrind clean.

---

### L0-034: Hash function test suite with known test vectors

- **Component:** hash
- **Module:** hash_test_vectors
- **Description:** Comprehensive test suite that validates all hash functions against published test vectors. This is separate from the per-module tests because it serves as the cross-validation suite. Includes: edge cases (empty input, single byte, input at algorithm stride boundaries), known collision pairs (for XXH32), endianness verification, and performance benchmarks (cycles/byte for reference).
- **Key test cases:**
  - All xxHash official test vectors (from spec document)
  - Incrementally hashed input (1 byte at a time) matches one-shot
  - Aligned vs. unaligned input produces identical results
  - All seed values {0, 1, UINT32_MAX, UINT64_MAX} produce expected results
  - CRC32 IEEE test vectors
  - Large input (1MB+) streaming hash matches one-shot
  - Basic throughput measurement (MB/s on known hardware)
- **Dependencies:** L0-030, L0-031, L0-032, L0-033
- **Difficulty:** Moderate
- **Blueprint reference:** xxHash test suite, xxHash spec test vectors
- **Validation criteria:** All test vectors pass. Streaming/one-shot agreement verified for each hash. No memory issues under ASan/Valgrind.

---

## Section 4: Hash Map (depends on hash functions)

---

### L0-040: Hash map -- open addressing with robin hood hashing

- **Component:** data_structures
- **Module:** map
- **Description:** General-purpose hash map using open addressing with Robin Hood hashing (reduces variance in probe lengths). Keys are arbitrary byte sequences (not just strings). Values are arbitrary byte sequences. Supports insert, lookup, delete, iterate, resize, and clear. Load factor threshold triggers automatic resize. The map uses jane_xxh64 as its hash function.
- **Key functions/APIs:**
  - `jane_map_create(size_t key_size, size_t value_size, size_t initial_capacity)` -- returns `jane_map *`
  - `jane_map_destroy(jane_map *m)` -- free all memory
  - `jane_map_put(jane_map *m, const void *key, const void *value)` -- insert or update; returns previous value existed
  - `jane_map_get(const jane_map *m, const void *key)` -- returns `const void *` to value, or NULL
  - `jane_map_remove(jane_map *m, const void *key)` -- remove entry; returns 0 on success
  - `jane_map_contains(const jane_map *m, const void *key)` -- boolean
  - `jane_map_count(const jane_map *m)` -- number of entries
  - `jane_map_clear(jane_map *m)` -- remove all entries without freeing the table
  - `jane_map_iter_init(jane_map_iter *iter, const jane_map *m)` -- initialize iterator
  - `int jane_map_iter_next(jane_map_iter *iter, const void **key, const void **value)` -- advance
  - Internal: `jane_map_resize(jane_map *m, size_t new_capacity)` -- rehash all entries
  - Load factor threshold: 0.75 (grow), 0.25 (shrink)
- **Dependencies:** L0-003, L0-015, L0-031 (xxh64 for hashing)
- **Difficulty:** Moderate
- **Blueprint reference:** tezc/sc `map/` module, Crafting Interpreters hash table (open addressing + linear probing), qlibc hash table
- **Validation criteria:** Insert 100,000 entries, all retrievable. Delete entries and verify removal. Iteration visits every entry exactly once. Resize preserves all entries. Collision handling works (insert keys that hash to the same bucket). Load factor stays between thresholds. Memory overhead per entry is reasonable (< 2x key+value size). Valgrind clean.

---

### L0-041: String-keyed hash map convenience wrapper

- **Component:** data_structures
- **Module:** str_map
- **Description:** Convenience wrapper around `jane_map` specialized for null-terminated string keys. Handles string duplication on insert (the map owns copies of key strings) and string comparison. This is the most common hash map use case and deserves ergonomic API support.
- **Key functions/APIs:**
  - `jane_str_map_create(size_t value_size, size_t initial_capacity)` -- returns `jane_str_map *`
  - `jane_str_map_destroy(jane_str_map *m)` -- free table and all key copies
  - `jane_str_map_put(jane_str_map *m, const char *key, const void *value)` -- strdup key, insert
  - `jane_str_map_get(const jane_str_map *m, const char *key)` -- returns `const void *` to value
  - `jane_str_map_remove(jane_str_map *m, const char *key)` -- remove and free key copy
  - `jane_str_map_contains(const jane_str_map *m, const char *key)` -- boolean
  - `jane_str_map_count(const jane_str_map *m)` -- number of entries
  - `jane_str_map_iter_init(jane_str_map_iter *iter, const jane_str_map *m)`
  - `int jane_str_map_iter_next(jane_str_map_iter *iter, const char **key, const void **value)`
- **Dependencies:** L0-040
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `map/` string usage patterns
- **Validation criteria:** String keys are correctly duplicated (modifying the original does not affect the map). Lookup finds exact string matches. Keys are freed on remove and destroy. Iterator returns all string keys. Valgrind clean (no leaked key copies).

---

## Section 5: Memory Allocator

The allocator is built after basic data structures exist (for testing) but before concurrency primitives (which benefit from custom allocation). Blueprint is mimalloc.

---

### L0-050: Arena allocator -- linear allocation with bulk free

- **Component:** allocator
- **Module:** arena
- **Description:** Arena (bump) allocator. Allocates from large contiguous blocks by advancing a pointer. Individual frees are not supported -- the entire arena is freed at once. This is the fastest allocation pattern and is ideal for per-task, per-stage, or per-request allocations where lifetime is scoped. Supports alignment requirements.
- **Key functions/APIs:**
  - `jane_arena_create(size_t block_size)` -- returns `jane_arena *` with initial block
  - `jane_arena_destroy(jane_arena *a)` -- free all blocks
  - `void *jane_arena_alloc(jane_arena *a, size_t size)` -- bump-allocate, aligned to max_align_t
  - `void *jane_arena_alloc_aligned(jane_arena *a, size_t size, size_t alignment)` -- custom alignment
  - `jane_arena_reset(jane_arena *a)` -- reset to empty without freeing blocks (reuse memory)
  - `jane_arena_stats(const jane_arena *a, size_t *total, size_t *used, size_t *wasted)` -- allocation stats
  - Internal: block chain (linked list of fixed-size blocks), current block pointer, offset within current block
- **Dependencies:** L0-003, L0-015, L0-023 (linked list for block chain)
- **Difficulty:** Moderate
- **Blueprint reference:** mimalloc `arena.c`, Hanson CII Chapter 6 (arena allocator), nullprogram.com arena allocator blog post
- **Validation criteria:** 100,000 small allocations (16-128 bytes) from a single arena succeed. Reset allows reuse. All returned pointers satisfy alignment requirements. Destroy frees all blocks (Valgrind clean). Performance: arena allocation is at least 10x faster than `malloc()` for the same workload. Stats report accurate total/used/wasted.

---

### L0-051: Pool allocator -- fixed-size block allocation

- **Component:** allocator
- **Module:** pool
- **Description:** Pool (slab) allocator for fixed-size objects. Pre-allocates blocks of identical-size slots. Allocation and deallocation are O(1) via a freelist. Each pool handles exactly one object size. This is the right allocator for data structure nodes (linked list nodes, hash map entries, tree nodes) where objects are all the same size and allocated/freed frequently.
- **Key functions/APIs:**
  - `jane_pool_create(size_t obj_size, size_t objs_per_block)` -- returns `jane_pool *`
  - `jane_pool_destroy(jane_pool *p)` -- free all blocks
  - `void *jane_pool_alloc(jane_pool *p)` -- return next free slot (O(1))
  - `void jane_pool_free(jane_pool *p, void *ptr)` -- return slot to freelist (O(1))
  - `jane_pool_stats(const jane_pool *p, size_t *total_slots, size_t *used_slots, size_t *block_count)` -- stats
  - Internal: freelist embedded in unused slots (each free slot contains a pointer to the next free slot)
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Moderate
- **Blueprint reference:** mimalloc `page.c` (segment/page/slot design), Hanson CII Chapter 6
- **Validation criteria:** Alloc/free cycle of 50,000 objects works correctly. Freed slots are reused (total block count does not grow during alloc/free cycling). Returned pointers are correctly aligned. Double-free is detectable (via magic number in freed slots). Destroy frees all blocks (Valgrind clean). Performance: pool alloc/free is at least 5x faster than `malloc/free` for same-size objects.

---

### L0-052: General-purpose allocator facade

- **Component:** allocator
- **Module:** alloc
- **Description:** General-purpose allocator that wraps arena and pool allocators behind a unified interface. Provides `jane_alloc/jane_free/jane_realloc` functions. Uses size classes: small objects (up to 256 bytes) go to size-class pools; medium objects (up to 64KB) go to page-based allocation; large objects go directly to `mmap`. This is not a full reimplementation of mimalloc -- it is a practical allocator that covers the common cases and delegates to system `mmap` for large allocations.
- **Key functions/APIs:**
  - `jane_alloc_init(void)` -- initialize the allocator (call once at startup)
  - `jane_alloc_shutdown(void)` -- release all memory, print leak report
  - `void *jane_alloc(size_t size)` -- allocate (never returns NULL -- aborts on OOM)
  - `void *jane_calloc(size_t count, size_t size)` -- allocate zeroed
  - `void *jane_realloc(void *ptr, size_t new_size)` -- resize
  - `void jane_free(void *ptr)` -- free
  - `void *jane_alloc_aligned(size_t size, size_t alignment)` -- aligned allocation
  - `jane_alloc_stats(size_t *total_allocated, size_t *total_freed, size_t *current_usage)` -- stats
  - Internal: array of pools for size classes (8, 16, 32, 64, 128, 256 bytes), page allocator for medium, mmap for large
- **Dependencies:** L0-050, L0-051, L0-003, L0-015
- **Difficulty:** Hard
- **Blueprint reference:** mimalloc architecture (`alloc.c`, `page.c`, `segment.c`, `heap.c`), mimalloc technical report
- **Validation criteria:** Passes a comprehensive allocation stress test: 1M mixed alloc/free operations with sizes from 1 byte to 1MB. All freed memory is correctly returned (Valgrind clean). Realloc preserves data and returns valid pointer. Aligned allocations satisfy alignment requirements. Stats are accurate. Performance is within 2x of system `malloc` for a general workload (size-class pools should make small allocations faster).

---

### L0-053: Allocator test harness -- stress tests and fragmentation measurement

- **Component:** allocator
- **Module:** alloc_test
- **Description:** Comprehensive test harness for the allocator. Runs structured stress tests that exercise allocation patterns typical of the Layer 1+ workloads: many small allocations (hash map entries), medium allocations (buffers), large allocations (file contents), rapid alloc/free cycling, and long-lived allocations mixed with short-lived ones. Measures fragmentation ratio (allocated / in-use) and reports it.
- **Key test cases:**
  - Sequential allocation of 100K objects, then bulk free -- measures throughput
  - Random alloc/free interleaving (50% alloc, 50% free) for 1M operations -- measures fragmentation
  - Size-class distribution matching real workload (80% small, 15% medium, 5% large)
  - Realloc from small to large and back
  - Alignment stress: allocations at 8, 16, 32, 64, 128, 256, 4096 byte alignment
  - Arena reset and reuse patterns
  - Pool alloc/free cycling (no net growth)
- **Dependencies:** L0-050, L0-051, L0-052
- **Difficulty:** Moderate
- **Blueprint reference:** mimalloc benchmarks, CMU malloc lab design
- **Validation criteria:** All stress tests pass ASan and Valgrind clean. Fragmentation ratio stays below 2x for the random interleaving test. Throughput numbers are printed for comparison. No memory leaks on shutdown.

---

## Section 6: Utility Modules

These are standalone utility modules from the tezc/sc blueprint that don't fit neatly into the other categories. They provide system-level capabilities needed by multiple layers.

---

### L0-060: Logging module

- **Component:** data_structures
- **Module:** log
- **Description:** Structured logging with severity levels, timestamps, source location, and configurable output sinks. Severity levels: TRACE, DEBUG, INFO, WARN, ERROR, FATAL. FATAL calls `abort()`. Output sinks: stderr (default), file, callback function. Thread-safe (uses mutex internally). Format: `[LEVEL] [timestamp] [file:line] message`. This is load-bearing for the transparency principle -- every significant operation must be loggable.
- **Key functions/APIs:**
  - `jane_log_init(enum jane_log_level min_level)` -- set minimum level, initialize
  - `jane_log_set_level(enum jane_log_level level)` -- change level at runtime
  - `jane_log_set_file(FILE *fp)` -- redirect output to file
  - `jane_log_set_callback(void (*cb)(enum jane_log_level, const char *msg, void *userdata), void *userdata)` -- custom sink
  - `jane_log(enum jane_log_level level, const char *fmt, ...)` -- log a message
  - `JANE_LOG_TRACE(fmt, ...)` / `JANE_LOG_DEBUG(...)` / `JANE_LOG_INFO(...)` / `JANE_LOG_WARN(...)` / `JANE_LOG_ERROR(...)` / `JANE_LOG_FATAL(...)` -- convenience macros with auto file/line
  - `jane_log_shutdown(void)` -- flush and close
  - Macros compile to no-ops when level is below compile-time minimum (zero overhead for disabled levels)
- **Dependencies:** L0-003, L0-015, L0-022 (string for formatting)
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `log/` module
- **Validation criteria:** Messages at each level produce correct formatted output. Levels below minimum are suppressed. FATAL calls abort(). File output writes correctly. Callback receives all messages at or above the minimum level. Thread-safe (concurrent logging from 4 threads does not corrupt output). Compile-time level exclusion produces no runtime overhead (verify via objdump that disabled-level calls are eliminated).

---

### L0-061: INI file parser

- **Component:** data_structures
- **Module:** ini
- **Description:** Simple INI file parser for configuration files. Supports sections (`[section]`), key-value pairs (`key = value`), comments (`;` and `#`), and quoted string values. This will eventually be extended or replaced by TOML parsing in Layer 1, but INI is sufficient for Layer 0 configuration and is trivially simple to implement.
- **Key functions/APIs:**
  - `jane_ini_parse(const char *path, jane_ini_callback cb, void *userdata)` -- parse file, call cb per entry
  - `typedef int (*jane_ini_callback)(const char *section, const char *key, const char *value, void *userdata)`
  - `jane_ini_parse_string(const char *text, jane_ini_callback cb, void *userdata)` -- parse from string
  - Error handling: returns line number on parse error, 0 on success
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `ini/` module
- **Validation criteria:** Parses sections, key-value pairs, comments, quoted values. Empty lines and whitespace-only lines are ignored. Missing section header means keys are in the global/default section. Malformed lines return an error with line number. Valgrind clean.

---

### L0-062: Command-line option parser

- **Component:** data_structures
- **Module:** option
- **Description:** Command-line option parser supporting long options (`--verbose`), short options (`-v`), options with values (`--output=file` or `--output file` or `-o file`), boolean flags, positional arguments, and `--` to stop option parsing. Generates usage/help text automatically from registered option descriptors.
- **Key functions/APIs:**
  - `jane_opt_init(jane_opt *opt, int argc, char **argv)` -- initialize parser
  - `jane_opt_add(jane_opt *opt, char short_name, const char *long_name, const char *desc, enum jane_opt_type type)` -- register option
  - `enum jane_opt_type { JANE_OPT_BOOL, JANE_OPT_STRING, JANE_OPT_INT }`
  - `int jane_opt_parse(jane_opt *opt)` -- parse all options, return 0 on success
  - `int jane_opt_get_bool(const jane_opt *opt, const char *name)` -- query parsed bool option
  - `const char *jane_opt_get_string(const jane_opt *opt, const char *name)` -- query parsed string option
  - `int jane_opt_get_int(const jane_opt *opt, const char *name)` -- query parsed int option
  - `int jane_opt_positional_count(const jane_opt *opt)` -- number of positional args
  - `const char *jane_opt_positional(const jane_opt *opt, int index)` -- get positional arg
  - `void jane_opt_usage(const jane_opt *opt, FILE *out)` -- print auto-generated usage text
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Moderate
- **Blueprint reference:** tezc/sc `option/` module
- **Validation criteria:** Long and short options work. Options with and without values work. `--` stops option parsing. Unknown options return an error. Generated usage text is correct and readable. Missing required options return an error. Valgrind clean.

---

### L0-063: Timer and clock utilities

- **Component:** data_structures
- **Module:** time
- **Description:** High-resolution timer for performance measurement and timestamp generation. Wraps `clock_gettime(CLOCK_MONOTONIC)` for timing and `clock_gettime(CLOCK_REALTIME)` for wall-clock timestamps. Provides elapsed time in nanoseconds, milliseconds, and seconds. Used for: benchmark timing, logging timestamps, and timeout enforcement.
- **Key functions/APIs:**
  - `uint64_t jane_time_now_ns(void)` -- monotonic nanoseconds (for timing)
  - `uint64_t jane_time_now_ms(void)` -- monotonic milliseconds
  - `double jane_time_now_sec(void)` -- monotonic seconds as double
  - `uint64_t jane_time_wall_ms(void)` -- wall-clock milliseconds (for timestamps)
  - `jane_timer` struct with `jane_timer_start(jane_timer *t)` / `uint64_t jane_timer_elapsed_ns(const jane_timer *t)` / `double jane_timer_elapsed_ms(const jane_timer *t)`
  - `void jane_time_sleep_ms(uint64_t ms)` -- sleep for N milliseconds
  - `char *jane_time_format_iso8601(uint64_t wall_ms, char *buf, size_t buflen)` -- format timestamp
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `time/` module
- **Validation criteria:** Monotonic timer never decreases. Elapsed time for a `sleep(100ms)` call is between 90ms and 200ms. ISO 8601 format is correct. Timer overhead is < 1 microsecond per call. Valgrind clean.

---

### L0-064: Memory-mapped file I/O

- **Component:** data_structures
- **Module:** mmap
- **Description:** Cross-platform wrapper around `mmap()` for memory-mapped file access. Supports read-only mapping, read-write mapping, and mapping of entire files. This is essential for efficient file reading (the indexer reads source files via mmap) and for large file handling (model weights in Layer 3).
- **Key functions/APIs:**
  - `jane_mmap_open(const char *path, int flags)` -- returns `jane_mmap *` (flags: JANE_MMAP_READ, JANE_MMAP_WRITE)
  - `void jane_mmap_close(jane_mmap *m)` -- unmap and close
  - `const void *jane_mmap_data(const jane_mmap *m)` -- pointer to mapped region
  - `size_t jane_mmap_size(const jane_mmap *m)` -- file size
  - `int jane_mmap_sync(jane_mmap *m)` -- flush changes to disk (for write maps)
  - Error handling: returns NULL on failure with errno set
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `mmap/` module
- **Validation criteria:** Can read-map a file and access its contents via pointer. Write-map, modify, sync, and re-read shows correct changes. Mapping a non-existent file returns NULL. Mapping a zero-length file succeeds. Close unmaps cleanly. Valgrind clean.

---

### L0-065: Performance counter utilities

- **Component:** data_structures
- **Module:** perf
- **Description:** Simple performance counter framework for measuring operation throughput and latency distributions. Tracks: operation count, total time, min/max/mean/p50/p99 latency. Used for benchmarking individual operations (hash function throughput, allocator performance, data structure operation times).
- **Key functions/APIs:**
  - `jane_perf_counter_create(const char *name)` -- returns `jane_perf_counter *`
  - `jane_perf_counter_destroy(jane_perf_counter *pc)`
  - `jane_perf_counter_begin(jane_perf_counter *pc)` -- start timing an operation
  - `jane_perf_counter_end(jane_perf_counter *pc)` -- end timing, record latency
  - `jane_perf_counter_report(const jane_perf_counter *pc, FILE *out)` -- print summary (count, total, min, max, mean, p50, p99)
  - `jane_perf_counter_reset(jane_perf_counter *pc)` -- reset all stats
  - Internal: uses a fixed-size circular buffer of latency samples for percentile estimation (reservoir sampling for large counts)
- **Dependencies:** L0-003, L0-015, L0-063 (timer)
- **Difficulty:** Moderate
- **Blueprint reference:** tezc/sc `perf/` module
- **Validation criteria:** 10,000 timed operations produce reasonable min/max/mean/p50/p99 statistics. Reported count matches actual operation count. Reset clears all stats. Report output is human-readable. Valgrind clean.

---

### L0-066: Signal handler utilities

- **Component:** data_structures
- **Module:** signal
- **Description:** Signal handling utilities for graceful shutdown and crash reporting. Registers handlers for SIGINT, SIGTERM (graceful shutdown), and SIGSEGV, SIGABRT, SIGFPE, SIGBUS (crash reporting). The crash handler prints the signal number and faulting address (via `sigaction` with `SA_SIGINFO`, which is POSIX) before re-raising the signal for default handling. No `backtrace()` — that's a GNU extension (glibc-only, not available in musl). For real stack traces, use ASan/Valgrind/GDB which provide far better output. Provides a mechanism for registering cleanup callbacks that run on graceful shutdown.
- **Key functions/APIs:**
  - `jane_signal_init(void)` -- install default handlers via `sigaction` (POSIX)
  - `jane_signal_register_cleanup(void (*cleanup)(void *), void *userdata)` -- register cleanup callback
  - `jane_signal_set_handler(int signum, void (*handler)(int))` -- custom handler for specific signal
  - `jane_signal_should_exit(void)` -- returns true if SIGINT/SIGTERM received (for poll-based shutdown)
  - Internal: crash handler prints signal number, faulting address, and `si_code` (from `siginfo_t`)
  - Internal: volatile sig_atomic_t flag for graceful shutdown coordination
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Moderate
- **Blueprint reference:** tezc/sc `signal/` module
- **Validation criteria:** SIGINT sets the exit flag (testable by raising SIGINT from within a test). Cleanup callbacks run on SIGTERM. Crash handler prints signal number and faulting address on SIGSEGV (tested by deliberately triggering SIGSEGV in a fork()ed child process). Multiple cleanup callbacks run in LIFO order. Valgrind clean (signal handling adds no allocations). No GNU extensions — POSIX only.

---

## Section 7: Concurrency Primitives

The hardest Layer 0 component. Built last because: (a) it benefits from all other Layer 0 components for testing, (b) it requires the deepest understanding of memory ordering and hardware behavior, and (c) bugs are the most subtle. Blueprint: Concurrency Kit.

### Phase 7A: OS-level wrappers (pthreads)

---

### L0-070: Mutex wrapper

- **Component:** concurrency
- **Module:** mutex
- **Description:** Thin wrapper around pthreads mutex with error checking. In debug builds, uses `PTHREAD_MUTEX_ERRORCHECK` to detect deadlocks and double-locks. In release builds, uses `PTHREAD_MUTEX_NORMAL` for performance. Provides trylock. No recursive mutex support (recursive locking is a design smell -- fail-fast if attempted).
- **Key functions/APIs:**
  - `int jane_mutex_init(jane_mutex *m)` -- initialize mutex
  - `void jane_mutex_destroy(jane_mutex *m)`
  - `void jane_mutex_lock(jane_mutex *m)` -- lock (aborts on error in debug mode)
  - `int jane_mutex_trylock(jane_mutex *m)` -- returns 0 on success, nonzero if already locked
  - `void jane_mutex_unlock(jane_mutex *m)` -- unlock (aborts on error in debug mode)
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `mutex/` module
- **Validation criteria:** Lock/unlock cycle works. Trylock returns nonzero when mutex is held. Debug mode detects double-lock (tested via deliberate double-lock in a forked process that should abort). No resource leaks on destroy. Valgrind + Helgrind/DRD clean.

---

### L0-071: Condition variable wrapper

- **Component:** concurrency
- **Module:** condition
- **Description:** Thin wrapper around pthreads condition variable. Provides wait (with associated mutex), signal (wake one), and broadcast (wake all). Includes timed wait with absolute timeout. The wrapper enforces the pattern: always wait inside a while loop (the API encourages this but cannot enforce it at the type level).
- **Key functions/APIs:**
  - `int jane_cond_init(jane_cond *c)` -- initialize condition variable
  - `void jane_cond_destroy(jane_cond *c)`
  - `void jane_cond_wait(jane_cond *c, jane_mutex *m)` -- wait (releases mutex, reacquires on wake)
  - `int jane_cond_timedwait(jane_cond *c, jane_mutex *m, uint64_t timeout_ms)` -- wait with timeout; returns 0 on signal, nonzero on timeout
  - `void jane_cond_signal(jane_cond *c)` -- wake one waiter
  - `void jane_cond_broadcast(jane_cond *c)` -- wake all waiters
- **Dependencies:** L0-003, L0-015, L0-070 (mutex)
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `condition/` module
- **Validation criteria:** Producer-consumer test with 2 threads works correctly (producer signals, consumer wakes). Broadcast wakes all waiters (4 threads). Timed wait returns nonzero after timeout. Spurious wakeups do not cause incorrect behavior (test verifies predicate re-check). Helgrind/DRD clean.

---

### L0-072: Thread wrapper

- **Component:** concurrency
- **Module:** thread
- **Description:** Thin wrapper around pthreads thread creation and lifecycle. Provides create, join, detach, and self-identification. Thread function signature uses a typed context struct rather than raw `void *`. Includes thread-local storage via `_Thread_local` keyword (C11).
- **Key functions/APIs:**
  - `int jane_thread_create(jane_thread *t, void *(*fn)(void *), void *arg)` -- create and start thread
  - `int jane_thread_join(jane_thread *t, void **result)` -- wait for thread to finish
  - `int jane_thread_detach(jane_thread *t)` -- detach thread
  - `jane_thread_id jane_thread_self(void)` -- current thread ID
  - `int jane_thread_equal(jane_thread_id a, jane_thread_id b)` -- compare thread IDs
  - `void jane_thread_yield(void)` -- yield to scheduler
  - `unsigned jane_thread_cpu_count(void)` -- number of available CPUs
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Easy
- **Blueprint reference:** tezc/sc `thread/` module
- **Validation criteria:** Create 10 threads, each increments a counter (protected by mutex), join all, verify counter equals 10. Detached thread runs to completion (verified via shared flag). Self-identification is consistent within a thread. CPU count returns a reasonable number. Valgrind clean.

---

### Phase 7B: Atomic operations and memory ordering

---

### L0-073: Atomic operations library

- **Component:** concurrency
- **Module:** atomics
- **Description:** Typed atomic operations wrapping C11 `_Atomic` with explicit memory ordering. Provides load, store, exchange, compare-and-swap (CAS), and fetch-add/sub/or/and for common types (int32, int64, uint32, uint64, pointer). The API makes memory ordering explicit -- no defaults that hide ordering semantics.
- **Key functions/APIs:**
  - `jane_atomic_load_32(const jane_atomic_int32 *a, enum jane_memory_order order)` -- load
  - `jane_atomic_store_32(jane_atomic_int32 *a, int32_t val, enum jane_memory_order order)` -- store
  - `int32_t jane_atomic_exchange_32(jane_atomic_int32 *a, int32_t val, enum jane_memory_order order)` -- exchange
  - `bool jane_atomic_cas_32(jane_atomic_int32 *a, int32_t *expected, int32_t desired, enum jane_memory_order success, enum jane_memory_order failure)` -- compare-and-swap
  - `int32_t jane_atomic_fetch_add_32(jane_atomic_int32 *a, int32_t val, enum jane_memory_order order)` -- fetch-and-add
  - Same pattern for `_64`, `_uint32`, `_uint64`, `_ptr` types
  - `enum jane_memory_order { JANE_MO_RELAXED, JANE_MO_ACQUIRE, JANE_MO_RELEASE, JANE_MO_ACQ_REL, JANE_MO_SEQ_CST }`
  - `jane_atomic_fence(enum jane_memory_order order)` -- standalone fence
  - `jane_atomic_thread_fence(enum jane_memory_order order)` -- thread fence
- **Dependencies:** L0-003, L0-015
- **Difficulty:** Moderate
- **Blueprint reference:** Concurrency Kit `ck_pr.h` (per-architecture atomics), C11 `<stdatomic.h>`
- **Validation criteria:** CAS correctly succeeds when expected matches and fails when it doesn't. Fetch-add is atomic under contention (4 threads incrementing same counter yield expected total). Memory ordering is correct (verified via ThreadSanitizer -- `clang -fsanitize=thread`). Sequential consistency variant provides total ordering. All operations work on 32-bit and 64-bit types.

---

### Phase 7C: Lock-free data structures

---

### L0-074: Lock-free MPMC queue (multi-producer, multi-consumer)

- **Component:** concurrency
- **Module:** lfqueue
- **Description:** Bounded lock-free queue supporting multiple producers and multiple consumers. Uses a ring buffer with atomic head and tail counters. Each slot has a sequence counter for coordination. This is the workhorse for inter-thread communication: task dispatch, result collection, and pipeline stage handoff.
- **Key functions/APIs:**
  - `jane_lfqueue_create(size_t elem_size, size_t capacity)` -- returns `jane_lfqueue *` (capacity must be power of 2)
  - `jane_lfqueue_destroy(jane_lfqueue *q)`
  - `int jane_lfqueue_enqueue(jane_lfqueue *q, const void *elem)` -- non-blocking enqueue; returns 0 on success, nonzero if full
  - `int jane_lfqueue_dequeue(jane_lfqueue *q, void *out)` -- non-blocking dequeue; returns 0 on success, nonzero if empty
  - `size_t jane_lfqueue_count(const jane_lfqueue *q)` -- approximate count (not linearizable)
  - `bool jane_lfqueue_is_empty(const jane_lfqueue *q)` -- approximate empty check
- **Dependencies:** L0-003, L0-015, L0-073 (atomics)
- **Difficulty:** Hard
- **Blueprint reference:** Concurrency Kit `ck_ring.h` (bounded MPMC), Dmitry Vyukov's bounded MPMC queue design
- **Validation criteria:** 4 producer threads and 4 consumer threads passing 1M messages total: all messages delivered exactly once, in per-producer FIFO order. No data corruption. Full queue returns nonzero to producers. Empty queue returns nonzero to consumers. ThreadSanitizer clean (no data races). Valgrind clean. Performance: > 1M enqueue/dequeue operations per second on the target hardware.

---

### L0-075: Lock-free SPSC queue (single-producer, single-consumer)

- **Component:** concurrency
- **Module:** spsc_queue
- **Description:** Bounded lock-free queue optimized for the single-producer, single-consumer case. Simpler and faster than MPMC because only two threads access the queue. Uses cache-line padding to prevent false sharing between producer and consumer. This is the optimal structure for pipeline-stage-to-pipeline-stage communication where each stage runs on one thread.
- **Key functions/APIs:**
  - `jane_spsc_create(size_t elem_size, size_t capacity)` -- returns `jane_spsc *` (capacity must be power of 2)
  - `jane_spsc_destroy(jane_spsc *q)`
  - `int jane_spsc_enqueue(jane_spsc *q, const void *elem)` -- producer-only; returns 0 on success
  - `int jane_spsc_dequeue(jane_spsc *q, void *out)` -- consumer-only; returns 0 on success
  - `size_t jane_spsc_count(const jane_spsc *q)` -- exact count (safe because only 2 threads)
- **Dependencies:** L0-003, L0-015, L0-073 (atomics)
- **Difficulty:** Moderate
- **Blueprint reference:** Concurrency Kit SPSC ring, Folly ProducerConsumerQueue
- **Validation criteria:** 1 producer thread and 1 consumer thread passing 10M messages: all delivered exactly once in FIFO order. False sharing prevention verified (producer and consumer head/tail on separate cache lines -- verified via `offsetof` in test). ThreadSanitizer clean. Performance: > 10M ops/sec.

---

### L0-076: Spinlock

- **Component:** concurrency
- **Module:** spinlock
- **Description:** Simple test-and-set spinlock with exponential backoff. Uses an atomic flag. Spin-waits rather than blocking, suitable for very short critical sections where the overhead of a mutex context switch exceeds the expected hold time. Includes a trylock variant. Backoff prevents cache-line thrashing under contention.
- **Key functions/APIs:**
  - `void jane_spinlock_init(jane_spinlock *sl)`
  - `void jane_spinlock_lock(jane_spinlock *sl)` -- spin until acquired (with backoff)
  - `int jane_spinlock_trylock(jane_spinlock *sl)` -- returns 0 on success
  - `void jane_spinlock_unlock(jane_spinlock *sl)`
  - Internal: exponential backoff with `_mm_pause()` / `__builtin_ia32_pause()` on x86
- **Dependencies:** L0-003, L0-015, L0-073 (atomics)
- **Difficulty:** Moderate
- **Blueprint reference:** Concurrency Kit `ck_spinlock.h`
- **Validation criteria:** 8 threads incrementing a shared counter via spinlock produce correct total. Trylock returns nonzero when lock is held. Backoff is measurable (spin count is bounded, not infinite). ThreadSanitizer clean.

---

### L0-077: Read-write lock (reader-writer lock)

- **Component:** concurrency
- **Module:** rwlock
- **Description:** Reader-writer lock allowing concurrent readers or a single exclusive writer. Uses atomics to track reader count and a flag for the writer. Writer-preferring policy (once a writer is waiting, new readers block) to prevent writer starvation. This is the right primitive for the curated DB access pattern (many concurrent reads, rare writes).
- **Key functions/APIs:**
  - `void jane_rwlock_init(jane_rwlock *rw)`
  - `void jane_rwlock_destroy(jane_rwlock *rw)`
  - `void jane_rwlock_read_lock(jane_rwlock *rw)` -- acquire shared read access
  - `void jane_rwlock_read_unlock(jane_rwlock *rw)` -- release read access
  - `void jane_rwlock_write_lock(jane_rwlock *rw)` -- acquire exclusive write access
  - `void jane_rwlock_write_unlock(jane_rwlock *rw)` -- release write access
  - `int jane_rwlock_try_read_lock(jane_rwlock *rw)` -- try shared read
  - `int jane_rwlock_try_write_lock(jane_rwlock *rw)` -- try exclusive write
- **Dependencies:** L0-003, L0-015, L0-073 (atomics)
- **Difficulty:** Hard
- **Blueprint reference:** Concurrency Kit `ck_rwlock.h`, pthreads `pthread_rwlock_t` (as reference, not wrapper)
- **Validation criteria:** 8 reader threads and 2 writer threads: readers access concurrently, writers access exclusively. No reader sees a partial writer update. Writer-preferring policy: when a writer is waiting, new readers are blocked (verified by timing). ThreadSanitizer clean. Helgrind clean.

---

### L0-078: Epoch-based memory reclamation

- **Component:** concurrency
- **Module:** epoch
- **Description:** Epoch-based reclamation (EBR) for safe deallocation in lock-free data structures. When a thread removes a node from a lock-free structure, it cannot immediately free the memory because other threads may still hold references. EBR tracks which threads have passed through an epoch boundary, making it safe to free memory from two epochs ago. This is the foundation for safe lock-free hash map deletion.
- **Key functions/APIs:**
  - `jane_epoch_init(jane_epoch *e)` -- initialize epoch system
  - `void jane_epoch_destroy(jane_epoch *e)` -- destroy and free all deferred items
  - `void jane_epoch_register(jane_epoch *e, jane_epoch_record *rec)` -- register calling thread
  - `void jane_epoch_unregister(jane_epoch *e, jane_epoch_record *rec)` -- unregister thread
  - `void jane_epoch_begin(jane_epoch_record *rec)` -- enter critical section (announce participation)
  - `void jane_epoch_end(jane_epoch_record *rec)` -- leave critical section
  - `void jane_epoch_defer(jane_epoch_record *rec, void *ptr, void (*free_fn)(void *))` -- defer deallocation
  - `void jane_epoch_poll(jane_epoch *e)` -- advance epoch, free safe items
  - Internal: per-thread epoch counters, global epoch counter, per-thread defer lists partitioned by epoch
- **Dependencies:** L0-003, L0-015, L0-073 (atomics), L0-023 (linked list for defer lists)
- **Difficulty:** Hard
- **Blueprint reference:** Concurrency Kit `ck_epoch.h/c` (epoch reclamation), "Practical Lock-Freedom" (Keir Fraser, 2004)
- **Validation criteria:** Lock-free insert/remove stress test with 4 threads: all deferred memory is eventually freed (Valgrind reports zero leaks). No use-after-free (ASan clean). Epoch advances correctly when all threads have left their critical sections. Thread registration/unregistration is safe. Performance: epoch overhead is < 5% of total operation time.

---

### L0-079: Lock-free hash map

- **Component:** concurrency
- **Module:** lfmap
- **Description:** Lock-free hash map supporting concurrent insert, lookup, and delete. Uses open addressing with linear probing. Delete uses tombstones or epoch-based reclamation (L0-078) for safe memory reclamation. Resize is performed by creating a new table and migrating entries (cooperative migration where all threads help). This is the concurrent version of L0-040, not a replacement -- use the mutex-protected L0-040 when single-threaded or when lock-free is unnecessary.
- **Key functions/APIs:**
  - `jane_lfmap_create(size_t key_size, size_t value_size, size_t initial_capacity, jane_epoch *epoch)` -- returns `jane_lfmap *`
  - `jane_lfmap_destroy(jane_lfmap *m)` -- free all memory
  - `int jane_lfmap_put(jane_lfmap *m, jane_epoch_record *rec, const void *key, const void *value)` -- insert or update
  - `const void *jane_lfmap_get(const jane_lfmap *m, jane_epoch_record *rec, const void *key)` -- lookup
  - `int jane_lfmap_remove(jane_lfmap *m, jane_epoch_record *rec, const void *key)` -- remove (deferred free via epoch)
  - `size_t jane_lfmap_count(const jane_lfmap *m)` -- approximate count
- **Dependencies:** L0-003, L0-015, L0-073 (atomics), L0-078 (epoch reclamation), L0-031 (xxh64)
- **Difficulty:** Hard
- **Blueprint reference:** Concurrency Kit `ck_ht.h/c` (lock-free hash table), Cliff Click's non-blocking hash map (Java, for algorithm design)
- **Validation criteria:** 8 threads doing concurrent insert/lookup/remove with 100K entries: no data corruption, no lost entries (all inserted entries are findable until removed). ThreadSanitizer clean. ASan clean (no use-after-free via epoch). Resize under contention preserves all entries. Valgrind clean after epoch drain.

---

### L0-080: Thread pool

- **Component:** concurrency
- **Module:** thread_pool
- **Description:** Fixed-size thread pool for task dispatch. Worker threads pull tasks from a shared queue and execute them. Supports submitting tasks with a callback and argument, waiting for all tasks to complete, and graceful shutdown. This is the execution engine for parallel operations: parallel file indexing, parallel function implementation calls, and parallel test execution.
- **Key functions/APIs:**
  - `jane_pool_tp_create(size_t num_threads)` -- returns `jane_pool_tp *` (tp for thread pool)
  - `void jane_pool_tp_destroy(jane_pool_tp *tp)` -- signal shutdown, join all workers, free
  - `int jane_pool_tp_submit(jane_pool_tp *tp, void (*task_fn)(void *), void *arg)` -- submit task
  - `void jane_pool_tp_wait(jane_pool_tp *tp)` -- block until all submitted tasks complete
  - `size_t jane_pool_tp_pending(const jane_pool_tp *tp)` -- number of pending tasks
  - `size_t jane_pool_tp_active(const jane_pool_tp *tp)` -- number of currently executing tasks
  - Internal: uses L0-074 (MPMC queue) for task queue, L0-071 (condition variable) for sleep/wake
- **Dependencies:** L0-003, L0-015, L0-072 (thread), L0-070 (mutex), L0-071 (condition), L0-074 (lfqueue)
- **Difficulty:** Moderate
- **Blueprint reference:** General thread pool pattern, tezc/sc thread usage patterns
- **Validation criteria:** Submit 10,000 tasks to a pool of 4 threads: all complete. Each task increments a shared atomic counter: final count is 10,000. Wait blocks until all tasks complete. Destroy joins all threads cleanly. No tasks are lost or double-executed. Valgrind clean. Helgrind clean.

---

### L0-081: Barrier (synchronization barrier)

- **Component:** concurrency
- **Module:** barrier
- **Description:** Thread barrier for phased synchronization. N threads call `jane_barrier_wait()`, all block until the Nth thread arrives, then all proceed. Used for parallel algorithms that require all threads to complete phase K before any starts phase K+1.
- **Key functions/APIs:**
  - `int jane_barrier_init(jane_barrier *b, unsigned count)` -- initialize for N threads
  - `void jane_barrier_destroy(jane_barrier *b)`
  - `int jane_barrier_wait(jane_barrier *b)` -- block until all N threads arrive; one thread returns `JANE_BARRIER_SERIAL_THREAD`, others return 0
- **Dependencies:** L0-003, L0-015, L0-070 (mutex), L0-071 (condition)
- **Difficulty:** Easy
- **Blueprint reference:** Concurrency Kit `ck_barrier.h`, pthreads `pthread_barrier_t`
- **Validation criteria:** 8 threads use a barrier to synchronize 5 phases: each thread records its arrival order per phase. All threads execute each phase before any starts the next. Exactly one thread receives `JANE_BARRIER_SERIAL_THREAD` per phase. Valgrind and Helgrind clean.

---

### L0-082: Concurrency test harness -- stress tests and race detection

- **Component:** concurrency
- **Module:** concurrency_test
- **Description:** Comprehensive stress test suite for all concurrency primitives. Each test runs for a configurable duration (default: 5 seconds per test) under maximum contention. Tests are designed to surface races, deadlocks, livelocks, and ABA problems. All tests must pass under ThreadSanitizer and Helgrind.
- **Key test cases:**
  - Mutex: 16 threads contending on one mutex, incrementing shared counter
  - Condition: producer-consumer with bounded buffer, multiple producers and consumers
  - MPMC queue: 8 producers, 8 consumers, 1M messages total, verify all delivered
  - SPSC queue: 1 producer, 1 consumer, 10M messages, verify FIFO ordering
  - Lock-free map: 4 inserters, 4 removers, 4 readers, 100K entries, verify consistency
  - Thread pool: submit 100K tasks with dependencies (each task waits for its predecessor)
  - Epoch: verify all deferred memory is freed after all threads unregister
  - RWLock: 8 readers, 2 writers, 1M operations, verify no torn reads
  - Barrier: 16 threads, 100 phases, verify strict phase ordering
- **Dependencies:** All L0-07x and L0-08x tasks
- **Difficulty:** Hard
- **Blueprint reference:** Concurrency Kit test suite, Go race detector test patterns
- **Validation criteria:** All stress tests pass. ThreadSanitizer reports zero data races. Helgrind reports zero errors. ASan reports zero memory errors. No test deadlocks (each has a watchdog timeout). Tests are reproducible (run 3 times, all pass).

---

## Dependency Summary (Topological Order)

The complete build order, respecting all dependencies:

```
Phase 0: Scaffolding
  L0-001 (directory structure)
  L0-002 (build system)          depends on L0-001
  L0-003 (common headers)        depends on L0-001, L0-002

Phase 1: Test Framework
  L0-010 (test runner)           depends on L0-003
  L0-011 (assertions)            depends on L0-010
  L0-012 (fixtures)              depends on L0-010, L0-011
  L0-013 (output formatters)     depends on L0-010, L0-011
  L0-014 (memory tracking)       depends on L0-010, L0-011
  L0-015 (self-test)             depends on L0-010..L0-014

Phase 2A: Foundation Data Structures
  L0-020 (array)                 depends on L0-015
  L0-021 (buffer)                depends on L0-015
  L0-022 (string)                depends on L0-015
  L0-023 (singly linked list)    depends on L0-015
  L0-024 (queue / ring buffer)   depends on L0-015
  L0-025 (heap)                  depends on L0-015
  L0-026 (doubly linked list)    depends on L0-015

Phase 3: Hash Functions
  L0-030 (XXH32)                 depends on L0-015
  L0-031 (XXH64)                 depends on L0-015
  L0-032 (XXH3)                  depends on L0-030, L0-031
  L0-033 (CRC32)                 depends on L0-015
  L0-034 (hash test vectors)     depends on L0-030..L0-033

Phase 4: Hash Map
  L0-040 (hash map)              depends on L0-031
  L0-041 (string map wrapper)    depends on L0-040

Phase 5: Memory Allocator
  L0-050 (arena allocator)       depends on L0-023 (linked list), L0-015
  L0-051 (pool allocator)        depends on L0-015
  L0-052 (general allocator)     depends on L0-050, L0-051
  L0-053 (allocator tests)       depends on L0-050..L0-052

Phase 6: Utility Modules
  L0-060 (logging)               depends on L0-022 (string), L0-015
  L0-061 (INI parser)            depends on L0-015
  L0-062 (option parser)         depends on L0-015
  L0-063 (timer/clock)           depends on L0-015
  L0-064 (mmap)                  depends on L0-015
  L0-065 (perf counters)         depends on L0-063 (timer)
  L0-066 (signal handler)        depends on L0-015

Phase 7A: OS Concurrency Wrappers
  L0-070 (mutex)                 depends on L0-015
  L0-071 (condition)             depends on L0-070
  L0-072 (thread)                depends on L0-015

Phase 7B: Atomics
  L0-073 (atomic ops)            depends on L0-015

Phase 7C: Lock-Free Structures
  L0-074 (MPMC queue)            depends on L0-073
  L0-075 (SPSC queue)            depends on L0-073
  L0-076 (spinlock)              depends on L0-073
  L0-077 (rwlock)                depends on L0-073
  L0-078 (epoch reclamation)     depends on L0-073, L0-023
  L0-079 (lock-free map)         depends on L0-073, L0-078, L0-031
  L0-080 (thread pool)           depends on L0-072, L0-070, L0-071, L0-074
  L0-081 (barrier)               depends on L0-070, L0-071
  L0-082 (concurrency tests)     depends on all L0-07x, L0-08x
```

---

## Task Count Summary

| Section | Task Range | Count | Estimated LOC |
|---------|-----------|-------|---------------|
| Scaffolding | L0-001 -- L0-003 | 3 | ~500 |
| Test Framework | L0-010 -- L0-015 | 6 | ~8,000-10,000 |
| Foundation Data Structures | L0-020 -- L0-026 | 7 | ~4,000-6,000 |
| Hash Functions | L0-030 -- L0-034 | 5 | ~8,000-12,000 |
| Hash Map | L0-040 -- L0-041 | 2 | ~2,000-3,000 |
| Memory Allocator | L0-050 -- L0-053 | 4 | ~6,000-8,000 |
| Utility Modules | L0-060 -- L0-066 | 7 | ~3,000-5,000 |
| Concurrency Primitives | L0-070 -- L0-082 | 13 | ~12,000-20,000 |
| **Total** | | **47** | **~43,500-64,500** |

---

## Modules Intentionally Excluded

Per the requirements, these tezc/sc modules are skipped:

| Module | Reason |
|--------|--------|
| socket | Air-gapped machine -- no networking |
| uri | Air-gapped machine -- no network addresses |

---

## Cross-Cutting Concerns

**Naming convention:** All public symbols use the `jane_` prefix. Internal symbols use `jane__` (double underscore). Macros use `JANE_` prefix in all caps.

**Error handling pattern:** Functions return `int` (0 = success, negative = error code from `jane_common.h`). Functions that return a pointer return NULL on error. Constructors that fail abort (OOM is non-recoverable at this layer). This matches the C language choice design record: explicit return-code checking at every call site.

**Header guard pattern:** `#ifndef JANE_MODULE_H` / `#define JANE_MODULE_H` / `#endif`. No `#pragma once` (not standard C11).

**Test file naming:** `test_module.c` (e.g., `test_array.c`, `test_xxh32.c`).

**Documentation:** Each public function has a doc comment in the header describing: purpose, parameters, return value, error conditions, preconditions, and thread-safety notes. This serves double duty as the scaffold contract for Jane's scaffold-then-implement pipeline.

---
