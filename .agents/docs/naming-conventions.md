<!-- Source: https://github.com/wondelai/skills/blob/main/clean-code/references/naming-conventions.md (MIT License, wondelai/skills), with the user's and UltraSim's naming rules fused in. This file is the one naming rule set. -->

# Naming Conventions

Comprehensive guide to choosing names that reveal intent, avoid disinformation, and make code read like well-written prose. Based on Robert C. Martin's *Clean Code*, Chapter 2.

## When These Rules Apply

- **New names** follow every rule in this file.
- **Existing names** change only when they break a hard rule: a name that holds an English article, ends in a possession or route word (`_of`, `_by`, ...), is a map not named `<key>_to_<value>`, is a Boolean that is not a predicate (`is_`, `has_`, `should_`, ...), is a quantity with no unit at all (`timeout`, `event_time`; a unit spelled another way, `_seconds` for `_s`, stays), holds a ticket id (`fix_609`, `issue_1152_rows`), misleads, or cannot be understood without reading the code. Every other rule here guides new names only. A clear existing name stays, even when a rule would word it differently.
- **Never renamed:** a key in a config, YAML, JSON, CSV or table file; a CLI flag; a name a third-party library, protocol or file format defines (vLLM's `max_model_len`, `to_dict`); a public API name, unless the issue asks for it. An article is the one exception: it leaves every name, key and flag.

## The Golden Rule

**A name should tell you why it exists, what it does, and how it is used.** If a name requires a comment to explain it, the name does not reveal its intent.

---

## Intention-Revealing Names

A name says what it does or holds in plain domain words, so a reader who has not seen the design understands it: never a metaphor (`hose`, `funnel`, `brain`), a coined word, a vague word or a ticket id (`fix_609`). A quantity carries its unit as the last word (`timeout_ns`, `payload_bytes`, `rate_bps`).

What a name ends in, one word per kind of value:

| Value | Last word | Never |
|-------|-----------|-------|
| Time | the noun, then `_ns`, `_us`, `_ms` or `_s` (`event_time_ns`, `step_time_s`) | `_seconds`, `_secs`, `_sec`, a bare `_time` |
| Text that spells its own unit (`"1us"`, `"100Gbps"`) | no unit suffix; the value carries it | |
| Size | `_bytes`, `_bits`, `_kib`, `_mib`, `_gib` | `_size` for bytes |
| Rate | `_bps`, `_gbps`, `_hz`, `_mhz`; a compound unit as `<unit>_per_<unit>` (`ns_per_token`) | |
| Share | `_fraction` (0 to 1), `_percent` (0 to 100), `_ratio` (a quotient of two like quantities that can pass 1) | |
| Sequence length | `_tokens` (`prompt_tokens`) | |
| A count of anything else | `<thing>_count` (`gpu_count`, `layer_count`); `num_<things>` and `n_<things>` are allowed | a bare plural holding an int (`gpus`) |
| A parallel group's size | `<kind>_parallel_size` (`tensor_parallel_size`) | `tensor_parallel` holding an int |
| One position, several | `_index`, `_indices`; `_idx` and `_pos` are allowed | |
| An identifier, several | `_id`, `_ids` | |
| A directory, a file | `_directory` or `_dir`, `_path` | a path named `_file` |
| A map | `<key>_to_<value>` (`kind_to_issue_ms`), ending in what it holds | `issue_ms_by_kind`, `_dict`, `_map` |
| A collection | the bare plural of what it holds (`flows`, `gpu_indices`) | `_list`, `_set`, `_array` |

### Before and After

| Before | After | Why it's better |
|--------|-------|-----------------|
| `d` | `elapsed_days` | Reveals what the number represents |
| `list` | `flagged_accounts` | Describes *which* list and *why* it exists |
| `hp` | `is_high_priority` | Self-documents its boolean nature and meaning |
| `temp` | `unprocessed_batch_items` | Communicates purpose, not temporary status |
| `x`, `y` | `latitude`, `longitude` | Domain language replaces abstract math symbols |
| `val` | `discount_percent` | Specifies what value and its unit |
| `data` | `customer_order_history` | Names the specific data, not the generic concept |
| `info` | `shipping_tracking_details` | Adds specificity to a meaningless suffix |

### Code Example

```python
# BAD: What does this do?
def get_them(the_list):
    result = []
    for x in the_list:
        if x[0] == 4:
            result.append(x)
    return result

# GOOD: Intention is revealed
def get_flagged_cells(game_board):
    flagged_cells = []
    for cell in game_board:
        if cell.is_flagged():
            flagged_cells.append(cell)
    return flagged_cells
```

---

## Avoiding Disinformation

Disinformation means using names that imply something different from the actual meaning.

**Rules:**
- Don't use names that vary in small ways: `XYZControllerForEfficientHandlingOfStrings` vs `XYZControllerForEfficientStorageOfStrings`
- Don't use lowercase `L` or uppercase `O` as variable names (look like `1` and `0`)
- Don't use names of other well-known entities: `hp`, `aix`, `sco` are Unix platform names

### Common Disinformation Patterns

| Disinformation | Problem | Fix |
|----------------|---------|-----|
| `account_list` when it is a set | Implies ordered, duplicates allowed | Use `accounts` |
| `name1`, `name2` | Implies ordering or relationship that doesn't exist | Use meaningful distinction: `first_name`, `last_name` |
| `str_name`, `sName`, `iCount` | Type encoding; the type may change | Just use `name`, `count` |

---

## Meaningful Distinctions

If names must be different, they should mean something different.

**Noise words are meaningless distinctions:**
- `Product` vs `ProductInfo` vs `ProductData` -- what's the difference?
- `get_account()` vs `get_account_info()` vs `get_account_data()` -- indistinguishable
- `name` vs `name_string` -- is `name` a floating-point number?

**The test:** If you cannot tell what two similarly named things do without reading their implementations, the names fail.

### How to Make Meaningful Distinctions

| Instead of | Use | Rationale |
|------------|-----|-----------|
| `copy_chars(a1, a2)` | `copy_chars(source, destination)` | Arguments reveal their role |
| `money_amount` vs `money` | Just `money` | Amount is implied by the context |
| `account_data` vs `account` | Just `account` | Data is inherent -- what else would it be? |

**No article, new or existing.** No name, key, label, flag, unit or column, in any language, holds an English article (`a`, `an`, `the`) as a word: `threads_a_block` becomes `threads_per_block`, `ns a call` becomes `ns per call`.

---

## Pronounceable Names

If you cannot pronounce a name, you cannot discuss it without sounding foolish.

| Unpronounceable | Pronounceable |
|-----------------|---------------|
| `genymdhms` | `generation_timestamp` |
| `modymdhms` | `modification_timestamp` |
| `pszqint` | `formatted_quantity` |
| `cstmr_addr` | `customer_address` |

**Why it matters:** Programming is a social activity. You discuss code in reviews, pairing, design meetings, and stand-ups. Names you cannot say out loud create communication barriers.

---

## Searchable Names

Single-letter names and numeric constants are impossible to search for in a large codebase.

**Rule of thumb:** The length of a name should correspond to the size of its scope.

A generic word (`value`, `values`, `other`, `first`, `left`, `right`, `out`) is clear inside one function when the function's name, its type or its few lines already say what it holds (`max(left, right)`, `for value in row:`). Rename it only where a reader must look elsewhere to learn what it holds: a member, a module name, or a long function where several such values compete.

| Scope | Name length | Example |
|-------|-------------|---------|
| Single-line lambda | 1 character acceptable | `key=lambda x: x.id` |
| Loop body (3-5 lines) | 1-2 characters acceptable | `for i in range(len(items))` |
| Method scope | Descriptive word(s) | `retry_count`, `matching_user` |
| Class scope | Fully descriptive phrase | `max_queue_records` |
| Module/global scope | Complete, searchable phrase | `DEFAULT_CONNECTION_TIMEOUT_MS` |

### Constants Must Be Named

```python
# BAD: What does 5 mean? What does 86400 mean?
if retry_count > 5: ...
expiry_s = 7 * 86400

# GOOD: Self-documenting
MAX_RETRY_COUNT = 5
CACHE_EXPIRY_DAYS = 7
SECONDS_PER_DAY = 86400

if retry_count > MAX_RETRY_COUNT: ...
expiry_s = CACHE_EXPIRY_DAYS * SECONDS_PER_DAY
```

---

## Class Names vs. Method Names

### Class Names: Nouns and Noun Phrases

Classes represent things. Their names should be nouns or noun phrases.

| Good | Bad | Why |
|------|-----|-----|
| `Customer` | `CustomerManager` | Manager is vague -- what does it manage? |
| `WikiPage` | `WebPage` | More specific to the domain |
| `AddressParser` | `ParseAddress` | Noun phrase, not a verb |
| `InvoiceRepository` | `InvoiceProcessor` | Processor is vague -- what processing? |
| `Account` | `AccountData` | Data suffix is noise |

**Avoid:** `Manager`, `Processor`, `Data`, `Info` -- these are weasel words that indicate the class has no clear responsibility.

An exception class ends in `Error` (`SymbolicRefusalError`, not `SymbolicRefusal`). A type alias is a noun in `PascalCase`. A whole simulation's input is a `Config` (`SimConfig`); a named block of one mechanism's parameters inside it is `Settings` (`DcqcnSettings`); `options` names only a third-party library's own options.

### Method Names: Verbs and Verb Phrases

Methods represent actions. Their names should be verbs or verb phrases.

| Good | Bad | Why |
|------|-----|-----|
| `save()` | `do_save()` | `do` prefix is noise |
| `calculate_tax()` | `tax()` | Verb clarifies it computes, not stores |
| `is_valid()` | `check_valid()` | Boolean accessor follows `is`/`has`/`can` convention |
| `from_json(text)` | `parse(text)` | Static factory name describes transformation; a constructor from another form is always `from_<form>` (`from_yaml`, `from_path`), never `of` |
| `delete_expired_sessions()` | `cleanup()` | Specific about what gets cleaned |

A new function or method name starts with a verb, not a noun that names what it returns (`calculate_serialization_ns()`, not `serialization_ns()`). The verb list is open (`fit_`, `split_`, `price_`, `wrap_`), but a concept that has a word in the One Word Per Concept table takes that word. A `@property` is read like a field, so it is a noun. A method a third-party base class or protocol calls keeps the third party's name.

### Accessor, Mutator, and Predicate Conventions

```python
get_name()            # accessor: get + what it returns (a `@property` is a noun: `name`)
set_name(name)        # mutator: set + what it changes
is_empty()            # predicates: is/has/can + condition
has_permission(role)
try_parse_number(reader, out)  # acts, then returns whether it succeeded
```

Every Boolean (function, member, variable, parameter) is a predicate. A Boolean with no side effect starts with a predicate word (`is_`, `has_`, `can_`, `should_`, `does_`, `are_`, `was_`, `needs_`). A function that acts (writes an out-parameter, records an error) and returns whether it succeeded is `try_<verb phrase>`. A predicate word never names a non-Boolean (an index, a count, a column of integers that holds counts or ids). A value that only ever holds 0 or 1 for false or true is a Boolean, whatever type stores it (an `int64_t` flag word, an int column), so it takes a predicate word. An out-parameter may be named `out` (as in `try_parse_number`).

### Test Names

A test file is `test_<feature>.py`. A test name is `test_<subject>_<scenario or behaviour>` in at most six words, never a sentence: the subject is the feature or contract under test, never a private helper (`test_cubin_key_changes_with_spec`), a behaviour is a present-tense verb, and a test of a refused input says `rejects` (`test_sweep_rejects_malformed`).

---

## Naming Conventions by Language

### Python
- `UPPER_SNAKE_CASE` for constants: `MAX_RETRY_COUNT`, `DEFAULT_TIMEOUT_NS`. A constant is a module-level or class-level name bound once and never rebound or mutated: a number, a string, a compiled regex, a tuple, a frozenset, a dict that is only read. Enum members are constants. A registry that code adds to is not a constant: `lower_snake`.
- A script's entry point is `main`, the Python convention (`if __name__ == "__main__": main()`).
- argparse's parsed namespace is `arguments`. `*args` and `**kwargs` in a signature stay: they are Python's own words, like `self` and `cls`.
- A CLI flag is the attribute it sets in kebab case, in the same words (`--request-count` sets `request_count`). A pytest fixture is named like the variable it provides.

### C++/CUDA
- `lower_snake` for functions, variables, members, constants and enumerators: `calculate_total`, `max_retry_count`
- `PascalCase` for types: `FlowState`, `SectionPacker`
- `UPPER_SNAKE_CASE` for preprocessor macros: `ULTRASIM_FIELD`
- A device helper is a verb phrase like any function: `atomic_raise_to`, not `atomic_max`

---

## The Pick-One-Word-Per-Concept Rule

Using different words for the same abstract concept is confusing.

| Inconsistent | Consistent | Rule |
|-------------|------------|------|
| `controller` / `manager` / `driver` | Pick `controller` everywhere | One word for the coordination role |
| `remove` / `delete` / `destroy` | `delete` for permanent, `remove` for detach | Different words when semantics differ |
| `most` / `least` / `max` / `min` / `limit` / `fewest` / `cap` / `floor` / `budget` | `max_<thing>` / `min_<thing>` | One word pair for a value that bounds a comparison or a clamp; never `most` or `least`. `floor` as arithmetic (`floor_divide`) is not a limit |
| `fetch` / `retrieve` / `get` / `read` / `load` | `get` for a value in memory; `read` for input from a file, stream, process or device | Different words only because I/O differs |
| `create` / `make` / `build` / `new` | `create` when the call has an effect outside the value it returns (a process, file, directory, device or OS resource, a registration); `build` when it only assembles a value in memory | Test the body, not the type |
| `compute` / `calculate` | `calculate` | `compute` is a domain noun (compute operations, `compute_ns`), so as a verb it is a pun. A third-party override (`compute_log_prob`) keeps its name |
| `parse` / `decode` (of text) | `parse` for text or bytes to a structure; `format` for a structure to text (`describe`, `render`) | |
| `write` / `emit` / `dump` / `save` | `write` | One word for output to a file, stream or socket |
| `check` / `validate` / `verify` / `ensure` / `assert` | `check` | Raises when the condition fails; returns nothing |
| `find` / `lookup` / `search` / `list` / `select` / `filter` | `find` may return no match; `list` returns every member of a known set; `select` keeps the members of a given collection that pass a rule | Three meanings, three words |
| `count` / `num` | `count_<things>()` returns a count | A count variable's name is in the last-word table |
| `measure` / `probe` / `time` | `measure` | Runs on hardware and records a time or a size |

One standard term per thing holds in code, file names and messages alike. The table guides new names; do not rename existing names only to unify their words.

---

## Solution Domain vs. Problem Domain Names

**Use solution domain names** when the concept is a well-known computer science term:
- `Queue`, `Stack`, `HashMap`, `Factory`, `Visitor`, `Iterator`
- Fellow programmers will recognize these instantly

**Use problem domain names** when the concept belongs to the business:
- `Invoice`, `Shipment`, `PolicyHolder`, `ClaimAdjuster`
- Domain experts and future maintainers will understand these

**The priority:** Problem domain names first, solution domain names second. Code that reads in business terms is easier for the whole team -- developers, testers, product managers -- to discuss and verify.

---

## Common Anti-Patterns

### Names to Avoid

| Anti-pattern | Example | Problem |
|-------------|---------|---------|
| **Single letter** | `a`, `b`, `t` | Meaningless outside tiny loops |
| **Abbreviation** | `acct`, `mgr`, `btn`, `usr`, `lk_w`, `rel_t` | An abbreviation a reader cannot expand without reading the code costs hours; spell it out. These stay: the domain's (`gpu`, `tp`, `nic`, `kv`, `qps`, `id`, `config`, `spec`), the units, the common programming ones (`idx`, `ptr`, `src`, `dst`, `tmp`, `args`, `params`, `env`, `prev`, `cur`, `msg`, `num_`, `n_`), and a short name in a scope of a few lines (`q`, `ev`, `dt`) |
| **Noise word** | `item`, `each`, `found`, `stuff`, `thing`, `helper`, `util`, `result` in a wide scope | Says it holds something, not what |
| **Numbered series** | `arg1`, `arg2`, `arg3` | Provides no information about each argument's role |
| **Mental mapping** | `r` means URL (in the author's head) | Forces readers to maintain a mental translation table |
| **Puns** | `add` meaning both "concatenate" and "insert" | Same word, different semantics creates confusion |
| **Possession or route ending** | `layer_of`, `rank_for`, `bytes_from` | Says whose, not what; name what it holds. No name ends in `_of`, `_through`, `_for`, `_from`, `_by` or `_with`; `_at`, `_before`, `_after`, `_on`, `_in` and `_into` are allowed |
