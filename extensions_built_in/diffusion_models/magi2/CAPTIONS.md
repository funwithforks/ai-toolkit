# MAGI-2 caption contract — the markdown the text encoder consumes

The MAGI-2 preview trainer feeds every caption through
`Qwen35TextEncoder._normalize_prompt` (`vendor/magi2/inference/model/qwen35.py:262-269`):
a caption that parses as a JSON dict/list is converted to **compact markdown**
via `json_to_compact_markdown` (:64-220); anything else is tokenized **as-is**.
Markdown captions are therefore already the final form — this document states
exactly what the JSON converter produces, so captions can be authored or
generated directly in this shape. (The holder vendors the converter verbatim,
so JSON captions also work; markdown is the fast, unambiguous path.)

## Overall rules

- Empty values are stripped before rendering (`strip_empty`, :70): empty
  strings, lists, and dicts never emit their line or field.
- Every field value is collapsed to a single line (`_one_line`) — embedded
  newlines/tabs become spaces.
- Lines are joined with `\n`; blank lines are dropped (:220).
- A document without a `global_layer` key is not converted at all (:71-76) —
  it passes through verbatim. **Markdown captions take this path.**

## Top-level JSON shape and its markdown

| JSON location | Rendered as |
|---|---|
| `global_layer.context` | `context: <text>` line, followed by |
| `global_layer.description` | `<text>` line |
| `global_layer.aesthetics.style` | `aesthetics: style=<v>; ...` (joined) |
| `global_layer.aesthetics.mood_atmosphere` | `... mood=<v> ...` (label is `mood`, key is `mood_atmosphere`) |
| `global_layer.aesthetics.color_scheme` | `... color=<v>` (label `color`, key `color_scheme`) |
| `global_layer.audio_baseline.dialogue.language` | `audio: language=<v>; ...` |
| `global_layer.audio_baseline.dialogue.speaker_tags` (list) | `... speakers=a,b,c` |
| `global_layer.audio_baseline.ambience` | `... ambience=<v>` |

All three aesthetics parts and all three audio parts are individually
optional; the header line (`aesthetics:` / `audio:`) only appears if at least
one value is present.

### Subjects — `global_layer.alive_subjects_static` (list of dicts)

Header line `subjects:` then one row per subject (:120-142):

```
 - <subject_id> | <description> (<position>; <orientation>) :: gender=<v>; age_group=<v>; ethnicity=<v>; clothing=<v>; appearance_details=<v>
```

- `id | description` — parts that are empty drop out, so ` - description` or
  ` - id` alone are valid rows; `:: ` section only if any visual attribute set.
- `(position; orientation)` parenthetical only if either is set.
- `visual_attributes` keys are taken in the fixed order listed; unknown keys
  are ignored.

### Objects — `global_layer.objects_static` (list of dicts)

Header `objects:` then (:144-158):

```
 - <object_id> | <description> :: <shape_and_color>; <position>
```

### Timeline — `dynamic_layer.timeline_segments` (list of dicts)

Header `timeline:`, then per segment (:160-215):

```
 - <timestamp_range> <segment_description>
   - dialogue <speaker>: <text> (<timestamp>)
   - action <subject_id>: <primary_action>; <interaction>; <facial_expression>
   - objects <object_id>: <state_change>; <motion_detail>
```

- Segment head reads `segment_basic_info.timestamp_range` /
  `segment_basic_info.segment_description`; either may be absent.
- Dialogue lines come from `audio.dialogue_lines[]` (`speaker`, `text`,
  `timestamp`); the `(timestamp)` tail only if present; text-less lines drop.
- Actions come from `alive_subjects[]` → `action.{primary_action,
  interaction, facial_expression}`; joined with `; ` after `action <id>: `.
- Object dynamics from `objects[]` → `dynamic_state.{state_change,
  motion_detail}`.
- Indentation is exactly 3 spaces under the segment head.

### Reference layer — `reference_layer` (list)

Each item is appended with `str()` as its own line, whitespace-only entries
dropped (:217-218).

## Tokenization facts the caption text must respect

- No chat template, no instruction wrapper — the tokenized string is the
  normalized caption verbatim (:317-333).
- Tokenizer: release `text_encoder/` tokenizer, right padding, longest batch,
  truncation at **7000 tokens (hard cap — captions beyond it are cut, not
  summarized)**.
- CJK codepoints are isolated as single characters before the stock
  pre-tokenizer runs (ranges: U+1100-11FF, U+2E80-U+A4CF, U+A840-U+D7AF,
  U+F900-U+FAFF, U+FE30-U+FE4F, U+FF65-U+FFDC, U+20000-U+2FFFF); the holder
  installs this wrap itself, so caption authors do nothing about it.
- Embedding consumed by the DiT: output of **layer 62 of 64**
  (`hidden_states[-3]`, pre-final-norm), width 5120, bf16.
