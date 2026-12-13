use std::collections::VecDeque;

use rayon::prelude::*;
use regex::Regex;
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeepSeparator {
    None,
    Start,
    End,
}

#[derive(Debug, Clone)]
pub struct SplitterConfig {
    pub chunk_size: usize,
    pub chunk_overlap: usize,
    pub keep_separator: KeepSeparator,
    pub is_separator_regex: bool,
    pub strip_whitespace: bool,
}

impl SplitterConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.chunk_size == 0 {
            return Err("chunk_size must be > 0".to_string());
        }
        if self.chunk_overlap > self.chunk_size {
            return Err(format!(
                "Got a larger chunk overlap ({}) than chunk size ({}), should be smaller.",
                self.chunk_overlap, self.chunk_size
            ));
        }
        Ok(())
    }
}

/// Precompiled separator (literal + optional compiled Rust NFA regex, compiled once at `__init__`).
#[derive(Debug, Clone)]
pub struct CompiledSeparator {
    pub raw: String,
    pub regex: Option<Regex>,
}

impl CompiledSeparator {
    pub fn new(raw: String, is_regex: bool) -> Result<Self, String> {
        let regex = if is_regex && !raw.is_empty() {
            Some(Regex::new(&raw).map_err(|e| format!("Invalid separator regex {raw:?}: {e}"))?)
        } else {
            None
        };
        Ok(Self { raw, regex })
    }

    #[inline]
    pub fn is_match(&self, text: &str) -> bool {
        if self.raw.is_empty() {
            return true;
        }
        match &self.regex {
            Some(re) => re.is_match(text),
            None => text.contains(self.raw.as_str()),
        }
    }
}

#[inline]
fn char_len(s: &str) -> usize {
    if s.is_ascii() {
        s.len()
    } else {
        s.chars().count()
    }
}

/// Zero-copy `&str` split using a precompiled literal or NFA regex separator.
fn split_slices<'a>(
    text: &'a str,
    sep: &CompiledSeparator,
    keep_separator: KeepSeparator,
) -> Vec<&'a str> {
    if sep.raw.is_empty() {
        let mut out = Vec::with_capacity(text.len());
        for (idx, ch) in text.char_indices() {
            out.push(&text[idx..idx + ch.len_utf8()]);
        }
        return out;
    }

    if let Some(ref re) = sep.regex {
        let mut splits = Vec::new();
        let mut last = 0usize;
        match keep_separator {
            KeepSeparator::None => {
                for m in re.find_iter(text) {
                    let piece = &text[last..m.start()];
                    if !piece.is_empty() {
                        splits.push(piece);
                    }
                    last = m.end();
                }
                if last < text.len() {
                    splits.push(&text[last..]);
                }
            }
            KeepSeparator::Start => {
                let mut matches = re.find_iter(text).peekable();
                if let Some(first) = matches.peek() {
                    if first.start() > 0 {
                        splits.push(&text[..first.start()]);
                    }
                } else if !text.is_empty() {
                    splits.push(text);
                    return splits;
                }
                while let Some(m) = matches.next() {
                    let next_start = matches.peek().map_or(text.len(), |n| n.start());
                    let piece = &text[m.start()..next_start];
                    if !piece.is_empty() {
                        splits.push(piece);
                    }
                }
            }
            KeepSeparator::End => {
                for m in re.find_iter(text) {
                    let piece = &text[last..m.end()];
                    if !piece.is_empty() {
                        splits.push(piece);
                    }
                    last = m.end();
                }
                if last < text.len() {
                    splits.push(&text[last..]);
                }
            }
        }
        return splits;
    }

    // Fast literal separator path (zero allocations!)
    let lit = sep.raw.as_str();
    let mut splits = Vec::new();
    match keep_separator {
        KeepSeparator::None => {
            for part in text.split(lit) {
                if !part.is_empty() {
                    splits.push(part);
                }
            }
        }
        KeepSeparator::Start => {
            let mut iter = text.match_indices(lit).peekable();
            if let Some(&(first_idx, _)) = iter.peek() {
                if first_idx > 0 {
                    splits.push(&text[..first_idx]);
                }
            } else if !text.is_empty() {
                splits.push(text);
                return splits;
            }
            while let Some((idx, _)) = iter.next() {
                let next_idx = iter.peek().map_or(text.len(), |&(n, _)| n);
                let piece = &text[idx..next_idx];
                if !piece.is_empty() {
                    splits.push(piece);
                }
            }
        }
        KeepSeparator::End => {
            let mut last = 0usize;
            for (idx, matched) in text.match_indices(lit) {
                let end = idx + matched.len();
                let piece = &text[last..end];
                if !piece.is_empty() {
                    splits.push(piece);
                }
                last = end;
            }
            if last < text.len() {
                splits.push(&text[last..]);
            }
        }
    }
    splits
}

fn join_docs(
    docs: &VecDeque<(&str, usize)>,
    separator: &str,
    strip_whitespace: bool,
) -> Option<String> {
    if docs.is_empty() {
        return None;
    }
    let total_bytes: usize = docs.iter().map(|(s, _)| s.len()).sum::<usize>()
        + separator.len() * docs.len().saturating_sub(1);
    let mut joined = String::with_capacity(total_bytes);
    for (idx, (s, _)) in docs.iter().enumerate() {
        if idx > 0 {
            joined.push_str(separator);
        }
        joined.push_str(s);
    }
    if strip_whitespace {
        let trimmed = joined.trim();
        if trimmed.is_empty() {
            None
        } else if trimmed.len() == joined.len() {
            Some(joined)
        } else {
            Some(trimmed.to_string())
        }
    } else if joined.is_empty() {
        None
    } else {
        Some(joined)
    }
}

/// Zero-copy `&str` sliding-window merge matching `langchain_text_splitters.base.TextSplitter._merge_splits`.
fn merge_slice_splits(splits: &[&str], separator: &str, cfg: &SplitterConfig) -> Vec<String> {
    let sep_len = char_len(separator);
    let mut docs: Vec<String> = Vec::new();
    let mut current_doc: VecDeque<(&str, usize)> = VecDeque::new();
    let mut total: usize = 0;

    for &d in splits {
        let len = char_len(d);
        let extra_sep = if !current_doc.is_empty() { sep_len } else { 0 };
        if total + len + extra_sep > cfg.chunk_size && !current_doc.is_empty() {
            if let Some(doc) = join_docs(&current_doc, separator, cfg.strip_whitespace) {
                docs.push(doc);
            }
            while total > cfg.chunk_overlap
                || (total + len + if !current_doc.is_empty() { sep_len } else { 0 }
                    > cfg.chunk_size
                    && total > 0)
            {
                if let Some((_, popped_len)) = current_doc.pop_front() {
                    let drop_sep = if !current_doc.is_empty() { sep_len } else { 0 };
                    total = total.saturating_sub(popped_len + drop_sep);
                } else {
                    break;
                }
            }
        }
        let add_sep = if !current_doc.is_empty() { sep_len } else { 0 };
        current_doc.push_back((d, len));
        total += len + add_sep;
    }

    if let Some(doc) = join_docs(&current_doc, separator, cfg.strip_whitespace) {
        docs.push(doc);
    }
    docs
}

/// Drop-in `CharacterTextSplitter.split_text` using a precompiled separator.
pub fn split_character_compiled(
    text: &str,
    sep: &CompiledSeparator,
    cfg: &SplitterConfig,
) -> Result<Vec<String>, String> {
    cfg.validate()?;
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let splits = split_slices(text, sep, cfg.keep_separator);
    let merge_sep = if cfg.keep_separator != KeepSeparator::None {
        ""
    } else {
        sep.raw.as_str()
    };
    Ok(merge_slice_splits(&splits, merge_sep, cfg))
}

/// Iterative (zero call-stack recursion!) `RecursiveCharacterTextSplitter.split_text`
/// using precompiled separators — immune to stack overflow even with 25,000+ separators.
pub fn split_recursive_compiled(
    text: &str,
    separators: &[CompiledSeparator],
    cfg: &SplitterConfig,
) -> Result<Vec<String>, String> {
    cfg.validate()?;
    if text.is_empty() {
        return Ok(Vec::new());
    }

    enum WorkItem<'a> {
        Split {
            slice: &'a str,
            sep_start: usize,
        },
        EmitMerged {
            chunks: Vec<&'a str>,
            merge_sep: &'a str,
        },
        EmitSingle(&'a str),
    }

    let mut final_chunks: Vec<String> = Vec::new();
    let mut stack: Vec<WorkItem<'_>> = vec![WorkItem::Split {
        slice: text,
        sep_start: 0,
    }];

    while let Some(item) = stack.pop() {
        match item {
            WorkItem::EmitMerged { chunks, merge_sep } => {
                final_chunks.extend(merge_slice_splits(&chunks, merge_sep, cfg));
            }
            WorkItem::EmitSingle(s) => {
                final_chunks.push(s.to_string());
            }
            WorkItem::Split { slice, sep_start } => {
                let seps = &separators[sep_start..];
                if seps.is_empty() {
                    final_chunks.push(slice.to_string());
                    continue;
                }

                let mut chosen_idx = seps.len() - 1;
                let mut next_sep_start = separators.len();
                for (offset, s) in seps.iter().enumerate() {
                    if s.raw.is_empty() || s.is_match(slice) {
                        chosen_idx = offset;
                        next_sep_start = sep_start + offset + 1;
                        break;
                    }
                }
                let chosen = &seps[chosen_idx];
                let splits = split_slices(slice, chosen, cfg.keep_separator);
                let merge_sep = if cfg.keep_separator != KeepSeparator::None {
                    ""
                } else {
                    chosen.raw.as_str()
                };

                // Build ordered sub-items, then push onto LIFO stack in reverse order
                let mut pending: Vec<WorkItem<'_>> = Vec::new();
                let mut good_splits: Vec<&str> = Vec::new();

                for s in splits {
                    if char_len(s) < cfg.chunk_size {
                        good_splits.push(s);
                    } else {
                        if !good_splits.is_empty() {
                            pending.push(WorkItem::EmitMerged {
                                chunks: std::mem::take(&mut good_splits),
                                merge_sep,
                            });
                        }
                        if next_sep_start >= separators.len() {
                            pending.push(WorkItem::EmitSingle(s));
                        } else {
                            pending.push(WorkItem::Split {
                                slice: s,
                                sep_start: next_sep_start,
                            });
                        }
                    }
                }
                if !good_splits.is_empty() {
                    pending.push(WorkItem::EmitMerged {
                        chunks: good_splits,
                        merge_sep,
                    });
                }

                for p in pending.into_iter().rev() {
                    stack.push(p);
                }
            }
        }
    }

    Ok(final_chunks)
}

/// Parallel GIL-released batch splitting for `CharacterTextSplitter`.
pub fn split_character_batch(
    texts: &[String],
    sep: &CompiledSeparator,
    cfg: &SplitterConfig,
) -> Result<Vec<Vec<String>>, String> {
    cfg.validate()?;
    texts
        .par_iter()
        .map(|t| split_character_compiled(t, sep, cfg))
        .collect()
}

/// Parallel GIL-released batch splitting for `RecursiveCharacterTextSplitter`.
pub fn split_recursive_batch(
    texts: &[String],
    separators: &[CompiledSeparator],
    cfg: &SplitterConfig,
) -> Result<Vec<Vec<String>>, String> {
    cfg.validate()?;
    texts
        .par_iter()
        .map(|t| split_recursive_compiled(t, separators, cfg))
        .collect()
}

#[derive(Debug, Clone)]
pub struct MarkdownChunk {
    pub content: String,
    pub metadata: Vec<(String, String)>,
}

fn meta_is_subset(sub: &[(String, String)], sup: &[(String, String)]) -> bool {
    sub.len() < sup.len() && sub.iter().all(|item| sup.contains(item))
}

/// Drop-in `MarkdownHeaderTextSplitter.split_text` (fenced-code-block aware, O(n)).
pub fn split_markdown_headers(
    text: &str,
    headers_to_split_on: &[(String, String)],
    return_each_line: bool,
    strip_headers: bool,
) -> Vec<MarkdownChunk> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut sorted_headers: Vec<(String, String)> = headers_to_split_on.to_vec();
    sorted_headers.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

    let mut lines_with_meta: Vec<(String, Vec<(String, String)>)> = Vec::new();
    let mut current_content: Vec<String> = Vec::new();
    let mut current_meta: Vec<(String, String)> = Vec::new();
    let mut header_stack: Vec<(usize, String, String)> = Vec::new();
    let mut initial_meta: Vec<(String, String)> = Vec::new();

    let mut in_code_block = false;
    let mut opening_fence: &str = "";

    let flush_current = |content: &mut Vec<String>,
                         meta: &Vec<(String, String)>,
                         out: &mut Vec<(String, Vec<(String, String)>)>| {
        if !content.is_empty() {
            out.push((content.join("\n"), meta.clone()));
            content.clear();
        }
    };

    for raw_line in text.split('\n') {
        let stripped_line = raw_line.trim();
        let cleaned_line: String = stripped_line
            .chars()
            .filter(|&c| !c.is_control() || c == '\t')
            .collect();

        if !in_code_block {
            if cleaned_line.starts_with("```") && cleaned_line.matches("```").count() == 1 {
                in_code_block = true;
                opening_fence = "```";
            } else if cleaned_line.starts_with("~~~") && cleaned_line.matches("~~~").count() == 1 {
                in_code_block = true;
                opening_fence = "~~~";
            }
        } else if cleaned_line.starts_with(opening_fence) {
            in_code_block = false;
            opening_fence = "";
        }

        if in_code_block {
            current_content.push(stripped_line.to_string());
            continue;
        }

        let mut matched_header: Option<(usize, &str, String)> = None;
        for (sep, name) in &sorted_headers {
            if let Some(rest) = cleaned_line.strip_prefix(sep.as_str()) {
                if rest.is_empty() || rest.starts_with(' ') {
                    let level = sep.chars().filter(|&c| c == '#').count();
                    matched_header = Some((level, name.as_str(), rest.trim().to_string()));
                    break;
                }
            }
        }

        if let Some((level, name, title)) = matched_header {
            if level > 0 {
                while let Some(&(top_level, _, _)) = header_stack.last() {
                    if top_level >= level {
                        header_stack.pop();
                    } else {
                        break;
                    }
                }
                header_stack.push((level, name.to_string(), title));
                initial_meta = header_stack
                    .iter()
                    .map(|(_, k, v)| (k.clone(), v.clone()))
                    .collect();
            }

            flush_current(&mut current_content, &current_meta, &mut lines_with_meta);
            if !strip_headers {
                current_content.push(cleaned_line);
            }
        } else if !cleaned_line.is_empty() {
            current_content.push(stripped_line.to_string());
        } else if !current_content.is_empty() {
            flush_current(&mut current_content, &current_meta, &mut lines_with_meta);
        }
        current_meta = initial_meta.clone();
    }

    flush_current(&mut current_content, &current_meta, &mut lines_with_meta);

    if return_each_line {
        return lines_with_meta
            .into_iter()
            .map(|(content, metadata)| MarkdownChunk { content, metadata })
            .collect();
    }

    // Aggregate lines into chunks matching LangChain's `aggregate_lines_to_chunks`:
    // also merge preceding header-only block when `!strip_headers` and its metadata is a strict subset.
    let mut aggregated: Vec<MarkdownChunk> = Vec::new();
    for (content, metadata) in lines_with_meta {
        if let Some(last) = aggregated.last_mut() {
            if last.metadata == metadata {
                last.content.push_str("  \n");
                last.content.push_str(&content);
                continue;
            }
            if !strip_headers
                && !last.content.contains('\n')
                && meta_is_subset(&last.metadata, &metadata)
            {
                last.content.push_str("  \n");
                last.content.push_str(&content);
                last.metadata = metadata;
                continue;
            }
        }
        aggregated.push(MarkdownChunk { content, metadata });
    }
    aggregated
}

/// Exact serialized length of a JSON string under Python's `json.dumps(s, ensure_ascii=...)`.
fn py_json_str_len(s: &str, ensure_ascii: bool) -> usize {
    let mut len = 2usize; // surrounding quotes
    for ch in s.chars() {
        let code = ch as u32;
        if ch == '"' || ch == '\\' || matches!(ch, '\x08' | '\x0c' | '\n' | '\r' | '\t') {
            len += 2;
        } else if code < 0x20 {
            len += 6; // \u00XX
        } else if ensure_ascii && code > 0x7F {
            if code > 0xFFFF {
                len += 12; // UTF-16 surrogate pair \uXXXX\uYYYY
            } else {
                len += 6; // \uXXXX
            }
        } else {
            len += 1;
        }
    }
    len
}

/// Exact serialized character length of any `serde_json::Value` matching Python's `json.dumps`
/// (`": "` and `", "` separators, `ensure_ascii` escaping). Iterative — safe on deep JSON.
fn py_json_value_len(val: &Value, ensure_ascii: bool) -> usize {
    let mut total = 0usize;
    let mut stack: Vec<&Value> = vec![val];
    while let Some(v) = stack.pop() {
        match v {
            Value::Null => total += 4,
            Value::Bool(true) => total += 4,
            Value::Bool(false) => total += 5,
            Value::Number(n) => total += n.to_string().len(),
            Value::String(s) => total += py_json_str_len(s, ensure_ascii),
            Value::Array(arr) => {
                total += 2; // []
                if arr.len() > 1 {
                    total += 2 * (arr.len() - 1); // ", "
                }
                for item in arr {
                    stack.push(item);
                }
            }
            Value::Object(map) => {
                total += 2; // {}
                if map.len() > 1 {
                    total += 2 * (map.len() - 1); // ", "
                }
                for (k, child) in map {
                    total += py_json_str_len(k, ensure_ascii) + 2; // key + ": "
                    stack.push(child);
                }
            }
        }
    }
    total
}

fn convert_lists_to_dicts(root: Value) -> Value {
    match root {
        Value::Array(arr) => {
            let mut map = Map::new();
            for (i, item) in arr.into_iter().enumerate() {
                map.insert(i.to_string(), convert_lists_to_dicts(item));
            }
            Value::Object(map)
        }
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                out.insert(k, convert_lists_to_dicts(v));
            }
            Value::Object(out)
        }
        other => other,
    }
}

/// Iterative insertion into a nested `Map` returning the exact serialized byte/char delta
/// added to the chunk under Python `json.dumps(..., ensure_ascii=...)` — O(depth), zero cloning!
fn insert_nested_with_delta(
    root: &mut Map<String, Value>,
    path: &[String],
    value: Value,
    val_len: usize,
    ensure_ascii: bool,
) -> usize {
    let mut cur = root;
    let mut delta = 0usize;
    let last_idx = path.len() - 1;
    for (idx, seg) in path.iter().enumerate() {
        let is_last = idx == last_idx;
        let existed = cur.contains_key(seg);
        if is_last {
            if !existed {
                if !cur.is_empty() {
                    delta += 2; // ", "
                }
                delta += py_json_str_len(seg, ensure_ascii) + 2 + val_len; // "k": v
            }
            cur.insert(seg.clone(), value);
            break;
        } else {
            if !existed {
                if !cur.is_empty() {
                    delta += 2; // ", "
                }
                delta += py_json_str_len(seg, ensure_ascii) + 2 + 2; // "k": {}
                cur.insert(seg.clone(), Value::Object(Map::new()));
            }
            match cur.get_mut(seg) {
                Some(Value::Object(child)) => cur = child,
                _ => break,
            }
        }
    }
    delta
}

/// Compute exact size delta of inserting `path -> val_len` into `root` WITHOUT mutating or cloning `root`.
fn preview_nested_delta(
    root: &Map<String, Value>,
    path: &[String],
    val_len: usize,
    ensure_ascii: bool,
) -> usize {
    let mut cur = Some(root);
    let mut delta = 0usize;
    let last_idx = path.len() - 1;
    for (idx, seg) in path.iter().enumerate() {
        let is_last = idx == last_idx;
        if let Some(map) = cur {
            if let Some(existing) = map.get(seg) {
                if is_last {
                    return delta;
                }
                cur = existing.as_object();
                continue;
            }
            if !map.is_empty() {
                delta += 2; // ", "
            }
        }
        if is_last {
            delta += py_json_str_len(seg, ensure_ascii) + 2 + val_len;
        } else {
            delta += py_json_str_len(seg, ensure_ascii) + 2 + 2; // "k": {}
            cur = None;
        }
    }
    delta
}

fn split_json_walk(
    data: &Value,
    path: &mut Vec<String>,
    chunks: &mut Vec<(Map<String, Value>, usize)>,
    max_chunk_size: usize,
    min_chunk_size: usize,
    ensure_ascii: bool,
) {
    if let Value::Object(map) = data {
        for (k, v) in map {
            path.push(k.clone());
            let v_len = py_json_value_len(v, ensure_ascii);
            let (cur_map, cur_size) = chunks.last().unwrap();
            let delta = preview_nested_delta(cur_map, path, v_len, ensure_ascii);
            let new_size = cur_size + delta;

            if new_size > max_chunk_size {
                if matches!(v, Value::Object(m) if !m.is_empty()) {
                    if *cur_size >= min_chunk_size {
                        chunks.push((Map::new(), 2)); // "{}" has length 2
                    }
                    split_json_walk(
                        v,
                        path,
                        chunks,
                        max_chunk_size,
                        min_chunk_size,
                        ensure_ascii,
                    );
                } else {
                    if !chunks.last().unwrap().0.is_empty() {
                        chunks.push((Map::new(), 2));
                    }
                    let (last_map, last_size) = chunks.last_mut().unwrap();
                    let d =
                        insert_nested_with_delta(last_map, path, v.clone(), v_len, ensure_ascii);
                    *last_size += d;
                }
            } else {
                let (last_map, last_size) = chunks.last_mut().unwrap();
                let d = insert_nested_with_delta(last_map, path, v.clone(), v_len, ensure_ascii);
                *last_size += d;
            }
            path.pop();
        }
    }
}

/// O(N) drop-in `RecursiveJsonSplitter.split_json` with exact Python `json.dumps` sizing.
pub fn split_json_str(
    json_str: &str,
    max_chunk_size: usize,
    min_chunk_size: Option<usize>,
    convert_lists: bool,
    ensure_ascii: bool,
) -> Result<Vec<String>, String> {
    if max_chunk_size == 0 {
        return Err("max_chunk_size must be > 0".to_string());
    }
    let min_size = min_chunk_size.unwrap_or_else(|| max_chunk_size.saturating_sub(200).max(50));
    let mut parsed: Value =
        serde_json::from_str(json_str).map_err(|e| format!("Invalid JSON: {e}"))?;
    if convert_lists {
        parsed = convert_lists_to_dicts(parsed);
    }
    let Value::Object(ref root_map) = parsed else {
        return Err(
            "json_data must be a dict; top-level lists can be split by passing convert_lists=True."
                .to_string(),
        );
    };
    if root_map.is_empty() {
        return Ok(Vec::new());
    }

    let mut chunks: Vec<(Map<String, Value>, usize)> = vec![(Map::new(), 2)];
    let mut path = Vec::new();
    split_json_walk(
        &parsed,
        &mut path,
        &mut chunks,
        max_chunk_size,
        min_size,
        ensure_ascii,
    );

    let mut out = Vec::with_capacity(chunks.len());
    for (c, _) in chunks {
        if !c.is_empty() {
            out.push(serde_json::to_string(&Value::Object(c)).map_err(|e| e.to_string())?);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recursive_split_and_batch_work() {
        let cfg = SplitterConfig {
            chunk_size: 20,
            chunk_overlap: 4,
            keep_separator: KeepSeparator::Start,
            is_separator_regex: false,
            strip_whitespace: true,
        };
        let seps: Vec<CompiledSeparator> = ["\n\n", "\n", " ", ""]
            .iter()
            .map(|s| CompiledSeparator::new((*s).into(), false).unwrap())
            .collect();
        let chunks =
            split_recursive_compiled("hello world\n\nfoo bar baz qux", &seps, &cfg).unwrap();
        assert!(chunks.len() >= 2);
        assert!(chunks.iter().all(|c| char_len(c) <= 20));

        let batch = split_recursive_batch(
            &["alpha beta gamma delta".into(), "one two three four".into()],
            &seps,
            &cfg,
        )
        .unwrap();
        assert_eq!(batch.len(), 2);
    }

    #[test]
    fn markdown_header_splitter_respects_code_fences_and_consecutive_headers() {
        let md = "# Title\n\nIntro\n\n```python\n# not a header\nx = 1\n```\n\n## Sub\n\nBody";
        let headers = vec![("#".into(), "H1".into()), ("##".into(), "H2".into())];
        let chunks = split_markdown_headers(md, &headers, false, true);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].content.contains("# not a header"));
        assert_eq!(
            chunks[1].metadata,
            vec![("H1".into(), "Title".into()), ("H2".into(), "Sub".into())]
        );

        // strip_headers=False merges consecutive headers
        let consec = split_markdown_headers("# H1\n## H2\nbody", &headers, false, false);
        assert_eq!(consec.len(), 1);
        assert_eq!(consec[0].content, "# H1  \n## H2\nbody");
    }

    #[test]
    fn recursive_json_splitter_chunks_nested_dict_and_empty() {
        let raw = r#"{"a":{"k1":"vvvvvvvvvv","k2":"wwwwwwwwww"},"b":"zzzzzzzzzz"}"#;
        let out = split_json_str(raw, 40, Some(10), false, true).unwrap();
        assert!(out.len() >= 2);
        assert!(split_json_str("{}", 40, Some(10), false, true)
            .unwrap()
            .is_empty());
    }
}
