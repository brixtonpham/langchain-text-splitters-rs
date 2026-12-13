use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::core::{self, CompiledSeparator, KeepSeparator, SplitterConfig};

fn parse_keep_sep(mode: &str) -> PyResult<KeepSeparator> {
    match mode {
        "none" => Ok(KeepSeparator::None),
        "start" => Ok(KeepSeparator::Start),
        "end" => Ok(KeepSeparator::End),
        other => Err(PyValueError::new_err(format!(
            "Invalid keep_separator mode: {other}"
        ))),
    }
}

#[pyclass(
    frozen,
    name = "CharacterSplitterEngine",
    module = "langchain_text_splitters_rs._core"
)]
pub struct PyCharacterSplitterEngine {
    separator: CompiledSeparator,
    cfg: SplitterConfig,
}

#[pymethods]
impl PyCharacterSplitterEngine {
    #[new]
    #[pyo3(signature = (separator, chunk_size, chunk_overlap, keep_separator, is_separator_regex, strip_whitespace))]
    fn new(
        separator: String,
        chunk_size: usize,
        chunk_overlap: usize,
        keep_separator: String,
        is_separator_regex: bool,
        strip_whitespace: bool,
    ) -> PyResult<Self> {
        let cfg = SplitterConfig {
            chunk_size,
            chunk_overlap,
            keep_separator: parse_keep_sep(&keep_separator)?,
            is_separator_regex,
            strip_whitespace,
        };
        cfg.validate().map_err(PyValueError::new_err)?;
        let compiled =
            CompiledSeparator::new(separator, is_separator_regex).map_err(PyValueError::new_err)?;
        Ok(Self {
            separator: compiled,
            cfg,
        })
    }

    fn split_text(&self, py: Python<'_>, text: String) -> PyResult<Vec<String>> {
        let sep = &self.separator;
        let cfg = &self.cfg;
        py.detach(|| core::split_character_compiled(&text, sep, cfg))
            .map_err(PyValueError::new_err)
    }

    fn split_texts_batch(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<Vec<String>>> {
        let sep = &self.separator;
        let cfg = &self.cfg;
        py.detach(|| core::split_character_batch(&texts, sep, cfg))
            .map_err(PyValueError::new_err)
    }
}

#[pyclass(
    frozen,
    name = "RecursiveSplitterEngine",
    module = "langchain_text_splitters_rs._core"
)]
pub struct PyRecursiveSplitterEngine {
    separators: Vec<CompiledSeparator>,
    cfg: SplitterConfig,
}

#[pymethods]
impl PyRecursiveSplitterEngine {
    #[new]
    #[pyo3(signature = (separators, chunk_size, chunk_overlap, keep_separator, is_separator_regex, strip_whitespace))]
    fn new(
        separators: Vec<String>,
        chunk_size: usize,
        chunk_overlap: usize,
        keep_separator: String,
        is_separator_regex: bool,
        strip_whitespace: bool,
    ) -> PyResult<Self> {
        let cfg = SplitterConfig {
            chunk_size,
            chunk_overlap,
            keep_separator: parse_keep_sep(&keep_separator)?,
            is_separator_regex,
            strip_whitespace,
        };
        cfg.validate().map_err(PyValueError::new_err)?;
        let mut compiled = Vec::with_capacity(separators.len());
        for s in separators {
            compiled.push(
                CompiledSeparator::new(s, is_separator_regex).map_err(PyValueError::new_err)?,
            );
        }
        Ok(Self {
            separators: compiled,
            cfg,
        })
    }

    fn split_text(&self, py: Python<'_>, text: String) -> PyResult<Vec<String>> {
        let seps = &self.separators;
        let cfg = &self.cfg;
        py.detach(|| core::split_recursive_compiled(&text, seps, cfg))
            .map_err(PyValueError::new_err)
    }

    fn split_texts_batch(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<Vec<String>>> {
        let seps = &self.separators;
        let cfg = &self.cfg;
        py.detach(|| core::split_recursive_batch(&texts, seps, cfg))
            .map_err(PyValueError::new_err)
    }
}

#[pyfunction]
#[pyo3(signature = (text, headers_to_split_on, return_each_line=false, strip_headers=true))]
fn split_markdown_headers(
    py: Python<'_>,
    text: String,
    headers_to_split_on: Vec<(String, String)>,
    return_each_line: bool,
    strip_headers: bool,
) -> PyResult<Py<PyAny>> {
    let chunks = py.detach(|| {
        core::split_markdown_headers(&text, &headers_to_split_on, return_each_line, strip_headers)
    });
    let out = PyList::empty(py);
    for ch in chunks {
        let meta = PyDict::new(py);
        for (k, v) in ch.metadata {
            meta.set_item(k, v)?;
        }
        out.append((ch.content, meta))?;
    }
    Ok(out.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (json_str, max_chunk_size=2000, min_chunk_size=None, convert_lists=false, ensure_ascii=true))]
fn split_json(
    py: Python<'_>,
    json_str: String,
    max_chunk_size: usize,
    min_chunk_size: Option<usize>,
    convert_lists: bool,
    ensure_ascii: bool,
) -> PyResult<Vec<String>> {
    py.detach(|| {
        core::split_json_str(
            &json_str,
            max_chunk_size,
            min_chunk_size,
            convert_lists,
            ensure_ascii,
        )
    })
    .map_err(PyValueError::new_err)
}

pub fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCharacterSplitterEngine>()?;
    m.add_class::<PyRecursiveSplitterEngine>()?;
    m.add_function(wrap_pyfunction!(split_markdown_headers, m)?)?;
    m.add_function(wrap_pyfunction!(split_json, m)?)?;
    Ok(())
}
