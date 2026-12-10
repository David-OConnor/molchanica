//! Replace the molecule in an entered input, keeping the rest. For the quantum chemistry window's
//! text input modes. `rows` are `* xyz` rows: element, then x, y, z in Å.

use std::ops::Range;

use super::{rustiq::toml_string, xtb_qc};

/// Where an ORCA input's geometry goes.
pub enum OrcaGeometry {
    /// The input, with its `* xyz` rows replaced.
    Text(String),
    /// The file the input reads it from, e.g. with `* xyzfile 0 1 mol.xyz`.
    File(String),
}

/// Replace the rows of an ORCA input's first `* xyz` block, or name the file `* xyzfile` reads.
pub fn orca(text: &str, rows: &str) -> Result<OrcaGeometry, String> {
    let lines = line_ranges(text);
    let header = lines
        .iter()
        .position(|r| {
            let line = text[r.clone()].trim();
            line.starts_with('*') && line.len() > 1
        })
        .ok_or("The input has no * xyz or * xyzfile line.")?;
    let words: Vec<&str> = text[lines[header].clone()].trim()[1..]
        .split_whitespace()
        .collect();

    match words[0].to_ascii_lowercase().as_str() {
        "xyzfile" => match words.get(3) {
            Some(file) => Ok(OrcaGeometry::File(file.trim_matches('"').to_owned())),
            None => Err("The * xyzfile line names no file.".into()),
        },
        "xyz" => {
            let close = lines[header + 1..]
                .iter()
                .position(|r| text[r.clone()].trim() == "*")
                .ok_or("The * xyz block has no closing *.")?;
            let body = lines[header].end + 1..lines[header + 1 + close].start;

            Ok(OrcaGeometry::Text(splice(
                text,
                body.clone(),
                &replace_rows(&text[body], rows, ""),
            )))
        }
        kind => Err(format!(
            "Only * xyz and * xyzfile geometries can be replaced, not * {kind}."
        )),
    }
}

/// Replace a RustiQ runfile's `[molecule]` geometry with the XYZ itself, in Å.
pub fn rustiq(text: &str, rows: &str, title: &str) -> Result<String, String> {
    let geometry =
        molecule_value(text, "geometry").ok_or("The runfile has no [molecule] geometry.")?;
    let xyz = xtb_qc::xyz(rows, title, usize::MAX);
    let text = splice(text, geometry, &toml_string(&xyz));

    Ok(match molecule_value(&text, "units") {
        Some(units) => splice(&text, units, "\"Angstrom\""),
        None => text,
    })
}

/// Replace the atoms of a Psithon `molecule {…}` block, or of a `psi4.geometry("""…""")` call.
pub fn psi4(text: &str, rows: &str) -> Result<String, String> {
    let lines = line_ranges(text);
    let psithon = lines.iter().position(|r| {
        let line = text[r.clone()].trim();
        line.ends_with('{')
            && line
                .strip_prefix("molecule")
                .is_some_and(|rest| rest.starts_with(|c: char| c.is_whitespace() || c == '{'))
    });

    if let Some(open) = psithon {
        let close = lines[open + 1..]
            .iter()
            .position(|r| text[r.clone()].trim_start().starts_with('}'))
            .ok_or("The molecule block has no closing }.")?;
        let body = lines[open].end + 1..lines[open + 1 + close].start;

        return Ok(splice(
            text,
            body.clone(),
            &replace_rows(&text[body], rows, "  "),
        ));
    }

    let literals = python_literals(text);
    let call = find_code(text, &literals, "geometry", |rest| {
        rest.trim_start().starts_with('(')
    })
    .ok_or("The input has no molecule block or psi4.geometry call.")?;
    let open = call + text[call..].find('(').unwrap_or_default() + 1;
    let start = open + text[open..].len() - text[open..].trim_start().len();
    let content = triple_content(text, &literals, start)
        .ok_or("psi4.geometry's argument must be a triple-quoted string.")?;

    Ok(splice(
        text,
        content.clone(),
        &replace_rows(&text[content], rows, ""),
    ))
}

/// Replace the `atom=` geometry of a PySCF script, and set its `unit=`, if any, to Å.
pub fn pyscf(text: &str, rows: &str) -> Result<String, String> {
    let literals = python_literals(text);
    let atom = find_code(text, &literals, "atom", assignment).ok_or("The input has no atom=.")?;
    let value = python_value(text, &literals, atom);

    let mut text = match triple_content(text, &literals, value.start)
        .filter(|content| content.end + 3 == value.end)
    {
        Some(content) => splice(
            text,
            content.clone(),
            &replace_rows(&text[content], rows, ""),
        ),
        // As the app writes it: adjacent string literals.
        None => {
            let line = &text[text[..atom].rfind('\n').map_or(0, |i| i + 1)..];
            let indent = &line[..line.len() - line.trim_start().len()];

            let mut atoms = String::from("(\n");
            for row in rows.lines() {
                atoms += &format!("{indent}    '{}\\n'\n", row.trim_end());
            }
            atoms += &format!("{indent})");

            splice(text, value, &atoms)
        }
    };

    let literals = python_literals(&text);
    if let Some(unit) = find_code(&text, &literals, "unit", assignment) {
        let value = python_value(&text, &literals, unit);
        text = splice(&text, value, "'Angstrom'");
    }

    Ok(text)
}

/// `body` with its atom rows replaced by `rows`, indented as the first was, and any units line set
/// to Å. With no atom rows, `rows` go after the charge and multiplicity, if any. `indent`: for when
/// there's no line to take it from.
fn replace_rows(body: &str, rows: &str, indent: &str) -> String {
    let lines: Vec<&str> = body.split('\n').collect();
    let atoms: Vec<usize> = (0..lines.len()).filter(|&i| atom_row(lines[i])).collect();

    let (start, end) = match (atoms.first(), atoms.last()) {
        (Some(&first), Some(&last)) => (first, last + 1),
        _ => {
            let at = lines
                .iter()
                .position(|line| charge_row(line))
                .map_or(0, |i| i + 1);
            (at, at)
        }
    };
    let indent = atoms
        .first()
        .map(|&i| lines[i])
        .or_else(|| lines.iter().copied().find(|line| !line.trim().is_empty()))
        .map_or(indent, leading_space);

    let units = |line: &&str| {
        let word = line
            .trim_start()
            .split([' ', '\t', '='])
            .next()
            .unwrap_or_default();
        match word.eq_ignore_ascii_case("units") || word.eq_ignore_ascii_case("unit") {
            true => format!("{}units angstrom", leading_space(line)),
            false => line.to_string(),
        }
    };

    lines[..start]
        .iter()
        .map(units)
        .chain(
            rows.lines()
                .map(|row| format!("{indent}{}", row.trim_end())),
        )
        .chain(lines[end..].iter().map(units))
        .collect::<Vec<_>>()
        .join("\n")
}

/// E.g. `O 0.0 0.0 0.117` or `H1 0.0 0.757 -0.469;`.
fn atom_row(line: &str) -> bool {
    let words: Vec<&str> = line.split_whitespace().collect();

    words.len() >= 4
        && words[0].starts_with(|c: char| c.is_ascii_alphabetic() || c == '@')
        && words[1..4]
            .iter()
            .all(|word| word.trim_end_matches(';').parse::<f64>().is_ok())
}

/// E.g. `0 1`.
fn charge_row(line: &str) -> bool {
    let words: Vec<&str> = line.split_whitespace().collect();

    words.len() == 2 && words.iter().all(|word| word.parse::<i32>().is_ok())
}

fn leading_space(line: &str) -> &str {
    &line[..line.len() - line.trim_start().len()]
}

/// Each line's byte range, without its newline.
fn line_ranges(text: &str) -> Vec<Range<usize>> {
    let mut start = 0;

    text.split('\n')
        .map(|line| {
            let range = start..start + line.len();
            start = range.end + 1;
            range
        })
        .collect()
}

fn splice(text: &str, range: Range<usize>, new: &str) -> String {
    format!("{}{new}{}", &text[..range.start], &text[range.end..])
}

/// The value of `name` in a runfile's `[molecule]` table.
fn molecule_value(text: &str, name: &str) -> Option<Range<usize>> {
    let lines = line_ranges(text);
    let table = lines
        .iter()
        .position(|r| text[r.clone()].trim() == "[molecule]")?;

    lines[table + 1..]
        .iter()
        .take_while(|r| !text[(*r).clone()].trim_start().starts_with('['))
        .find_map(|r| {
            let value = text[r.clone()]
                .trim_start()
                .strip_prefix(name)?
                .trim_start()
                .strip_prefix('=')?
                .trim_start();
            let start = r.end - value.len();

            Some(start..start + toml_string_len(&text[start..])?)
        })
}

/// The length of the TOML string `text` starts with.
fn toml_string_len(text: &str) -> Option<usize> {
    for delimiter in ["'''", "\"\"\""] {
        if let Some(rest) = text.strip_prefix(delimiter) {
            return rest.find(delimiter).map(|i| i + 6);
        }
    }

    if let Some(rest) = text.strip_prefix('\'') {
        return rest.find('\'').map(|i| i + 2);
    }

    let rest = text.strip_prefix('"')?;
    let mut escaped = false;

    rest.char_indices()
        .find(|&(_, c)| {
            let end = c == '"' && !escaped;
            escaped = c == '\\' && !escaped;
            end
        })
        .map(|(i, _)| i + 2)
}

/// Byte ranges of Python strings and comments.
fn python_literals(text: &str) -> Vec<Range<usize>> {
    let bytes = text.as_bytes();
    let mut ranges = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        let quote = bytes[i];
        if quote == b'#' {
            let end = text[i..].find('\n').map_or(text.len(), |n| i + n);
            ranges.push(i..end);
            i = end;
            continue;
        }
        if quote != b'\'' && quote != b'"' {
            i += 1;
            continue;
        }

        let triple = bytes[i..].starts_with(&[quote; 3]);
        let delimiter = if triple { 3 } else { 1 };
        let mut j = i + delimiter;
        let end = loop {
            match bytes.get(j) {
                None => break bytes.len(),
                Some(b'\\') => j += 2,
                Some(b'\n') if !triple => break j,
                Some(&b) if b == quote && (!triple || bytes[j..].starts_with(&[quote; 3])) => {
                    break j + delimiter;
                }
                Some(_) => j += 1,
            }
        };
        let end = end.min(bytes.len());

        ranges.push(i..end);
        i = end;
    }

    ranges
}

/// Where `name` is in code, as a whole word, outside strings and comments, followed by what `next`
/// accepts.
fn find_code(
    text: &str,
    literals: &[Range<usize>],
    name: &str,
    next: impl Fn(&str) -> bool,
) -> Option<usize> {
    text.match_indices(name).map(|(i, _)| i).find(|&i| {
        !text[..i].ends_with(|c: char| c.is_alphanumeric() || c == '_')
            && !literals.iter().any(|r| r.contains(&i))
            && next(&text[i + name.len()..])
    })
}

/// Whether code is `= …`, not `== …`.
fn assignment(rest: &str) -> bool {
    let rest = rest.trim_start_matches([' ', '\t']);

    rest.starts_with('=') && !rest.starts_with("==")
}

/// The expression assigned after `name`, at `from`: e.g. `…` in `atom=…,` or `mol.atom = …`.
fn python_value(text: &str, literals: &[Range<usize>], from: usize) -> Range<usize> {
    let equals = from + text[from..].find('=').unwrap_or_default() + 1;
    let start = equals + text[equals..].len() - text[equals..].trim_start().len();
    let bytes = text.as_bytes();

    let mut depth = 0;
    let mut end = text.len();
    let mut i = start;
    while i < bytes.len() {
        if let Some(literal) = literals.iter().find(|r| r.start == i) {
            if bytes[i] == b'#' && depth == 0 {
                end = i;
                break;
            }
            i = literal.end;
            continue;
        }

        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' | b',' | b';' | b'\n' if depth == 0 => {
                end = i;
                break;
            }
            b')' | b']' | b'}' => depth -= 1,
            _ => {}
        }
        i += 1;
    }

    start..start + text[start..end].trim_end().len()
}

/// The inside of the triple-quoted string at `start`, after any prefix such as `r`.
fn triple_content(text: &str, literals: &[Range<usize>], start: usize) -> Option<Range<usize>> {
    let quote = start + text[start..].find(['"', '\''])?;
    let prefix = &text[start..quote];
    if prefix.len() > 2 || !prefix.chars().all(|c| c.is_ascii_alphabetic()) {
        return None;
    }

    let literal = literals.iter().find(|r| r.start == quote)?;
    let delimiter = text.get(quote..quote + 3)?;

    (matches!(delimiter, "'''" | "\"\"\"")
        && literal.len() >= 6
        && text[..literal.end].ends_with(delimiter))
    .then(|| quote + 3..literal.end - 3)
}
