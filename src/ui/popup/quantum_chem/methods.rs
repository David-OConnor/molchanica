//! Method menus and type-ahead selection.

use egui::{Id, TextEdit, Ui};

use super::{ChoiceItem, Dropdown};
use crate::quantum_chem::{axtb_qc::AxtbMethod, xtb_qc::XtbMethod};

#[cfg(feature = "rustiq")]
use crate::quantum_chem::rustiq::RustiqMethod;

const GROUPS: &[&str] = &[
    "Composite (built-in basis)",
    "Hartree–Fock",
    "Kohn–Sham DFT",
    "Hybrid",
    "GGA",
    "Meta-GGA",
    "Range-separated hybrid",
    "LDA",
    "Double hybrid",
    "Wavefunction",
    "SAPT (two fragments)",
    "Semi-empirical (no basis)",
    "Force field (no basis)",
];

fn key(text: &str) -> String {
    text.chars()
        .filter_map(|c| match c {
            '²' => Some('2'),
            'ω' | 'Ω' => Some('w'),
            c if c.is_ascii_alphanumeric() => Some(c.to_ascii_lowercase()),
            _ => None,
        })
        .collect()
}

/// Keep backend order within a group after its common choices.
pub(super) fn sort<C: ChoiceItem>(entries: &mut [&C]) {
    entries.sort_by_cached_key(|choice| {
        let group = choice.group();
        let preferred: &[&str] = match group {
            "Composite (built-in basis)" => {
                &["r2scan3c", "b973c", "wb97x3c", "pbeh3c", "b3lyp3c", "hf3c"]
            }
            "Hartree–Fock" => &["hf", "rhf", "uhf", "rohf", "scf"],
            "Hybrid" => &[
                "b3lyp",
                "b3lypvwn1",
                "b3lypvwn5",
                "pbe0",
                "m062x",
                "tpssh",
                "m06",
            ],
            "GGA" => &["pbe", "blyp", "bp86", "revpbe"],
            "Meta-GGA" => &["r2scan", "scan", "tpss", "m06l", "b97mv"],
            "Range-separated hybrid" => &["wb97x", "wb97xv", "wb97mv", "wb97xd4", "camb3lyp"],
            _ => &[],
        };
        let label = key(choice.label());
        let rank = GROUPS
            .iter()
            .position(|&g| g == group)
            .unwrap_or(GROUPS.len());
        let index = preferred
            .iter()
            .position(|&s| s == label)
            .unwrap_or(preferred.len());

        (rank, group, index)
    });
}

fn find<'a, C: ChoiceItem>(choices: &'a [C], query: &str) -> Option<&'a C> {
    let query = key(query);
    if query.is_empty() {
        return None;
    }

    let mut entries: Vec<_> = choices.iter().collect();
    sort(&mut entries);

    entries
        .into_iter()
        .filter_map(|choice| {
            let label = key(choice.label());
            let value = key(choice.value());
            let score = if label == query || value == query {
                0
            } else if query.len() < 2 {
                return None;
            } else if choice
                .label()
                .split_once(" (")
                .is_some_and(|(base, _)| key(base) == query)
            {
                1
            } else if label.starts_with(&query) || value.starts_with(&query) {
                2
            } else if label.contains(&query) || value.contains(&query) {
                3
            } else {
                return None;
            };

            Some((score, choice))
        })
        .min_by_key(|(score, _)| *score)
        .map(|(_, choice)| choice)
}

pub(super) fn search<'a, C: ChoiceItem>(ui: &mut Ui, id: Id, choices: &'a [C]) -> Option<&'a C> {
    let mut query = ui
        .data_mut(|data| data.remove_temp::<String>(id))
        .unwrap_or_default();
    let response = ui
        .add(
            TextEdit::singleline(&mut query)
                .id(id)
                .desired_width(72.)
                .hint_text("Find…"),
        )
        .on_hover_text("Type a name or keyword to select a method. Use r2s for r²SCAN or w for ω.");

    let picked = if response.changed() {
        find(choices, &query)
    } else {
        None
    };

    if response.has_focus() {
        ui.data_mut(|data| data.insert_temp(id, query));
    }

    picked
}

macro_rules! keyword_method {
    ($ty:ty) => {
        impl ChoiceItem for $ty {
            fn value(&self) -> &str {
                self.keyword()
            }
            fn label(&self) -> &str {
                (*self).label()
            }
            fn help(&self) -> &str {
                (*self).help()
            }
        }
    };
}

keyword_method!(XtbMethod);
keyword_method!(AxtbMethod);
#[cfg(feature = "rustiq")]
keyword_method!(RustiqMethod);

pub(super) fn keyword<C: ChoiceItem + Copy>(ui: &mut Ui, choices: &[C], current: &mut C) {
    ui.horizontal(|ui| {
        ui.label("Method").on_hover_text(current.help());
        if let Some(&method) = Dropdown::Method.show(ui, "method", choices, current.value(), false)
        {
            *current = method;
        }
    });
}
