//! The workflow and ORCA's current calculation.

use egui::{Align, Color32, Frame, Label, Margin, RichText, ScrollArea, Ui};

use crate::{
    external_tools::RunControl,
    quantum_chem::pocket::{Progress, RunStatus, StageStatus},
    ui::{COLOR_ACTIVE, COLOR_AMBER, COLOR_HIGHLIGHT},
};

pub(in crate::ui::popup) fn show(progress: &Progress, control: &RunControl, ui: &mut Ui) {
    let Some(run) = progress.snapshot() else {
        ui.label("Preparing the pocket workflow…");
        return;
    };

    let stopping = control.is_abort_requested();
    let count = |status| run.stages.iter().filter(|&&s| s == status).count();
    let total = run.stages.len() - count(StageStatus::Skipped);
    let done = count(StageStatus::Complete);
    let method = if run.dft { "r²SCAN-3c" } else { "GFN2-xTB" };
    let model = if run.water {
        "Implicit water"
    } else {
        "Amber QM/MM"
    };

    ui.separator();
    ui.add(Label::new(RichText::new(&run.name).strong()).truncate());
    ui.horizontal_wrapped(|ui| {
        ui.label(format!("{method} · {model}"));
        ui.strong(format!("{done} of {total} calculations complete"));
    });

    ScrollArea::vertical()
        .id_salt("pocket_progress")
        .show(ui, |ui| {
            for i in 0..run.stages.len() {
                stage_row(&run, i, control, ui);
            }

            if !stopping && run.stages.contains(&StageStatus::Later) {
                ui.weak("Choose Continue to end or Run next job in the results to run the later stages.");
            }
        });
}

fn stage_row(run: &RunStatus, i: usize, control: &RunControl, ui: &mut Ui) {
    let status = run.stages[i];
    let stopping = control.is_abort_requested();
    let current = matches!(status, StageStatus::Running | StageStatus::Checking);
    let (label, color) = match status {
        _ if current && stopping => ("Stopping", COLOR_AMBER),
        StageStatus::Running => ("Running", COLOR_HIGHLIGHT),
        StageStatus::Checking => ("Checking", COLOR_HIGHLIGHT),
        StageStatus::Complete => ("Complete", COLOR_ACTIVE),
        StageStatus::Saved => ("Saved", ui.visuals().text_color()),
        StageStatus::Skipped => ("Skipped", ui.visuals().weak_text_color()),
        StageStatus::Pending if !stopping => ("Pending", ui.visuals().text_color()),
        StageStatus::Pending | StageStatus::Later => ("Later", ui.visuals().weak_text_color()),
    };

    let fill = if current {
        COLOR_HIGHLIGHT.gamma_multiply(0.11)
    } else {
        Color32::TRANSPARENT
    };

    Frame::new()
        .fill(fill)
        .inner_margin(Margin::symmetric(6, 4))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_top(|ui| {
                ui.add_sized(
                    [68., ui.spacing().interact_size.y],
                    Label::new(RichText::new(label).strong().color(color)).halign(Align::LEFT),
                );
                ui.vertical(|ui| {
                    let (part, task, description) = calculation(run, i);
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(part);
                        if status != StageStatus::Skipped {
                            ui.monospace(task);
                        }
                    });
                    ui.label(description);

                    if status == StageStatus::Running && !stopping {
                        live_details(run, control, ui);
                    }
                });
            });
        });
}

fn live_details(run: &RunStatus, control: &RunControl, ui: &mut Ui) {
    if !run.scan.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.label("ORCA rows");
            for coord in &run.scan {
                let [a, b, ..] = coord.atoms;
                let action = if coord.start < coord.end {
                    "Break"
                } else {
                    "Form"
                };

                ui.label(format!(
                    "{action} {a}–{b}   {:.3} -> {:.3} Å",
                    coord.start, coord.end
                ));
            }
        });
    }

    if let Some(note) = control.note() {
        ui.colored_label(COLOR_ACTIVE, format!("ORCA · {note}"));
    }
}

fn calculation(run: &RunStatus, i: usize) -> (&'static str, &'static str, String) {
    let complete = run.stages[i] == StageStatus::Complete;

    match i {
        0 => (
            "Part 1  Relax reactants",
            if run.water { "Opt" } else { "L-Opt" },
            if complete {
                "The relaxed geometry retained the reactant connectivity."
            } else if run.water {
                "Optimize the starting geometry in implicit water."
            } else {
                "Relax the ligands and active residues while the rest of the protein stays fixed."
            }
            .into(),
        ),
        1 => (
            "Part 2  Relaxed bond scan",
            "Opt · Scan",
            if run.stages[i] == StageStatus::Skipped {
                "Using a transition state guess in place of the scan.".into()
            } else if complete && let Some(frame) = run.frame {
                format!(
                    "Selected frame {frame} of {} for the transition state search.",
                    run.steps
                )
            } else {
                format!(
                    "Vary the selected bond distances over {} points. Each point has its own \
                     optimization cycles. The scan peak provides a transition state guess.",
                    run.steps
                )
            },
        ),
        2 => (
            "Part 3  Find and check the transition state",
            if run.water && run.dft {
                "OptTS Freq"
            } else {
                "OptTS NumFreq"
            },
            if let Some(frequency) = run.frequency {
                format!(
                    "One imaginary mode ({frequency:.1} cm⁻¹) follows the selected bond changes."
                )
            } else {
                let source = if run.stages[1] == StageStatus::Skipped {
                    "the supplied guess"
                } else {
                    "the selected scan frame"
                };

                format!(
                    "Refine {source} and calculate frequencies. Check for exactly one imaginary \
                     mode along the selected bond changes."
                )
            },
        ),
        3 => (
            "Part 4a  Downhill A",
            "Opt",
            match run.first_product {
                Some(true) => "The first endpoint matches the product side.",
                Some(false) => "The first endpoint matches the reactant side.",
                None => {
                    "Move slightly toward the reactants along the imaginary mode, then relax \
                     without the scan constraints."
                }
            }
            .into(),
        ),
        4 => (
            "Part 4b  Downhill B",
            "Opt",
            if complete {
                "The two endpoints match opposite sides of the reaction."
            } else {
                "Repeat toward the products. Check that the two minima match opposite sides \
                 of the reaction."
            }
            .into(),
        ),
        _ => unreachable!(),
    }
}
