//! Workflow progress independent of ORCA's per-calculation output.

use std::sync::{Arc, Mutex};

use super::{Manifest, OrcaParams, Report, STAGES, ScanCoord, Until, stage_params};

/// State of a single stage, including stages deferred, skipped or loaded from disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StageStatus {
    Pending,
    Later,
    Skipped,
    Saved,
    Running,
    Checking,
    Complete,
}

/// Snapshot of the overall workflow and progress within each ORCA stage.
#[derive(Clone)]
pub(crate) struct RunStatus {
    pub name: String,
    pub water: bool,
    pub method: String,
    pub tasks: [String; STAGES.len()],
    pub steps: u32,
    pub stages: [StageStatus; STAGES.len()],
    pub scan: Vec<ScanCoord>,
    pub frame: Option<usize>,
    pub frequency: Option<f64>,
    pub first_product: Option<bool>,
}

/// Shares the latest workflow status between the calculation thread and the UI.
#[derive(Clone, Default)]
pub(crate) struct Progress(Arc<Mutex<Option<RunStatus>>>);

impl Progress {
    pub fn snapshot(&self) -> Option<RunStatus> {
        self.0.lock().ok()?.clone()
    }

    pub(super) fn begin(&self, manifest: &Manifest, until: Option<Until>) {
        let mut next = until;
        let stages = std::array::from_fn(|i| {
            if i == 1 && manifest.seed {
                return StageStatus::Skipped;
            }

            if manifest.stages[i].is_some() {
                return StageStatus::Saved;
            }

            match next {
                None => StageStatus::Later,
                Some(Until::Scan) if i > 1 => StageStatus::Later,
                Some(Until::Next) => {
                    next = None;

                    StageStatus::Pending
                }
                _ => StageStatus::Pending,
            }
        });

        let mut tasks = std::array::from_fn(|i| {
            stage_params(&manifest.settings, i)
                .task_keywords()
                .join(" ")
        });
        tasks[1].push_str(" · Scan");

        if let Ok(mut status) = self.0.lock() {
            *status = Some(RunStatus {
                name: manifest.name.clone(),
                water: manifest.settings.water,
                method: manifest.settings.method.label(),
                tasks,
                steps: manifest.settings.steps,
                stages,
                scan: Vec::new(),
                frame: manifest.frame,
                frequency: None,
                first_product: None,
            });
        }
    }

    pub(super) fn stage(
        &self,
        index: usize,
        stage: StageStatus,
        report: &Report,
        params: &OrcaParams,
    ) {
        if let Ok(mut status) = self.0.lock()
            && let Some(run) = status.as_mut()
        {
            run.stages[index] = stage;
            run.scan.clone_from(&params.scan);
            run.frame = report.frame;
            run.frequency = report.frequency;
            run.first_product = report.points[3].as_ref().and_then(|p| p.product);
        }
    }
}
