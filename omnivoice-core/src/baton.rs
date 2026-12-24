//! Typed, versioned batons.
//!
//! A [`Baton`] is the only thing that crosses the boundary between the
//! speech/ASR layer, the planner and the executor. It is deliberately dumb
//! data: no I/O, no clocks, no UI. That is what makes it serialisable,
//! versionable and replayable across macOS, Linux and Windows and, later,
//! through an FFI into Android/iOS.
//!
//! The shape follows Relay-Race v1.1: a goal plus an ordered list of plan
//! steps, each step carrying its own confidence and a confirmation flag.
//! Repairs are bounded — see [`repair_defects`] and [`MAX_REPAIRS`].

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

/// Baton schema version. Bump it when the shape changes; never reuse a version.
pub const BATON_VERSION: u32 = 1;

/// Default token budget carried by every baton.
pub const DEFAULT_TOKEN_BUDGET: usize = 1024;

/// Hard cap on repair attempts for one parse (Relay-Race v1.1).
pub const MAX_REPAIRS: usize = 2;

/// Recorded by the brain when it authors a baton.
pub const DEFAULT_WRITTEN_BY: &str = "omnivoice-brain";

fn default_version() -> u32 {
    BATON_VERSION
}

fn default_written_by() -> String {
    DEFAULT_WRITTEN_BY.to_string()
}

fn default_token_budget() -> usize {
    DEFAULT_TOKEN_BUDGET
}

fn default_confidence() -> f32 {
    0.7
}

/// A single planned action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanStep {
    /// Stable, unique within the baton (e.g. `"s1"`).
    pub id: String,
    /// Which executor handles this step: `open_app`, `remote_click`,
    /// `document_excel`, `document_pdf`, `explain_screen`, `news_brief`, `undo`, ...
    pub action_domain: String,
    /// What the act on: a bundle id, a button id, a document, a screen, ...
    pub target: String,
    /// Free-form parameters for the executor. Keys are domain-specific.
    #[serde(default)]
    pub parameters: BTreeMap<String, String>,
    /// Planner confidence in 0.0..=1.0.
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    /// When true the executor must ask before acting.
    #[serde(default)]
    pub requires_confirmation: bool,
}

impl PlanStep {
    pub fn new(
        id: impl Into<String>,
        action_domain: impl Into<String>,
        target: impl Into<String>,
    ) -> Self {
        PlanStep {
            id: id.into(),
            action_domain: action_domain.into(),
            target: target.into(),
            parameters: BTreeMap::new(),
            confidence: default_confidence(),
            requires_confirmation: false,
        }
    }

    pub fn with_parameter(mut self, key: &str, value: impl Into<String>) -> Self {
        self.parameters.insert(key.to_string(), value.into());
        self
    }

    pub fn with_confidence(mut self, confidence: f32) -> Self {
        self.confidence = confidence.clamp(0.0, 1.0);
        self
    }

    pub fn with_confirmation(mut self, requires_confirmation: bool) -> Self {
        self.requires_confirmation = requires_confirmation;
        self
    }

    /// In-place variant returning `&mut Self` so steps can be built by chaining.
    pub fn param_mut(&mut self, key: &str, value: &str) -> &mut PlanStep {
        self.parameters.insert(key.to_string(), value.to_string());
        self
    }

    pub fn confirm_mut(&mut self, requires_confirmation: bool) -> &mut PlanStep {
        self.requires_confirmation = requires_confirmation;
        self
    }

    /// True when the executor must get explicit approval first.
    pub fn needs_confirmation(&self) -> bool {
        self.requires_confirmation
    }
}

/// The intent contract: what the user wants, what must hold, and how to do it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Baton {
    #[serde(default = "default_version")]
    pub version: u32,
    pub goal: String,
    #[serde(default)]
    pub constraints: Vec<String>,
    #[serde(default)]
    pub steps: Vec<PlanStep>,
    #[serde(default = "default_written_by")]
    pub written_by: String,
    #[serde(default = "default_token_budget")]
    pub token_budget: usize,
}

impl Default for Baton {
    fn default() -> Self {
        Baton {
            version: BATON_VERSION,
            goal: String::new(),
            constraints: Vec::new(),
            steps: Vec::new(),
            written_by: DEFAULT_WRITTEN_BY.to_string(),
            token_budget: DEFAULT_TOKEN_BUDGET,
        }
    }
}

impl Baton {
    pub fn new(goal: impl Into<String>) -> Self {
        Baton {
            goal: goal.into(),
            ..Baton::default()
        }
    }

    /// Append a step, assigning an id like `s1`, `s2`, ... when none was given.
    pub fn step(
        &mut self,
        action_domain: impl Into<String>,
        target: impl Into<String>,
    ) -> &mut PlanStep {
        let step = PlanStep::new(format!("s{}", self.steps.len() + 1), action_domain, target);
        self.steps.push(step);
        self.steps.last_mut().expect("step just pushed")
    }

    pub fn push_step(&mut self, mut step: PlanStep) -> &mut PlanStep {
        if step.id.trim().is_empty() {
            step.id = format!("s{}", self.steps.len() + 1);
        }
        self.steps.push(step);
        self.steps.last_mut().expect("step just pushed")
    }

    /// Add a constraint and return the baton for chaining.
    pub fn constrain(&mut self, constraint: impl Into<String>) -> &mut Baton {
        let constraint = constraint.into();
        if !self.constraints.contains(&constraint) {
            self.constraints.push(constraint);
        }
        self
    }

    /// Every step that needs explicit approval before it may run.
    pub fn confirmation_steps(&self) -> impl Iterator<Item = &PlanStep> {
        self.steps.iter().filter(|step| step.requires_confirmation)
    }

    /// True when any step is side-effecting and must be confirmed.
    pub fn has_confirmation_steps(&self) -> bool {
        self.steps.iter().any(|step| step.requires_confirmation)
    }

    /// Structural sanity check. Does not judge whether the plan is correct.
    pub fn validate(&self) -> Result<(), String> {
        if self.version != BATON_VERSION {
            return Err(format!(
                "unsupported baton version {} (expected {})",
                self.version, BATON_VERSION
            ));
        }
        if self.goal.trim().is_empty() {
            return Err("baton goal is empty".to_string());
        }
        if self.token_budget == 0 {
            return Err("baton token_budget must be greater than zero".to_string());
        }

        let mut ids = HashSet::new();
        for step in &self.steps {
            if step.id.trim().is_empty() {
                return Err("plan step has an empty id".to_string());
            }
            if !ids.insert(step.id.as_str()) {
                return Err(format!("duplicate plan step id `{}`", step.id));
            }
            if step.action_domain.trim().is_empty() {
                return Err(format!("step `{}` has an empty action_domain", step.id));
            }
            if !(0.0..=1.0).contains(&step.confidence) {
                return Err(format!(
                    "step `{}` confidence {} out of range",
                    step.id, step.confidence
                ));
            }
        }
        Ok(())
    }

    /// Serialise for logging/FFI. Errors only on serialisation failure, which
    /// cannot happen for this data model.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

/// A problem the planner found in a baton, paired with the step it affects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Defect {
    pub step_id: String,
    pub reason: String,
}

impl Defect {
    pub fn new(step_id: impl Into<String>, reason: impl Into<String>) -> Self {
        Defect {
            step_id: step_id.into(),
            reason: reason.into(),
        }
    }
}

/// Outcome of a bounded repair run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RepairReport {
    /// Total repair attempts, never above [`MAX_REPAIRS`].
    pub attempts: usize,
    pub resolved: Vec<String>,
    pub remaining: Vec<Defect>,
    pub last_error: Option<String>,
}

impl RepairReport {
    pub fn is_clean(&self) -> bool {
        self.remaining.is_empty()
    }
}

/// Repair defects with a hard cap of [`MAX_REPAIRS`] total attempts.
///
/// Defects are tried in order; each one gets fresh attempts until the budget
/// is spent. The baton is passed to the closure so a repair can actually fix
/// it (e.g. re-parse a step parameter). Returns a report; inspect
/// [`RepairReport::remaining`] when the budget ran out.
pub fn repair_defects<F>(baton: &mut Baton, defects: Vec<Defect>, mut repair: F) -> RepairReport
where
    F: FnMut(&mut Baton, &Defect) -> Result<(), String>,
{
    let mut report = RepairReport::default();
    let mut unresolved: Vec<Defect> = Vec::new();

    for defect in defects {
        let mut fixed = false;
        while report.attempts < MAX_REPAIRS && !fixed {
            report.attempts += 1;
            match repair(baton, &defect) {
                Ok(()) => fixed = true,
                Err(err) => report.last_error = Some(err),
            }
        }
        if fixed {
            report.resolved.push(defect.step_id);
        } else {
            unresolved.push(defect);
        }
    }

    report.remaining = unresolved;
    report
}

/// A node the agent can see on screen, for `remote_click` planning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiNode {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub clickable: bool,
    #[serde(default)]
    pub editable: bool,
}

impl UiNode {
    pub fn new(id: impl Into<String>, label: impl Into<String>) -> Self {
        UiNode {
            id: id.into(),
            label: label.into(),
            clickable: true,
            editable: false,
        }
    }

    pub fn text(&self) -> &str {
        if self.label.is_empty() {
            &self.id
        } else {
            &self.label
        }
    }

    /// True when this node is referenced by the transcript (by label or id).
    pub fn matches(&self, text: &str) -> bool {
        let haystack = text.to_lowercase();
        let id = self.id.to_lowercase();
        let label = self.label.to_lowercase();
        (!id.is_empty() && haystack.contains(&id))
            || (!label.is_empty() && haystack.contains(&label))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baton_defaults_to_token_budget_1024() {
        let baton = Baton::new("pay the bill");
        assert_eq!(baton.token_budget, 1024);
        assert_eq!(baton.version, BATON_VERSION);
        assert_eq!(baton.written_by, DEFAULT_WRITTEN_BY);
        assert!(baton.validate().is_ok());
    }

    #[test]
    fn auto_ids_are_unique() {
        let mut baton = Baton::new("goal");
        baton.step("open_app", "calendar");
        baton.step("remote_click", "confirm");
        assert_eq!(baton.steps[0].id, "s1");
        assert_eq!(baton.steps[1].id, "s2");
    }

    #[test]
    fn repair_loop_is_bounded() {
        let mut baton = Baton::new("goal");
        let calls = std::cell::RefCell::new(0);
        let report = repair_defects(
            &mut baton,
            vec![Defect::new("s1", "broken"), Defect::new("s2", "broken")],
            |_baton, defect| {
                let mut n = calls.borrow_mut();
                *n += 1;
                if *n >= 2 {
                    Ok(())
                } else {
                    Err(format!("still broken: {}", defect.reason))
                }
            },
        );
        assert_eq!(report.attempts, MAX_REPAIRS);
        assert_eq!(report.resolved, vec!["s1".to_string()]);
        assert_eq!(report.remaining.len(), 1);
        assert_eq!(*calls.borrow(), MAX_REPAIRS);
    }
}
