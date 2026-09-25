//! Summary: like the chapters, an optional enrichment by the default agent
//! after the transcript is done. It is kept as `summary.md` next to the
//! transcript, so it is there in the folder too. The prompt can be replaced
//! by writing `~/.config/omarchy-meeting-recorder/summary-prompt.md`.

use crate::agent::{self, Agent};
use crate::chapters::{self, Line};
use crate::models;
use std::path::PathBuf;

pub const FILE: &str = "summary.md";

/// The prompt used when the user has not written their own in `prompt_file()`.
pub const DEFAULT_PROMPT: &str = "\
You get the transcript of a meeting, one line per turn, as [time] Speaker: text.
Write meeting notes for someone who was not there and has two minutes.

Rules:
- Write in the language of the transcript, headings included.
- Markdown with these sections, in this order:
  ## TL;DR: 2 to 3 sentences: what the meeting was about and what came out of it.
  ## Key points: one bullet per topic, what was said and by whom where it is clear.
  ## Decisions: what was agreed, one bullet each.
  ## Action items: - **Owner**: task (deadline if one was said).
  ## Open questions: what was raised but not settled, risks, blockers.
- Leave out a section that would be empty.
- Be concise: facts, numbers, names and dates over general statements; skip small talk.
- Only headings, bullets and **bold**, no tables.
- The transcript is machine-made: read past obvious recognition errors, and never
  add anything that was not said. If an owner or deadline is unclear, say so
  instead of guessing.
";

/// Where the user can keep their own prompt: it replaces the default.
pub fn prompt_file() -> PathBuf {
    models::config_dir().join("summary-prompt.md")
}

/// The user's prompt if they wrote one, the default otherwise.
pub fn prompt() -> String {
    std::fs::read_to_string(prompt_file())
        .ok()
        .filter(|text| !text.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_PROMPT.to_owned())
}

/// Makes sure `prompt_file()` exists, starting from the default, and returns it.
pub fn ensure_prompt_file() -> std::io::Result<PathBuf> {
    let path = prompt_file();
    if !path.exists() {
        std::fs::create_dir_all(models::config_dir())?;
        std::fs::write(&path, DEFAULT_PROMPT)?;
    }
    Ok(path)
}

/// Asks `agent` for a summary of `lines`. Blocking: run it off the main thread.
pub fn generate(agent: &Agent, lines: &[Line]) -> Result<String, String> {
    let text: String = lines
        .iter()
        .map(|l| {
            format!(
                "[{}] {}: {}\n",
                chapters::clock(l.start_ms),
                l.speaker,
                l.text
            )
        })
        .collect();
    let answer = agent::run(agent, &prompt(), &text)?;
    let answer = answer.trim();
    if answer.is_empty() {
        return Err("the agent's answer was empty".into());
    }
    Ok(format!("{answer}\n"))
}

/// The summary's Markdown as Pango markup for a label: headings, bold,
/// bullets. Anything else is shown as it is.
pub fn to_markup(markdown: &str) -> String {
    let mut out = Vec::new();
    for line in markdown.lines() {
        let trimmed = line.trim_start();
        let indent = line.len() - trimmed.len();
        let text = if let Some(heading) = trimmed.strip_prefix('#') {
            let heading = heading.trim_start_matches('#').trim();
            format!("\n<b><big>{}</big></b>", inline(heading))
        } else if let Some(item) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            let bullet = if indent >= 2 { "    ◦" } else { "•" };
            format!("{bullet} {}", inline(item))
        } else {
            inline(trimmed)
        };
        out.push(text);
    }
    out.join("\n").trim().to_owned()
}

/// Escapes the text and turns `**bold**` into <b>.
fn inline(text: &str) -> String {
    let escaped = glib_escape(text);
    let mut out = String::new();
    for (i, part) in escaped.split("**").enumerate() {
        if i % 2 == 1 {
            out.push_str("<b>");
            out.push_str(part);
            out.push_str("</b>");
        } else {
            out.push_str(part);
        }
    }
    out
}

fn glib_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_becomes_markup() {
        let markup = to_markup("## Shrnutí\n\nText **tučně** a <tag>.\n\n- bod\n  - pod");
        assert_eq!(
            markup,
            "<b><big>Shrnutí</big></b>\n\nText <b>tučně</b> a &lt;tag&gt;.\n\n• bod\n    ◦ pod"
        );
    }

    #[test]
    fn an_unpaired_star_pair_still_closes() {
        assert_eq!(to_markup("a **b"), "a <b>b</b>");
    }
}
