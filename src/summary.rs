//! Summary: like the chapters, an optional enrichment by the default agent
//! after the transcript is done. It is kept as `summary.md` next to the
//! transcript, so it is there in the folder too.

use crate::agent::{self, Agent};
use crate::chapters::{self, Line};

pub const FILE: &str = "summary.md";

const PROMPT: &str = "You get the transcript of a meeting, one line per turn, as \
[time] Speaker: text. Write a summary for someone who was not there.

Rules:
- Write in the language of the transcript.
- Markdown with these sections: ## Summary (3 to 5 sentences), ## Topics \
(bullets, with who spoke where it is clear), ## Decisions, ## Action items \
(who does what), each heading translated into the language of the transcript.
- Leave out a section that would be empty.
- The transcript is machine-made: read past obvious recognition errors and \
never add anything that was not said.";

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
    let answer = agent::run(agent, PROMPT, &text)?;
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
