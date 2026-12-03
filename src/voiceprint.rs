//! Who is who across meetings: a voiceprint per speaker, and the people you
//! named in earlier meetings recognized by theirs.
//!
//! The diarization model (`nemotron.rs`) only tells the voices of one meeting
//! apart; it has no idea who they are. A speaker-verification model does: CAM++
//! from 3D-Speaker (Apache-2.0, the sherpa-onnx export) turns a stretch of
//! speech into 512 numbers, close together for the same voice. Every speaker on
//! the computer audio gets such a print; a name you give one is kept with it in
//! `voices.json` next to the models, and later meetings compare their speakers
//! against those prints. Only the computer side: the microphone is you (or the
//! people in the room with you), and after echo cancellation its level is too
//! uneven to recognize anyone reliably.
//!
//! Measured on 23 real meetings with 24 named people: the same person scored
//! 0.62 or more against their earlier meetings, two different people at most
//! 0.63, and two people in the same call up to 0.65. So a name is given
//! automatically from `AUTO_NAME` up, suggested from `SUGGEST_FROM`, and every
//! name goes to one speaker at most (the best match), so two voices of a call
//! never end up as the same person.
//!
//! The prints are biometric data: they stay on this machine, in files only you
//! can read, and never go to an agent.

use std::io::Write as _;
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use ort::session::Session;
use ort::value::Tensor;
use realfft::RealFftPlanner;
use serde_json::{Value, json};

use crate::transcribe::{Abort, CANCELLED, Event, Events, Segment, WHISPER_RATE};

const MODEL_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx";
const MODEL_FILE: &str = "campplus/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx";
const MODEL_MIN_BYTES: u64 = 29_000_000;

/// The people you named, with a print per meeting, beside the models.
const GALLERY_FILE: &str = "voices.json";
/// The prints of one meeting's speakers, in its `.tracks` folder.
const MEETING_FILE: &str = "voices.json";
/// Only you can read the prints.
const PRIVATE: u32 = 0o600;

/// Cosine similarity from which a speaker is named without asking.
pub const AUTO_NAME: f32 = 0.6;
/// From here on a name is offered for a speaker that has none.
pub const SUGGEST_FROM: f32 = 0.5;
/// A paragraph this much like someone named in other meetings may be theirs...
const MOVE_FROM: f32 = 0.7;
/// ...when it is less than this like the rest of its speaker.
const STRAY_BELOW: f32 = 0.45;
/// A paragraph this much like someone named in other meetings is theirs even
/// when it is like the rest of its speaker...
const CLEARLY_FROM: f32 = 0.8;
/// ...when it is at least this much more like them than like the person its
/// speaker is recognized as...
const CLEARER_BY: f32 = 0.2;
/// ...and no one else in the gallery sounds this much like them.
const LOOK_ALIKE: f32 = 0.8;
/// A confirmed name at most this many letters away from the name of someone
/// who sounds the same is taken for a misspelling of it.
const MAX_TYPOS: usize = 3;
/// A person's print is the average over their latest meetings, so a voice
/// that changes slowly (another headset, another room) is followed.
const MEETINGS_PER_PERSON: usize = 20;

/// The model hears 10 s at a time; a meeting print averages those.
const CHUNK_SECS: usize = 10;
/// A shorter tail is too little for a reliable print and is left out.
const MIN_CHUNK_SECS: usize = 3;
/// Less speech than this in a whole meeting gives no print at all.
const MIN_SPEECH_SECS: usize = 5;
/// Three minutes of someone's speech is plenty; more only costs time.
const MAX_CHUNKS: usize = 18;
/// A paragraph read back from transcript.md runs until the next one starts,
/// which after a long silence says nothing about its end.
const MAX_PARAGRAPH_MS: i64 = 60_000;

const N_FFT: usize = 512;
const WIN: usize = 400;
const HOP: usize = 160;
const MELS: usize = 80;
const PREEMPHASIS: f32 = 0.97;
const LOW_HZ: f32 = 20.0;
const HIGH_HZ: f32 = 8000.0;

/// One speaker's print in a meeting. `label` is the label the transcription
/// gave them (Remote, Remote 2, ...), which stays the same when they are named.
#[derive(Clone, Debug)]
pub struct Voice {
    pub label: String,
    pub print: Vec<f32>,
}

/// A name for the speaker with `label`, and how alike the voices are.
#[derive(Clone, Debug)]
pub struct Guess {
    pub label: String,
    pub name: String,
    pub score: f32,
}

/// What the computer audio of a recording says about who spoke when.
pub struct Remote {
    /// A print for every speaker on the computer audio, made after `moves`.
    pub voices: Vec<Voice>,
    /// Paragraphs (indexes into the segments) the diarization gave to the
    /// wrong speaker, with the label they belong to.
    pub moves: Vec<(usize, String)>,
}

/// The prints of the speakers on the computer audio of a recording, from the
/// stretches the transcript gives each of them, and the paragraphs that sound
/// like someone else. The diarization model now and then merges a person into
/// another speaker; their paragraphs still sound like them, so a paragraph
/// that clearly matches someone named in other meetings than `meeting`, while
/// hardly sounding like the rest of its speaker, goes to that person: the
/// speaker recognized as them, or a new one. Downloads the model first when
/// needed (about 30 MB).
pub fn of_remote(
    computer: &[f32],
    segments: &[Segment],
    meeting: &str,
    events: &Events,
    abort: &Abort,
) -> Result<Remote, String> {
    let mut spans: Vec<(usize, String, i64, i64)> = segments
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            crate::meeting::side_of(&s.speaker)
                .is_some_and(|(side, _)| side == crate::meeting::DEFAULT_REMOTE)
        })
        .map(|(i, s)| (i, s.speaker.clone(), s.start_ms, s.end_ms))
        .collect();
    if spans.is_empty() {
        return Ok(Remote {
            voices: Vec::new(),
            moves: Vec::new(),
        });
    }
    let model_path = crate::transcribe::models_dir().join(MODEL_FILE);
    let have_model = std::fs::metadata(&model_path).is_ok_and(|m| m.len() >= MODEL_MIN_BYTES);
    if !have_model {
        crate::transcribe::download(
            MODEL_URL,
            &model_path,
            "Downloading the voice model",
            MODEL_MIN_BYTES,
            events,
            abort,
        )?;
    }
    let _ = events.send_blocking(Event::Stage("Recognizing voices".into()));
    let mut session = Session::builder()
        .map_err(ort_error)?
        .with_intra_threads(4)
        .map_err(ort_error)?
        .commit_from_file(&model_path)
        .map_err(ort_error)?;

    // Only the parts with sound in them: a paragraph also holds its pauses.
    let frame = crate::transcribe::FRAME;
    let active = crate::transcribe::active_frames(computer, computer.len().div_ceil(frame));
    let audio = Speech {
        computer,
        active: &active,
        fbank: Fbank::new(),
    };
    let voices = audio.voices(&mut session, &spans, abort)?;
    let mut paragraphs: Vec<(usize, String, Vec<f32>)> = Vec::new();
    for (i, label, start_ms, end_ms) in &spans {
        let speech = audio.of(&[(*start_ms, *end_ms)]);
        if speech.len() >= MIN_CHUNK_SECS * WHISPER_RATE {
            paragraphs.push((
                *i,
                label.clone(),
                audio.print(&mut session, &speech, abort)?,
            ));
        }
    }
    let moves = strays(&voices, &paragraphs, read_gallery(), meeting);
    if moves.is_empty() {
        return Ok(Remote { voices, moves });
    }
    for (i, label) in &moves {
        if let Some(span) = spans.iter_mut().find(|(j, _, _, _)| j == i) {
            span.1 = label.clone();
        }
    }
    let voices = audio.voices(&mut session, &spans, abort)?;
    Ok(Remote { voices, moves })
}

/// The speech of a recording's computer audio, and prints made of it.
struct Speech<'a> {
    computer: &'a [f32],
    active: &'a [bool],
    fbank: Fbank,
}

impl Speech<'_> {
    /// The samples with sound in them within the (start, end) ms ranges.
    fn of(&self, ranges: &[(i64, i64)]) -> Vec<f32> {
        let frame = crate::transcribe::FRAME;
        let mut speech: Vec<f32> = Vec::new();
        for (start_ms, end_ms) in ranges {
            let first = (*start_ms).max(0) as usize * WHISPER_RATE / 1000 / frame;
            let last =
                ((*end_ms).max(0) as usize * WHISPER_RATE / 1000 / frame).min(self.active.len());
            for f in (first..last).filter(|f| self.active[*f]) {
                speech.extend_from_slice(
                    &self.computer[f * frame..((f + 1) * frame).min(self.computer.len())],
                );
            }
        }
        speech
    }

    /// A print per label of `spans` (segment, label, start, end) with enough speech.
    fn voices(
        &self,
        session: &mut Session,
        spans: &[(usize, String, i64, i64)],
        abort: &Abort,
    ) -> Result<Vec<Voice>, String> {
        let mut labels: Vec<&str> = Vec::new();
        for (_, label, _, _) in spans {
            if !labels.contains(&label.as_str()) {
                labels.push(label);
            }
        }
        let mut voices = Vec::new();
        for label in labels {
            let ranges: Vec<(i64, i64)> = spans
                .iter()
                .filter(|(_, l, _, _)| l == label)
                .map(|(_, _, start, end)| (*start, *end))
                .collect();
            let speech = self.of(&ranges);
            if speech.len() < MIN_SPEECH_SECS * WHISPER_RATE {
                continue;
            }
            voices.push(Voice {
                label: label.to_owned(),
                print: self.print(session, &speech, abort)?,
            });
        }
        Ok(voices)
    }

    /// The print of `speech`: the mean of the prints of its chunks.
    fn print(
        &self,
        session: &mut Session,
        speech: &[f32],
        abort: &Abort,
    ) -> Result<Vec<f32>, String> {
        let chunk = CHUNK_SECS * WHISPER_RATE;
        let mut chunks: Vec<&[f32]> = speech
            .chunks(chunk)
            .filter(|c| c.len() >= MIN_CHUNK_SECS * WHISPER_RATE)
            .collect();
        if chunks.len() > MAX_CHUNKS {
            // Spread over the whole meeting rather than its first minutes.
            let step = chunks.len() as f32 / MAX_CHUNKS as f32;
            chunks = (0..MAX_CHUNKS)
                .map(|i| chunks[(i as f32 * step) as usize])
                .collect();
        }
        let mut sum = vec![0.0f32; 0];
        for samples in chunks {
            if abort.load(Ordering::Relaxed) {
                return Err(CANCELLED.into());
            }
            let (frames, features) = self.fbank.features(samples);
            let outputs = session
                .run(ort::inputs![
                    "x" => Tensor::from_array(([1usize, frames, MELS], features)).map_err(ort_error)?,
                ])
                .map_err(ort_error)?;
            let (_, embedding) = outputs["embedding"]
                .try_extract_tensor::<f32>()
                .map_err(ort_error)?;
            let embedding = normalized(embedding.to_vec());
            if sum.is_empty() {
                sum = embedding;
            } else {
                sum.iter_mut().zip(&embedding).for_each(|(s, e)| *s += e);
            }
        }
        Ok(normalized(sum))
    }
}

/// The paragraphs (segment, label, print) that belong to another speaker
/// than their own, and the label they belong to: the speaker recognized as
/// the person they sound like, or a new label for that person, one per
/// person. Measured on the named meetings, a paragraph scores 0.58 or more
/// against its own speaker in 99 of 100 cases, and a merged-in person scores
/// 0.75 or more against their earlier meetings.
fn strays(
    voices: &[Voice],
    paragraphs: &[(usize, String, Vec<f32>)],
    gallery: Vec<(String, String, String, Vec<f32>)>,
    meeting: &str,
) -> Vec<(usize, String)> {
    let people = centres(gallery, meeting);
    let named: Vec<Guess> = best_names(voices, &people)
        .into_iter()
        .filter(|g| g.score >= AUTO_NAME)
        .collect();
    let mut next = voices
        .iter()
        .map(|v| v.label.as_str())
        .chain(paragraphs.iter().map(|(_, label, _)| label.as_str()))
        .filter_map(|label| crate::meeting::side_of(label).map(|(_, n)| n))
        .max()
        .unwrap_or(0)
        .max(1)
        + 1;
    let mut new_labels: Vec<(String, String)> = Vec::new();
    let mut moves = Vec::new();
    for (i, label, print) in paragraphs {
        let Some(own) = voices.iter().find(|v| v.label == *label) else {
            continue;
        };
        let Some((name, centre, score)) = people
            .iter()
            .map(|(name, centre)| (name, centre, dot(print, centre)))
            .max_by(|a, b| a.2.total_cmp(&b.2))
        else {
            continue;
        };
        let unlike_its_speaker = dot(print, &own.print) < STRAY_BELOW;
        // When the diarization merges two people into one speaker for long
        // stretches, the speaker's print is a blend of both and every
        // paragraph is still like it. The person the speaker is recognized as
        // tells them apart: a paragraph far more like someone else is theirs.
        let recognized_as = named
            .iter()
            .find(|g| g.label == *label)
            .and_then(|g| people.iter().find(|(n, _)| *n == g.name));
        let has_look_alike = people
            .iter()
            .any(|(other, c)| other != name && dot(c, centre) >= LOOK_ALIKE);
        let clearly_someone_else = score >= CLEARLY_FROM
            && !has_look_alike
            && recognized_as
                .is_some_and(|(n, c)| n != name && score - dot(print, c) >= CLEARER_BY);
        if !unlike_its_speaker && !clearly_someone_else {
            continue;
        }
        let already_theirs = named.iter().any(|g| g.label == *label && g.name == *name);
        if score < MOVE_FROM || already_theirs {
            continue;
        }
        let known = named
            .iter()
            .find(|g| g.name == *name)
            .map(|g| g.label.clone())
            .or_else(|| {
                new_labels
                    .iter()
                    .find(|(n, _)| n == name)
                    .map(|(_, l)| l.clone())
            });
        let target = known.unwrap_or_else(|| {
            let new = format!("{} {next}", crate::meeting::DEFAULT_REMOTE);
            next += 1;
            new_labels.push((name.clone(), new.clone()));
            new
        });
        moves.push((*i, target));
    }
    moves
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The best name for each voice among the people named in other meetings
/// than `meeting` (its 12-digit stamp), from `SUGGEST_FROM` up. Each name
/// goes to one voice at most: the one that sounds most like it.
pub fn recognize(voices: &[Voice], meeting: &str) -> Vec<Guess> {
    best_names(voices, &centres(read_gallery(), meeting))
}

/// A print per person among the gallery entries (meeting, label, name, print)
/// of other meetings than `meeting`, from their latest meetings.
fn centres(
    gallery: Vec<(String, String, String, Vec<f32>)>,
    meeting: &str,
) -> Vec<(String, Vec<f32>)> {
    let mut entries: Vec<(String, String, Vec<f32>)> = gallery
        .into_iter()
        .filter(|(m, _, _, _)| m != meeting)
        .map(|(m, _, name, print)| (m, name, print))
        .collect();
    entries.sort_by(|a, b| b.0.cmp(&a.0));
    let mut people: Vec<(String, Vec<f32>, usize)> = Vec::new();
    for (_, name, print) in entries {
        match people.iter_mut().find(|(n, _, _)| *n == name) {
            Some((_, sum, count)) if *count < MEETINGS_PER_PERSON => {
                sum.iter_mut().zip(&print).for_each(|(s, p)| *s += p);
                *count += 1;
            }
            Some(_) => {}
            None => people.push((name, print, 1)),
        }
    }
    people
        .into_iter()
        .map(|(name, sum, _)| (name, normalized(sum)))
        .collect()
}

/// The best person of `centres` for each voice, from `SUGGEST_FROM` up.
fn best_names(voices: &[Voice], centres: &[(String, Vec<f32>)]) -> Vec<Guess> {
    let mut pairs: Vec<Guess> = Vec::new();
    for voice in voices {
        for (name, centre) in centres {
            let score = dot(&voice.print, centre);
            if score >= SUGGEST_FROM {
                pairs.push(Guess {
                    label: voice.label.clone(),
                    name: name.clone(),
                    score,
                });
            }
        }
    }
    pairs.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut guesses: Vec<Guess> = Vec::new();
    for pair in pairs {
        let taken = guesses
            .iter()
            .any(|g| g.label == pair.label || g.name == pair.name);
        if !taken {
            guesses.push(pair);
        }
    }
    guesses
}

/// The spelling the gallery already has for `name`, when the speaker with
/// `label` sounds like that person in other meetings than `meeting` and the
/// two names differ only by a few letters ("Sárkozi" for "Sárközi"). Without
/// this every misspelling becomes a person of its own, and the prints of one
/// voice are split between them.
pub fn known_spelling(voices: &[Voice], label: &str, name: &str, meeting: &str) -> Option<String> {
    let voice = voices.iter().find(|v| v.label == label)?;
    spelling_among(&centres(read_gallery(), meeting), voice, name)
}

fn spelling_among(centres: &[(String, Vec<f32>)], voice: &Voice, name: &str) -> Option<String> {
    if centres.iter().any(|(known, _)| known == name) {
        return None;
    }
    centres
        .iter()
        .filter(|(known, _)| typos_between(known, name) <= MAX_TYPOS)
        .map(|(known, centre)| (known, dot(&voice.print, centre)))
        .filter(|(_, score)| *score >= AUTO_NAME)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(known, _)| known.clone())
}

/// Letters to add, drop or replace to turn one name into the other (the
/// Levenshtein distance), ignoring case.
fn typos_between(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.to_lowercase().chars().collect();
    let b: Vec<char> = b.to_lowercase().chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let replaced = diagonal + usize::from(x != y);
            diagonal = row[j + 1];
            row[j + 1] = replaced.min(row[j] + 1).min(row[j + 1] + 1);
        }
    }
    row[b.len()]
}

/// Keeps the voices of `meeting` under the names they have now. Whatever the
/// meeting had in the gallery before is replaced, so renaming a speaker moves
/// their print to the new name, and saving twice keeps it once. `names` pairs
/// labels with names; a label still called by a default (Remote 2) is no one.
pub fn learn(meeting: &str, voices: &[Voice], names: &[(String, String)]) -> Result<(), String> {
    let mut gallery: Vec<(String, String, String, Vec<f32>)> = read_gallery()
        .into_iter()
        .filter(|(m, _, _, _)| m != meeting)
        .collect();
    for voice in voices {
        let Some((_, name)) = names.iter().find(|(label, _)| *label == voice.label) else {
            continue;
        };
        if !is_person(name) {
            continue;
        }
        gallery.push((
            meeting.to_owned(),
            voice.label.clone(),
            name.clone(),
            voice.print.clone(),
        ));
    }
    write_gallery(&gallery)
}

/// Remembers the speaker with `label` in `meeting` as `name`, in place of
/// whatever that speaker was remembered as before. Only a name you confirm
/// gets here: a first name typed while looking up the surname, or a guess
/// that was never checked, would otherwise teach the next meetings wrong.
pub fn confirm(meeting: &str, voices: &[Voice], label: &str, name: &str) -> Result<(), String> {
    let mut gallery: Vec<(String, String, String, Vec<f32>)> = read_gallery()
        .into_iter()
        .filter(|(m, l, _, _)| !(m == meeting && l == label))
        .collect();
    if let Some(voice) = voices.iter().find(|v| v.label == label)
        && is_person(name)
    {
        gallery.push((
            meeting.to_owned(),
            label.to_owned(),
            name.to_owned(),
            voice.print.clone(),
        ));
    }
    write_gallery(&gallery)
}

/// Forgets who the speaker with `label` in `meeting` was, or everyone in it
/// for `None`: a speaker renamed without confirming, or a meeting transcribed
/// again, whose labels may now belong to other people.
pub fn forget(meeting: &str, label: Option<&str>) -> Result<(), String> {
    let gallery: Vec<(String, String, String, Vec<f32>)> = read_gallery();
    let kept: Vec<(String, String, String, Vec<f32>)> = gallery
        .iter()
        .filter(|(m, l, _, _)| !(m == meeting && label.is_none_or(|label| l == label)))
        .cloned()
        .collect();
    if kept.len() == gallery.len() {
        return Ok(());
    }
    write_gallery(&kept)
}

fn write_gallery(gallery: &[(String, String, String, Vec<f32>)]) -> Result<(), String> {
    let list: Vec<Value> = gallery
        .iter()
        .map(|(m, label, name, print)| json!({ "meeting": m, "label": label, "name": name, "print": print }))
        .collect();
    write_private(&gallery_path(), &json!({ "version": 1, "voices": list }))
}

/// Keeps the prints of a meeting's speakers with its tracks.
pub fn save(meeting_dir: &Path, voices: &[Voice]) -> Result<(), String> {
    let list: Vec<Value> = voices
        .iter()
        .map(|v| json!({ "label": v.label, "print": v.print }))
        .collect();
    let dir = meeting_dir.join(crate::export::TRACKS_DIR);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    write_private(
        &dir.join(MEETING_FILE),
        &json!({ "version": 1, "voices": list }),
    )
}

/// The prints kept with a meeting; none for a meeting from before them.
pub fn load(meeting_dir: &Path) -> Vec<Voice> {
    let path = meeting_dir
        .join(crate::export::TRACKS_DIR)
        .join(MEETING_FILE);
    let Some(value) = std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
    else {
        return Vec::new();
    };
    value["voices"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| {
            Some(Voice {
                label: v["label"].as_str()?.to_owned(),
                print: floats(&v["print"])?,
            })
        })
        .collect()
}

fn gallery_path() -> PathBuf {
    crate::transcribe::models_dir().with_file_name(GALLERY_FILE)
}

/// (meeting, label, name, print) for every named voice.
fn read_gallery() -> Vec<(String, String, String, Vec<f32>)> {
    let Ok(text) = std::fs::read_to_string(gallery_path()) else {
        return Vec::new();
    };
    let Ok(value) = serde_json::from_str::<Value>(&text) else {
        eprintln!(
            "{}: {} is not valid JSON; no voices are recognized",
            crate::APP_NAME,
            gallery_path().display()
        );
        return Vec::new();
    };
    value["voices"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| {
            Some((
                v["meeting"].as_str()?.to_owned(),
                v["label"].as_str()?.to_owned(),
                v["name"].as_str()?.to_owned(),
                floats(&v["print"])?,
            ))
        })
        // Entries learned before names were checked this way drop out here,
        // and with them from the file the next time anything is learned.
        .filter(|(_, _, name, _)| is_person(name))
        .collect()
}

/// Whether a speaker's name is someone's, not a default label. People type
/// "remote 2" by hand as often as the app writes "Remote 2", so case and
/// spacing don't decide it; learning a label as a person would later name
/// strangers after it.
pub fn is_person(name: &str) -> bool {
    let words: Vec<&str> = name.split_whitespace().collect();
    let is_side = |word: &str| {
        [crate::meeting::DEFAULT_YOU, crate::meeting::DEFAULT_REMOTE]
            .iter()
            .any(|side| word.eq_ignore_ascii_case(side))
    };
    match words.as_slice() {
        [] => false,
        [side] => !is_side(side),
        [side, n] => !(is_side(side) && n.parse::<usize>().is_ok()),
        _ => true,
    }
}

fn floats(value: &Value) -> Option<Vec<f32>> {
    value
        .as_array()?
        .iter()
        .map(|x| x.as_f64().map(|x| x as f32))
        .collect()
}

/// Writes through a temporary file, so a crash never leaves half a gallery,
/// and only you can read the result.
fn write_private(path: &Path, value: &Value) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(PRIVATE)
        .open(&part)
        .map_err(|e| format!("{}: {e}", part.display()))?;
    file.write_all(value.to_string().as_bytes())
        .map_err(|e| format!("{}: {e}", part.display()))?;
    std::fs::rename(&part, path).map_err(|e| format!("{}: {e}", path.display()))
}

fn ort_error(e: impl std::fmt::Display) -> String {
    format!("voice model: {e}")
}

fn normalized(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    v
}

/// Kaldi's filterbank features as the model was trained on them (what
/// kaldi-native-fbank gives sherpa-onnx): 25 ms Povey windows every 10 ms,
/// 80 mel bands from 20 Hz to 8 kHz, log energies, no dither, and the mean
/// over the chunk taken off every band.
struct Fbank {
    window: Vec<f32>,
    /// Per mel band, the weight of each FFT bin (the Nyquist bin has none).
    filters: Vec<[f32; N_FFT / 2]>,
}

impl Fbank {
    fn new() -> Self {
        let window = (0..WIN)
            .map(|i| {
                let hann =
                    0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (WIN - 1) as f32).cos();
                hann.powf(0.85)
            })
            .collect();
        let mel = |hz: f32| 1127.0 * (1.0 + hz / 700.0).ln();
        let (low, high) = (mel(LOW_HZ), mel(HIGH_HZ));
        let step = (high - low) / (MELS + 1) as f32;
        let filters = (0..MELS)
            .map(|band| {
                let (left, centre, right) = (
                    low + step * band as f32,
                    low + step * (band + 1) as f32,
                    low + step * (band + 2) as f32,
                );
                let mut weights = [0.0f32; N_FFT / 2];
                for (bin, weight) in weights.iter_mut().enumerate() {
                    let m = mel(bin as f32 * WHISPER_RATE as f32 / N_FFT as f32);
                    *weight = ((m - left) / (centre - left))
                        .min((right - m) / (right - centre))
                        .max(0.0);
                }
                weights
            })
            .collect();
        Self { window, filters }
    }

    /// The frame count and the features, frames x `MELS`, row-major.
    fn features(&self, samples: &[f32]) -> (usize, Vec<f32>) {
        if samples.len() < WIN {
            return (0, Vec::new());
        }
        let frames = 1 + (samples.len() - WIN) / HOP;
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(N_FFT);
        let mut input = fft.make_input_vec();
        let mut spectrum = fft.make_output_vec();
        let mut out = Vec::with_capacity(frames * MELS);
        for f in 0..frames {
            let frame = &samples[f * HOP..f * HOP + WIN];
            let mean = frame.iter().sum::<f32>() / WIN as f32;
            input.iter_mut().for_each(|x| *x = 0.0);
            for (i, x) in frame.iter().enumerate() {
                input[i] = x - mean;
            }
            for i in (1..WIN).rev() {
                input[i] -= PREEMPHASIS * input[i - 1];
            }
            input[0] *= 1.0 - PREEMPHASIS;
            for (x, w) in input.iter_mut().zip(&self.window) {
                *x *= w;
            }
            let _ = fft.process(&mut input, &mut spectrum);
            let power: Vec<f32> = spectrum[..N_FFT / 2].iter().map(|c| c.norm_sqr()).collect();
            for weights in &self.filters {
                let energy: f32 = weights.iter().zip(&power).map(|(w, p)| w * p).sum();
                out.push(energy.max(f32::EPSILON).ln());
            }
        }
        for band in 0..MELS {
            let mean = (0..frames).map(|f| out[f * MELS + band]).sum::<f32>() / frames as f32;
            (0..frames).for_each(|f| out[f * MELS + band] -= mean);
        }
        (frames, out)
    }
}

/// `learn-voices [meeting folder...]`: learns the voices of the people already
/// named in earlier meetings (all of ~/Documents/Meetings by default), so the
/// next meeting recognizes them. Their prints come from the paragraphs in
/// transcript.md on the computer track.
pub fn cli(args: &[String]) -> gtk::glib::ExitCode {
    let folders: Vec<PathBuf> = if args.is_empty() {
        let root = gtk::glib::home_dir().join("Documents/Meetings");
        let mut list: Vec<PathBuf> = std::fs::read_dir(&root)
            .map(|dir| {
                dir.flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect()
            })
            .unwrap_or_default();
        list.sort();
        list
    } else {
        args.iter().map(PathBuf::from).collect()
    };
    let (events, _rx) = async_channel::unbounded();
    let abort = Abort::default();
    let mut learned = 0;
    for folder in folders {
        let name = folder
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_owned();
        let stamp: String = name.chars().take(12).collect();
        let Some((_, manifest)) = crate::meeting::open(&folder) else {
            continue;
        };
        let computer_track = folder.join(crate::export::TRACKS_DIR).join("computer.ogg");
        let Ok(markdown) = std::fs::read_to_string(folder.join("transcript.md")) else {
            continue;
        };
        if manifest.imported.is_some() || !computer_track.exists() {
            continue;
        }
        // transcript.md shows names; the prints are kept by label.
        let label_of: Vec<(String, String)> = manifest
            .speakers
            .iter()
            .cloned()
            .zip(manifest.default_labels())
            .collect();
        let named: Vec<(String, String)> = label_of
            .iter()
            .filter(|(name, label)| {
                crate::meeting::side_of(label)
                    .is_some_and(|(side, _)| side == crate::meeting::DEFAULT_REMOTE)
                    && is_person(name)
            })
            .map(|(name, label)| (label.clone(), name.clone()))
            .collect();
        if named.is_empty() {
            continue;
        }
        let lines: Vec<(i64, String)> = markdown
            .lines()
            .filter_map(crate::ui::parse_segment)
            .map(|(time, speaker, _)| (crate::ui::clock_to_ms(time), speaker.to_owned()))
            .collect();
        let segments: Vec<Segment> = lines
            .iter()
            .enumerate()
            .filter_map(|(i, (start_ms, speaker))| {
                let (_, label) = label_of.iter().find(|(name, _)| name == speaker)?;
                let next = lines.get(i + 1).map_or(i64::MAX, |(t, _)| *t);
                Some(Segment {
                    start_ms: *start_ms,
                    end_ms: next.min(start_ms + MAX_PARAGRAPH_MS),
                    speaker: label.clone(),
                    text: String::new(),
                })
            })
            .collect();
        // A print made while transcribing beats one read back from paragraphs.
        let kept = load(&folder);
        let result = if kept.is_empty() {
            crate::transcribe::load_track(&computer_track)
                .and_then(|computer| of_remote(&computer, &segments, &stamp, &events, &abort))
                .map(|remote| remote.voices)
                .and_then(|voices| save(&folder, &voices).map(|_| voices))
        } else {
            Ok(kept)
        }
        .and_then(|voices| learn(&stamp, &voices, &named).map(|_| voices));
        match result {
            Ok(voices) => {
                let names: Vec<&str> = named
                    .iter()
                    .filter(|(label, _)| voices.iter().any(|v| v.label == *label))
                    .map(|(_, name)| name.as_str())
                    .collect();
                learned += names.len();
                println!("{name}: {}", names.join(", "));
            }
            Err(e) => eprintln!("{name}: {e}"),
        }
    }
    println!("{learned} voices learned into {}", gallery_path().display());
    gtk::glib::ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice(label: &str, print: &[f32]) -> Voice {
        Voice {
            label: label.to_owned(),
            print: normalized(print.to_vec()),
        }
    }

    fn entry(meeting: &str, name: &str, print: &[f32]) -> (String, String, String, Vec<f32>) {
        (
            meeting.to_owned(),
            "Remote 1".to_owned(),
            name.to_owned(),
            normalized(print.to_vec()),
        )
    }

    #[test]
    fn a_misspelled_name_of_a_known_voice_gets_its_known_spelling() {
        let gallery = vec![
            entry("202610010900", "Eszter Sárközi", &[1.0, 0.0]),
            entry("202610010900", "Marek Rathouzský", &[0.0, 1.0]),
        ];
        let people = centres(gallery, "202610230900");
        let eszter = voice("Remote 1", &[0.9, 0.1]);
        let known = |name: &str| spelling_among(&people, &eszter, name);
        assert_eq!(known("Eszter Sárkozi").as_deref(), Some("Eszter Sárközi"));
        assert_eq!(known("eszter sarkozi").as_deref(), Some("Eszter Sárközi"));
        // Spelled as before, someone else entirely, or a similar name on
        // another voice: the name stays as typed.
        assert_eq!(known("Eszter Sárközi"), None);
        assert_eq!(known("Petra Nová"), None);
        assert_eq!(known("Marek Ratouszký"), None);
        assert_eq!(typos_between("Marek Ratouszký", "Marek Rathouzský"), 3);
    }

    #[test]
    fn each_name_goes_to_the_voice_most_like_it() {
        let gallery = vec![entry("202610010900", "Petr", &[1.0, 0.0, 0.0])];
        // Both sound like Petr; only the closer one is him.
        let voices = [
            voice("Remote 1", &[0.8, 0.6, 0.0]),
            voice("Remote 2", &[0.95, 0.0, 0.3]),
        ];
        let guesses = best_names(&voices, &centres(gallery, "202610230900"));
        assert_eq!(guesses.len(), 1);
        assert_eq!(guesses[0].label, "Remote 2");
        assert_eq!(guesses[0].name, "Petr");
        assert!(guesses[0].score >= AUTO_NAME);
    }

    #[test]
    fn a_meeting_is_not_recognized_from_its_own_voices() {
        let gallery = vec![
            entry("202610230900", "Petr", &[1.0, 0.0]),
            entry("202610010900", "Jana", &[0.0, 1.0]),
        ];
        let guesses = best_names(
            &[voice("Remote", &[1.0, 0.0])],
            &centres(gallery, "202610230900"),
        );
        assert!(guesses.is_empty());
    }

    #[test]
    fn a_voice_unlike_everyone_stays_unnamed() {
        let gallery = vec![entry("202610010900", "Petr", &[1.0, 0.0])];
        let guesses = best_names(
            &[voice("Remote", &[0.3, 1.0])],
            &centres(gallery, "202610230900"),
        );
        assert!(guesses.is_empty());
    }

    #[test]
    fn a_paragraph_that_sounds_like_someone_else_goes_to_them() {
        let gallery = vec![
            entry("202610010900", "Petr", &[1.0, 0.0, 0.0]),
            entry("202610010900", "Jana", &[0.0, 1.0, 0.0]),
            entry("202610010900", "Marek", &[0.0, 0.0, 1.0]),
        ];
        let voices = [
            voice("Remote 1", &[1.0, 0.1, 0.0]),
            voice("Remote 2", &[0.1, 1.0, 0.0]),
        ];
        let paragraphs = vec![
            // Petr's own speaker: stays.
            (0, "Remote 1".to_owned(), normalized(vec![0.9, 0.2, 0.1])),
            // Jana inside Petr's speaker: goes to hers.
            (1, "Remote 1".to_owned(), normalized(vec![0.0, 1.0, 0.1])),
            // Marek, merged into both: one new speaker for him.
            (2, "Remote 1".to_owned(), normalized(vec![0.05, 0.0, 1.0])),
            (3, "Remote 2".to_owned(), normalized(vec![0.0, 0.05, 1.0])),
            // Unlike its speaker but like no one known well enough: stays.
            (4, "Remote 2".to_owned(), normalized(vec![0.6, 0.2, 0.6])),
        ];
        let moves = strays(&voices, &paragraphs, gallery, "202610230900");
        assert_eq!(
            moves,
            vec![
                (1, "Remote 2".to_owned()),
                (2, "Remote 3".to_owned()),
                (3, "Remote 3".to_owned()),
            ]
        );
    }

    #[test]
    fn a_person_merged_into_someone_for_a_stretch_goes_back_to_their_speaker() {
        let gallery = vec![
            entry("202610010900", "Ondra", &[1.0, 0.0, 0.0, 0.0]),
            entry("202610010900", "Kristian", &[0.0, 1.0, 0.0, 0.0]),
            entry("202610010900", "Jan", &[0.0, 0.0, 1.0, 0.0]),
            entry("202610010900", "Pavel", &[0.0, 0.0, 0.9, 0.44]),
        ];
        // Remote 1 is Kristian with Ondra's first minutes in it, so Ondra's
        // paragraphs are still like Remote 1 as a whole.
        let voices = [
            voice("Remote 1", &[0.6, 0.8, 0.0, 0.0]),
            voice("Remote 2", &[1.0, 0.0, 0.0, 0.0]),
            voice("Remote 3", &[0.0, 0.3, 0.9, 0.0]),
        ];
        let paragraphs = vec![
            (0, "Remote 1".to_owned(), normalized(vec![0.95, 0.3, 0.0, 0.0])),
            (1, "Remote 1".to_owned(), normalized(vec![0.2, 1.0, 0.0, 0.0])),
            // Like Kristian and Ondra alike: stays.
            (2, "Remote 1".to_owned(), normalized(vec![0.7, 0.7, 0.0, 0.0])),
            // Pavel sounds like Jan, so he is not pulled out of Jan's speaker.
            (3, "Remote 3".to_owned(), normalized(vec![0.0, 0.0, 0.6, 0.8])),
        ];
        let moves = strays(&voices, &paragraphs, gallery, "202610230900");
        assert_eq!(moves, vec![(0, "Remote 2".to_owned())]);
    }

    #[test]
    fn a_lone_remote_speaker_gets_a_numbered_newcomer() {
        let gallery = vec![
            entry("202610010900", "Petr", &[1.0, 0.0]),
            entry("202610010900", "Marek", &[0.0, 1.0]),
        ];
        let paragraphs = vec![(0, "Remote".to_owned(), normalized(vec![0.0, 1.0]))];
        let moves = strays(
            &[voice("Remote", &[1.0, 0.0])],
            &paragraphs,
            gallery,
            "202610230900",
        );
        assert_eq!(moves, vec![(0, "Remote 2".to_owned())]);
    }

    #[test]
    fn default_labels_are_no_one_whatever_their_case() {
        for label in ["Remote", "remote 2", "REMOTE  3", "you", " ", ""] {
            assert!(!is_person(label), "{label:?}");
        }
        for name in ["Jan Kelbl", "Remote Team", "Youshrin Yearoo", "Kristián"] {
            assert!(is_person(name), "{name:?}");
        }
    }

    #[test]
    fn filterbank_frames_follow_kaldi() {
        let one_second: Vec<f32> = (0..WHISPER_RATE)
            .map(|i| (i as f32 * 0.05).sin() * 0.1)
            .collect();
        let (frames, features) = Fbank::new().features(&one_second);
        assert_eq!(frames, 1 + (WHISPER_RATE - WIN) / HOP);
        assert_eq!(features.len(), frames * MELS);
        // The mean of every band is taken off.
        let band_mean: f32 = (0..frames).map(|f| features[f * MELS]).sum::<f32>() / frames as f32;
        assert!(band_mean.abs() < 1e-3);
    }
}
