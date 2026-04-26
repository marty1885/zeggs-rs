//! Minimal BVH parser + writer. Mirrors `ZEGGS/anim/bvh.py`.
//!
//! The file format in question is plain text and follows a deterministic
//! structure, so the loader is a straightforward state machine rather than a
//! proper grammar.

use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

pub struct Anim {
    pub names: Vec<String>,
    pub parents: Vec<i32>, // -1 for root
    pub offsets: Vec<[f32; 3]>,
    pub order: String, // e.g. "zyx"
    pub frametime: f32,
    pub positions: Vec<Vec<[f32; 3]>>, // [frame][joint]
    pub rotations: Vec<Vec<[f32; 3]>>, // [frame][joint] — Euler degrees
}

impl Anim {
    pub fn njoints(&self) -> usize { self.names.len() }
    pub fn nframes(&self) -> usize { self.rotations.len() }
}

fn chanmap(tok: &str) -> Option<char> {
    match tok { "Xrotation" => Some('x'), "Yrotation" => Some('y'), "Zrotation" => Some('z'), _ => None }
}

pub fn load(path: &Path) -> Result<Anim> {
    let f = File::open(path).with_context(|| format!("open bvh {}", path.display()))?;
    let rdr = BufReader::new(f);

    let mut names: Vec<String> = Vec::new();
    let mut parents: Vec<i32> = Vec::new();
    let mut offsets: Vec<[f32; 3]> = Vec::new();
    let mut active: i32 = -1;
    let mut end_site = false;
    let mut order: Option<String> = None;
    let mut channels: usize = 0;
    let mut state_body = false;
    let mut fnum: usize = 0;
    let mut frametime: f32 = 1.0 / 60.0;
    let mut positions: Vec<Vec<[f32; 3]>> = Vec::new();
    let mut rotations: Vec<Vec<[f32; 3]>> = Vec::new();
    let mut frame_idx = 0usize;

    for line in rdr.lines() {
        let line = line?;
        if !state_body {
            let trimmed = line.trim();
            if trimmed.starts_with("HIERARCHY") || trimmed.starts_with("MOTION") { continue; }
            if trimmed.starts_with("ROOT ") {
                let name = trimmed[5..].trim().to_string();
                names.push(name);
                offsets.push([0.0; 3]);
                parents.push(active);
                active = (parents.len() - 1) as i32;
                continue;
            }
            if trimmed == "{" { continue; }
            if trimmed == "}" {
                if end_site { end_site = false; }
                else if active >= 0 { active = parents[active as usize]; }
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("OFFSET") {
                let mut it = rest.split_whitespace();
                let a: f32 = it.next().ok_or_else(|| anyhow!("OFFSET parse"))?.parse()?;
                let b: f32 = it.next().ok_or_else(|| anyhow!("OFFSET parse"))?.parse()?;
                let c: f32 = it.next().ok_or_else(|| anyhow!("OFFSET parse"))?.parse()?;
                if !end_site && active >= 0 { offsets[active as usize] = [a, b, c]; }
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("CHANNELS") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                channels = parts[0].parse()?;
                if order.is_none() {
                    let (s, e) = if channels == 3 { (1, 4) } else { (4, 7) };
                    if e <= parts.len() {
                        let mut o = String::new();
                        let mut ok = true;
                        for p in &parts[s..e] {
                            match chanmap(p) { Some(c) => o.push(c), None => { ok = false; break; } }
                        }
                        if ok { order = Some(o); }
                    }
                }
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("JOINT ") {
                names.push(rest.trim().to_string());
                offsets.push([0.0; 3]);
                parents.push(active);
                active = (parents.len() - 1) as i32;
                continue;
            }
            if trimmed.starts_with("End Site") { end_site = true; continue; }
            if let Some(rest) = trimmed.strip_prefix("Frames:") {
                fnum = rest.trim().parse()?;
                let njoints = parents.len();
                // Initialize each frame with the rest-pose offsets; root is filled per-frame.
                positions = (0..fnum).map(|_| offsets.clone()).collect();
                rotations = (0..fnum).map(|_| vec![[0.0_f32; 3]; njoints]).collect();
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("Frame Time:") {
                frametime = rest.trim().parse()?;
                state_body = true;
                continue;
            }
        } else {
            let nums: Vec<f32> = line.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            if nums.is_empty() { continue; }
            let n = parents.len();
            match channels {
                3 => {
                    positions[frame_idx][0] = [nums[0], nums[1], nums[2]];
                    for j in 0..n {
                        let o = 3 + j*3;
                        rotations[frame_idx][j] = [nums[o], nums[o+1], nums[o+2]];
                    }
                }
                6 => {
                    for j in 0..n {
                        let o = j*6;
                        positions[frame_idx][j] = [nums[o], nums[o+1], nums[o+2]];
                        rotations[frame_idx][j] = [nums[o+3], nums[o+4], nums[o+5]];
                    }
                }
                _ => bail!("unsupported BVH channels: {}", channels),
            }
            frame_idx += 1;
            if frame_idx == fnum { break; }
        }
    }

    let order = order.ok_or_else(|| anyhow!("no channel order parsed"))?;
    Ok(Anim { names, parents, offsets, order, frametime, positions, rotations })
}

fn chan_inv(c: char) -> &'static str {
    match c { 'x' => "Xrotation", 'y' => "Yrotation", 'z' => "Zrotation", _ => panic!() }
}

pub fn save(path: &Path, anim: &Anim) -> Result<()> {
    let mut f = File::create(path)?;
    let n = anim.njoints();
    let ord: Vec<char> = anim.order.chars().collect();
    writeln!(f, "HIERARCHY")?;
    writeln!(f, "ROOT {}", anim.names[0])?;
    writeln!(f, "{{")?;
    let mut t = String::from("\t");
    writeln!(f, "{t}OFFSET {} {} {}", anim.offsets[0][0], anim.offsets[0][1], anim.offsets[0][2])?;
    writeln!(f, "{t}CHANNELS 6 Xposition Yposition Zposition {} {} {}",
        chan_inv(ord[0]), chan_inv(ord[1]), chan_inv(ord[2]))?;

    let mut jseq: Vec<usize> = vec![0];
    // Recursively write joints whose parent == 0 first.
    fn write_joint(
        f: &mut File, anim: &Anim, ord: &[char], t: &mut String, i: usize, jseq: &mut Vec<usize>,
    ) -> Result<()> {
        jseq.push(i);
        writeln!(f, "{t}JOINT {}", anim.names[i])?;
        writeln!(f, "{t}{{")?;
        t.push('\t');
        writeln!(f, "{t}OFFSET {} {} {}", anim.offsets[i][0], anim.offsets[i][1], anim.offsets[i][2])?;
        writeln!(f, "{t}CHANNELS 3 {} {} {}", chan_inv(ord[0]), chan_inv(ord[1]), chan_inv(ord[2]))?;
        let mut leaf = true;
        for j in 0..anim.njoints() {
            if anim.parents[j] == i as i32 {
                leaf = false;
                write_joint(f, anim, ord, t, j, jseq)?;
            }
        }
        if leaf {
            writeln!(f, "{t}End Site")?;
            writeln!(f, "{t}{{")?;
            t.push('\t');
            writeln!(f, "{t}OFFSET 0 0 0")?;
            t.pop();
            writeln!(f, "{t}}}")?;
        }
        t.pop();
        writeln!(f, "{t}}}")?;
        Ok(())
    }
    for i in 0..n {
        if anim.parents[i] == 0 {
            write_joint(&mut f, anim, &ord, &mut t, i, &mut jseq)?;
        }
    }
    writeln!(f, "}}")?;
    writeln!(f, "MOTION")?;
    writeln!(f, "Frames: {}", anim.nframes())?;
    writeln!(f, "Frame Time: {}", anim.frametime)?;

    for fr in 0..anim.nframes() {
        for &j in &jseq {
            let p = anim.positions[fr][j];
            let r = anim.rotations[fr][j];
            if j == 0 {
                write!(f, "{} {} {} {} {} {} ", p[0], p[1], p[2], r[0], r[1], r[2])?;
            } else {
                write!(f, "{} {} {} ", r[0], r[1], r[2])?;
            }
        }
        writeln!(f)?;
    }
    Ok(())
}
