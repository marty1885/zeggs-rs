mod anim;
mod audio;
mod bvh;
mod meta;
mod model;
mod pose;
mod quat;
mod stream;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use ndarray::{s, ArrayView, Dimension};

use crate::anim::{preprocess, first_pose, pack_style_example};
use crate::model::Zeggs;
use crate::pose::{PoseState, StyleEmbedding};
use crate::quat::{orthogonalize_from_xy, quat_from_xform, quat_mul, quat_mul_vec, quat_to_euler};
use crate::stream::StreamingZeggs;

fn dump_dir() -> Option<PathBuf> {
    std::env::var("ZEGGS_DUMP").ok().map(PathBuf::from)
}

/// Write tensor as raw little-endian f32 bytes; shape lives in a sidecar .shape
/// file as a space-separated integer list. Python loads with
/// `np.fromfile(f, dtype='<f4').reshape(shape)`.
fn dump_bin<D: Dimension>(dir: &Path, name: &str, view: ArrayView<f32, D>) {
    use std::io::Write;
    let bin_path = dir.join(format!("{name}.bin"));
    let shp_path = dir.join(format!("{name}.shape"));
    let contig = view.to_owned();
    let slice = contig.as_slice_memory_order().expect("contig");
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4)
    };
    if let Ok(mut f) = std::fs::File::create(&bin_path) { let _ = f.write_all(bytes); }
    let shape_str: String = view.shape().iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" ");
    if let Ok(mut f) = std::fs::File::create(&shp_path) { let _ = f.write_all(shape_str.as_bytes()); }
}

fn usage() -> ! {
    eprintln!(
        "usage: zeggs_infer <onnx_out_dir> <audio.wav> <style> <first_pose.bvh> <out.bvh>\n\
         \n\
         <style> is either a path to a style BVH (v1 example-based) or a label\n\
         name e.g. Neutral/Happy/Sad (v2 label-based). The runner picks the path\n\
         based on meta.json:style_kind."
    );
    std::process::exit(2);
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 6 { usage(); }
    let out_dir = PathBuf::from(&args[1]);
    let wav_path = Path::new(&args[2]);
    let style_arg = &args[3];
    let first_bvh = Path::new(&args[4]);
    let out_bvh = Path::new(&args[5]);

    println!("[1/6] loading ONNX graphs from {}", out_dir.display());
    let mut zeggs = Zeggs::load(&out_dir).context("loading zeggs ONNX graphs")?;
    let nj = zeggs.meta.njoints;
    let dt = zeggs.meta.dt;
    let style_kind = zeggs.meta.style_kind.clone();

    println!("[2/6] loading + featurizing audio: {}", wav_path.display());
    let samples = audio::load_wav(wav_path)?;
    let audio_feats = audio::audio_to_features(&samples);
    let n_frames = audio_feats.shape()[1];
    println!("       audio_features: {:?}  (T = {n_frames} @ 60 Hz)", audio_feats.shape());

    println!("[3/6] resolving style ({}): {}", style_kind, style_arg);
    let style_emb: StyleEmbedding = match style_kind.as_str() {
        "example" => {
            let style_bvh = Path::new(style_arg);
            let style_anim = bvh::load(style_bvh)?;
            if style_anim.njoints() != nj {
                bail!("style BVH has {} joints; model expects {}", style_anim.njoints(), nj);
            }
            let style_proc = preprocess(&style_anim)?;
            let mut style_example = pack_style_example(&style_proc);
            // The exported style_encoder has a *baked-in* positional-encoding table,
            // so the style window is capped at whatever was used at export time.
            const STYLE_MAX_FRAMES: usize = 4096;
            if style_example.shape()[1] > STYLE_MAX_FRAMES {
                eprintln!("       style BVH has {} frames, truncating to {} (PE limit)",
                          style_example.shape()[1], STYLE_MAX_FRAMES);
                style_example = style_example.slice(s![.., ..STYLE_MAX_FRAMES, ..]).to_owned();
            }
            println!("       style_example: {:?}", style_example.shape());
            zeggs.encode_style(&style_example)?
        }
        "label" => {
            let emb = zeggs.one_hot_style(style_arg)?;
            println!("       style one-hot: {:?}  (label={})", emb.shape(), style_arg);
            emb
        }
        other => bail!("unknown meta.style_kind {:?} (expected \"example\" or \"label\")", other),
    };

    println!("[4/6] loading first-pose BVH: {}", first_bvh.display());
    let first_anim = bvh::load(first_bvh)?;
    if first_anim.njoints() != nj {
        bail!("first-pose BVH has {} joints; model expects {}", first_anim.njoints(), nj);
    }
    let first_proc = preprocess(&first_anim)?;
    let fp = first_pose(&first_proc);

    let dd = dump_dir();
    if let Some(ref d) = dd {
        std::fs::create_dir_all(d).ok();
        dump_bin(d, "audio_feats", audio_feats.slice(s![0, .., ..]));
        dump_bin(d, "style_emb", style_emb.slice(s![0, ..]));
        dump_bin(d, "gaze_pos", fp.gaze.slice(s![0, ..]));
        dump_bin(d, "first_pose_root_pos", fp.root_pos.slice(s![0, ..]));
        dump_bin(d, "first_pose_root_rot", fp.root_rot.slice(s![0, ..]));
        dump_bin(d, "first_pose_root_vel", fp.root_vel.slice(s![0, ..]));
        dump_bin(d, "first_pose_root_vrt", fp.root_vrt.slice(s![0, ..]));
        dump_bin(d, "first_pose_lpos", fp.lpos.slice(s![0, .., ..]));
        dump_bin(d, "first_pose_ltxy", fp.ltxy.slice(s![0, .., .., ..]));
        dump_bin(d, "first_pose_lvel", fp.lvel.slice(s![0, .., ..]));
        dump_bin(d, "first_pose_lvrt", fp.lvrt.slice(s![0, .., ..]));
        // Full-sequence speech encoding — ONNX graph takes dynamic T, so we run
        // it once on the whole mel block (no streaming) to compare against
        // Python's one-shot encoding. This also smoke-tests whether the
        // streaming speech path is bit-exact w.r.t. the full-sequence path.
        let speech_full = zeggs.encode_speech(&audio_feats)?;
        dump_bin(d, "speech_enc", speech_full.slice(s![0, .., ..]));

        // Windowed (streaming) speech encoding: for each frame t, build a
        // 31-frame window with replicate-pad and take the center output.
        // Exactly what StreamingZeggs::poll feeds into the decoder.
        // If this differs from speech_enc, the streaming path diverges from
        // one-shot — likely cause of the "hands barely moving" symptom.
        const LOOKAHEAD: usize = 15;
        const WINDOW: usize = 2 * LOOKAHEAD + 1;
        let t_total = audio_feats.shape()[1];
        let mut speech_win_full = ndarray::Array2::<f32>::zeros((t_total, 64));
        let mut window = ndarray::Array3::<f32>::zeros((1, WINDOW, 81));
        for t in 0..t_total {
            for k in 0..WINDOW {
                let src = (t as isize + k as isize - LOOKAHEAD as isize)
                    .clamp(0, t_total as isize - 1) as usize;
                for dd in 0..81 { window[[0, k, dd]] = audio_feats[[0, src, dd]]; }
            }
            let w_out = zeggs.encode_speech(&window)?;
            for c in 0..64 { speech_win_full[[t, c]] = w_out[[0, LOOKAHEAD, c]]; }
        }
        dump_bin(d, "speech_enc_windowed", speech_win_full.view());

        // In-process diff: max|Δ| / mean|Δ| / cos(full-batch, windowed).
        // cos=1.0 means streaming ≡ one-shot at the speech encoder.
        let mut max_d: f32 = 0.0; let mut sum_d: f64 = 0.0; let mut n: usize = 0;
        let mut dot: f64 = 0.0; let mut na: f64 = 0.0; let mut nb: f64 = 0.0;
        for t in 0..t_total {
            for c in 0..64 {
                let a = speech_full[[0, t, c]];
                let b = speech_win_full[[t, c]];
                let d = (a - b).abs();
                if d > max_d { max_d = d; }
                sum_d += d as f64; n += 1;
                dot += (a as f64) * (b as f64);
                na  += (a as f64) * (a as f64);
                nb  += (b as f64) * (b as f64);
            }
        }
        let mean_d = sum_d / n as f64;
        let cos = dot / (na.sqrt() * nb.sqrt());
        println!("       speech_enc full vs windowed: max|Δ|={:.3e} mean|Δ|={:.3e} cos={:.6}",
                 max_d, mean_d, cos);
        let tmp_pose = PoseState {
            root_pos: fp.root_pos.clone(), root_rot: fp.root_rot.clone(),
            root_vel: fp.root_vel.clone(), root_vrt: fp.root_vrt.clone(),
            lpos: fp.lpos.clone(), ltxy: fp.ltxy.clone(),
            lvel: fp.lvel.clone(), lvrt: fp.lvrt.clone(),
        };
        let hidden_init = zeggs.init_hidden(&tmp_pose, &fp.gaze, &style_emb)?;
        dump_bin(d, "hidden_init", hidden_init.slice(s![.., 0, ..]));
    }

    let pose = PoseState {
        root_pos: fp.root_pos, root_rot: fp.root_rot,
        root_vel: fp.root_vel, root_vrt: fp.root_vrt,
        lpos: fp.lpos, ltxy: fp.ltxy, lvel: fp.lvel, lvrt: fp.lvrt,
    };
    let gaze = fp.gaze;

    println!("[5/6] streaming decode: pushing {n_frames} mel frames one-at-a-time");
    let mut stream = StreamingZeggs::new(zeggs, style_emb, pose, gaze)?;

    // Collect pose tape from the streaming API. This is exactly what a real-time
    // caller does: push one mel frame, poll for any ready pose frames, repeat.
    let mut v_root_pos = Vec::<[f32; 3]>::with_capacity(n_frames);
    let mut v_root_rot = Vec::<[f32; 4]>::with_capacity(n_frames);
    let mut v_lpos = Vec::<Vec<[f32; 3]>>::with_capacity(n_frames);
    let mut v_ltxy = Vec::<Vec<[[f32; 3]; 2]>>::with_capacity(n_frames);
    let snapshot = |p: &PoseState, nj: usize,
                    rp: &mut Vec<[f32;3]>, rr: &mut Vec<[f32;4]>,
                    lpv: &mut Vec<Vec<[f32;3]>>, ltv: &mut Vec<Vec<[[f32;3];2]>>| {
        rp.push([p.root_pos[[0,0]], p.root_pos[[0,1]], p.root_pos[[0,2]]]);
        rr.push([p.root_rot[[0,0]], p.root_rot[[0,1]], p.root_rot[[0,2]], p.root_rot[[0,3]]]);
        let mut lp = Vec::with_capacity(nj); let mut lt = Vec::with_capacity(nj);
        for j in 0..nj {
            lp.push([p.lpos[[0,j,0]], p.lpos[[0,j,1]], p.lpos[[0,j,2]]]);
            lt.push([
                [p.ltxy[[0,j,0,0]], p.ltxy[[0,j,0,1]], p.ltxy[[0,j,0,2]]],
                [p.ltxy[[0,j,1,0]], p.ltxy[[0,j,1,1]], p.ltxy[[0,j,1,2]]],
            ]);
        }
        lpv.push(lp); ltv.push(lt);
    };

    // Python's Decoder.forward seeds output frame 0 with the initial pose
    // verbatim (Z_root_pos, Z_root_rot, ..., Z_lvrt) and only runs the AR loop
    // for frames 1..T. The streaming decoder starts its cursor at 1 to match;
    // we emit the initial pose here as frame 0.
    snapshot(&stream.pose.clone(), nj, &mut v_root_pos, &mut v_root_rot, &mut v_lpos, &mut v_ltxy);

    let t0 = Instant::now();
    for t in 0..n_frames {
        let mut frame = [0.0_f32; 81];
        for d in 0..81 { frame[d] = audio_feats[[0, t, d]]; }
        stream.push_mel(frame);
        while let Some(p) = stream.poll()? {
            snapshot(&p, nj, &mut v_root_pos, &mut v_root_rot, &mut v_lpos, &mut v_ltxy);
        }
    }
    // Drain tail (replicate-padded lookahead).
    for p in stream.finish()? {
        snapshot(&p, nj, &mut v_root_pos, &mut v_root_rot, &mut v_lpos, &mut v_ltxy);
    }
    let elapsed = t0.elapsed();
    assert_eq!(v_root_pos.len(), n_frames, "streaming drained fewer frames than expected");
    println!("       done {n_frames} frames in {:.2?} ({:.1} us/frame, {:.1}x realtime @ 60Hz)",
        elapsed,
        elapsed.as_micros() as f64 / n_frames as f64,
        (1_000_000.0 / 60.0) / (elapsed.as_micros() as f64 / n_frames as f64),
    );

    if let Some(ref d) = dd {
        let t = v_root_pos.len();
        let mut rp = ndarray::Array2::<f32>::zeros((t, 3));
        let mut rr = ndarray::Array2::<f32>::zeros((t, 4));
        let mut lp = ndarray::Array3::<f32>::zeros((t, nj, 3));
        let mut lt = ndarray::Array4::<f32>::zeros((t, nj, 2, 3));
        for i in 0..t {
            for k in 0..3 { rp[[i, k]] = v_root_pos[i][k]; }
            for k in 0..4 { rr[[i, k]] = v_root_rot[i][k]; }
            for j in 0..nj {
                for k in 0..3 {
                    lp[[i, j, k]] = v_lpos[i][j][k];
                    lt[[i, j, 0, k]] = v_ltxy[i][j][0][k];
                    lt[[i, j, 1, k]] = v_ltxy[i][j][1][k];
                }
            }
        }
        dump_bin(d, "out_root_pos", rp.view());
        dump_bin(d, "out_root_rot", rr.view());
        dump_bin(d, "out_lpos", lp.view());
        dump_bin(d, "out_ltxy", lt.view());
    }

    // ---- ltxy → rotation matrix → quaternion; then undo root-relative transform,
    // emit absolute world pose to BVH.
    //
    // generate.py calls write_bvh(..., start_position=[0,0,0], start_rotation=[1,0,0,0]),
    // which first re-anchors the whole clip so frame 0's root is at the origin
    // facing +Z:
    //   offset_pos, offset_rot = root_pos[0], root_rot[0]
    //   root_pos = inv(offset_rot) * (root_pos - offset_pos)
    //   root_rot = inv(offset_rot) * root_rot
    // Without this the output lands at whatever world position Spine2's XZ
    // projection produced from the first_pose BVH — it accumulates root_vel
    // from there, which is the "drift in global space" you were seeing.
    let offset_pos = v_root_pos[0];
    let offset_rot = v_root_rot[0];
    let inv_offset_rot = crate::quat::quat_inv(offset_rot);
    for t in 0..v_root_pos.len() {
        let d = [
            v_root_pos[t][0] - offset_pos[0],
            v_root_pos[t][1] - offset_pos[1],
            v_root_pos[t][2] - offset_pos[2],
        ];
        v_root_pos[t] = quat_mul_vec(inv_offset_rot, d);
        v_root_rot[t] = quat_mul(inv_offset_rot, v_root_rot[t]);
    }

    println!("[6/6] writing BVH: {}", out_bvh.display());

    // Convert per-frame pose into (positions, rotations_deg) in BVH order.
    let mut positions: Vec<Vec<[f32; 3]>> = Vec::with_capacity(n_frames);
    let mut rotations_deg: Vec<Vec<[f32; 3]>> = Vec::with_capacity(n_frames);
    for t in 0..n_frames {
        let mut pos = vec![[0.0_f32; 3]; nj];
        let mut rot = vec![[0.0_f32; 3]; nj];
        // Joint 0: fold root_rot + root_pos back in.
        let root_rot = v_root_rot[t];
        let root_pos = v_root_pos[t];
        let lrot0_local = {
            let m = orthogonalize_from_xy(v_ltxy[t][0]);
            quat_from_xform(m)
        };
        let lrot0_world = quat_mul(root_rot, lrot0_local);
        let lpos0_local = v_lpos[t][0];
        let lpos0_world = {
            let r = quat_mul_vec(root_rot, lpos0_local);
            [r[0] + root_pos[0], r[1] + root_pos[1], r[2] + root_pos[2]]
        };
        pos[0] = lpos0_world;
        let e = quat_to_euler(lrot0_world, &first_anim.order);
        rot[0] = [e[0].to_degrees(), e[1].to_degrees(), e[2].to_degrees()];

        for j in 1..nj {
            pos[j] = v_lpos[t][j];
            let m = orthogonalize_from_xy(v_ltxy[t][j]);
            let q = quat_from_xform(m);
            let e = quat_to_euler(q, &first_anim.order);
            rot[j] = [e[0].to_degrees(), e[1].to_degrees(), e[2].to_degrees()];
        }
        positions.push(pos);
        rotations_deg.push(rot);
    }

    let out_anim = bvh::Anim {
        names: first_anim.names.clone(),
        parents: first_anim.parents.clone(),
        // Offsets from first-pose rest pose; decoder gives absolute joint positions
        // (all frames), so offsets are only used for the skeleton header.
        offsets: first_anim.offsets.clone(),
        order: first_anim.order.clone(),
        frametime: dt,
        positions,
        rotations: rotations_deg,
    };

    // Silence the ORT slice import warning.
    let _ = s![.., .., ..];

    bvh::save(out_bvh, &out_anim)?;
    println!("written {}", out_bvh.display());
    Ok(())
}
