//! Animation preprocessing — ports `ZEGGS/data_pipeline.py::preprocess_animation`.
//!
//! Output shapes match what the style encoder + cell state encoder expect:
//!   - root_pos/vel/vrt  : (T, 3)
//!   - root_rot          : (T, 4) (wxyz)
//!   - lpos/lvel/lvrt    : (T, J, 3)
//!   - ltxy              : (T, J, 2, 3)
//!   - gaze_pos          : (T, 3)
//!
//! Batched pose wrangling; kept flat (Vec<Vec<...>>) instead of ndarray so the
//! per-frame quaternion ops stay readable. `pack_*` helpers convert to ndarray
//! for ORT input.

use anyhow::{anyhow, bail, Result};
use ndarray::{Array2, Array3, Array4};

use crate::bvh::Anim;
use crate::quat::*;

pub struct ProcessedAnim {
    pub root_pos: Vec<[f32; 3]>,
    pub root_rot: Vec<[f32; 4]>,
    pub root_vel: Vec<[f32; 3]>,
    pub root_vrt: Vec<[f32; 3]>,
    pub lpos: Vec<Vec<[f32; 3]>>,   // [frame][joint]
    pub ltxy: Vec<Vec<[[f32; 3]; 2]>>, // [frame][joint][0=x,1=y]
    pub lvel: Vec<Vec<[f32; 3]>>,
    pub lvrt: Vec<Vec<[f32; 3]>>,
    pub gaze_pos: Vec<[f32; 3]>,
}

fn deg2rad(x: f32) -> f32 { x * std::f32::consts::PI / 180.0 }

fn unroll_joint(lrot: &mut [Vec<[f32; 4]>], j: usize) {
    for i in 1..lrot.len() {
        let prev = lrot[i - 1][j];
        let cur = lrot[i][j];
        let d = cur[0]*prev[0] + cur[1]*prev[1] + cur[2]*prev[2] + cur[3]*prev[3];
        if d < 0.0 {
            lrot[i][j] = [-cur[0], -cur[1], -cur[2], -cur[3]];
        }
    }
}

pub fn preprocess(anim: &Anim) -> Result<ProcessedAnim> {
    let nf = anim.nframes();
    let nj = anim.njoints();
    let dt = anim.frametime;
    if nf < 4 { bail!("BVH needs ≥4 frames, got {nf}"); }

    // ---- lrot: Euler (deg) -> quat, unrolled per joint ----
    let mut lrot: Vec<Vec<[f32; 4]>> = vec![vec![[1.0, 0.0, 0.0, 0.0]; nj]; nf];
    for f in 0..nf {
        for j in 0..nj {
            let r = anim.rotations[f][j];
            let e = [deg2rad(r[0]), deg2rad(r[1]), deg2rad(r[2])];
            lrot[f][j] = quat_from_euler(e, &anim.order);
        }
    }
    for j in 0..nj { unroll_joint(&mut lrot, j); }

    // ---- lpos from BVH positions ----
    let mut lpos: Vec<Vec<[f32; 3]>> = (0..nf).map(|f| anim.positions[f].clone()).collect();

    // ---- FK: get global rot + pos (needed for root anchor, gaze) ----
    let idx_spine2 = anim.names.iter().position(|n| n == "Spine2").ok_or_else(|| anyhow!("no Spine2"))?;
    let idx_hips = anim.names.iter().position(|n| n == "Hips").ok_or_else(|| anyhow!("no Hips"))?;
    let idx_head = anim.names.iter().position(|n| n == "Head").ok_or_else(|| anyhow!("no Head"))?;

    let mut grot: Vec<Vec<[f32; 4]>> = vec![vec![[1.0,0.0,0.0,0.0]; nj]; nf];
    let mut gpos: Vec<Vec<[f32; 3]>> = vec![vec![[0.0; 3]; nj]; nf];
    for f in 0..nf {
        grot[f][0] = lrot[f][0];
        gpos[f][0] = lpos[f][0];
        for i in 1..nj {
            let p = anim.parents[i] as usize;
            let gr_p = grot[f][p];
            let gp_p = gpos[f][p];
            let rotated = quat_mul_vec(gr_p, lpos[f][i]);
            gpos[f][i] = [gp_p[0]+rotated[0], gp_p[1]+rotated[1], gp_p[2]+rotated[2]];
            grot[f][i] = quat_mul(gr_p, lrot[f][i]);
        }
    }

    // ---- root_pos = (Spine2 world pos) * [1,0,1] ----
    let mut root_pos: Vec<[f32; 3]> = (0..nf).map(|f| {
        let p = gpos[f][idx_spine2]; [p[0], 0.0, p[2]]
    }).collect();

    // ---- root_fwd = (Hips rot) @ [0,0,1], zero-y, normalize ----
    let mut root_fwd: Vec<[f32; 3]> = (0..nf).map(|f| {
        let mut v = quat_mul_vec(grot[f][idx_hips], [0.0, 0.0, 1.0]);
        v[1] = 0.0;
        let n = (v[0]*v[0] + v[2]*v[2]).sqrt().max(1e-20);
        [v[0]/n, 0.0, v[2]/n]
    }).collect();

    // ---- root_rot = normalize(between([0,0,1], root_fwd)) per frame ----
    let mut root_rot: Vec<[f32; 4]> = (0..nf).map(|f| quat_normalize(quat_between([0.0,0.0,1.0], root_fwd[f]))).collect();

    // ---- gaze_lookat via Head joint, gaze_pos = median of (root_pos + 100*lookat) ----
    let gaze_lookat: Vec<[f32; 3]> = (0..nf).map(|f| {
        let mut v = quat_mul_vec(grot[f][idx_head], [0.0, 0.0, 1.0]);
        v[1] = 0.0;
        let n = (v[0]*v[0] + v[2]*v[2]).sqrt().max(1e-20);
        [v[0]/n, 0.0, v[2]/n]
    }).collect();
    let gaze_pos_all: Vec<[f32; 3]> = (0..nf).map(|f| {
        [root_pos[f][0] + 100.0*gaze_lookat[f][0],
         root_pos[f][1] + 100.0*gaze_lookat[f][1],
         root_pos[f][2] + 100.0*gaze_lookat[f][2]]
    }).collect();
    let median = |axis: usize| -> f32 {
        let mut v: Vec<f32> = gaze_pos_all.iter().map(|p| p[axis]).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len()/2]
    };
    let gaze = [median(0), median(1), median(2)];
    let gaze_pos: Vec<[f32; 3]> = vec![gaze; nf];

    // ---- Make root-relative: lrot[:,0] = mul(inv(root_rot), lrot[:,0])
    //                          lpos[:,0] = mul_vec(inv(root_rot), lpos[:,0] - root_pos)
    for f in 0..nf {
        let inv_rr = quat_inv(root_rot[f]);
        lrot[f][0] = quat_mul(inv_rr, lrot[f][0]);
        let off = [lpos[f][0][0]-root_pos[f][0], lpos[f][0][1]-root_pos[f][1], lpos[f][0][2]-root_pos[f][2]];
        lpos[f][0] = quat_mul_vec(inv_rr, off);
    }

    // ---- Local velocities ----
    let mut lvel: Vec<Vec<[f32; 3]>> = vec![vec![[0.0; 3]; nj]; nf];
    for f in 1..nf {
        for j in 0..nj {
            lvel[f][j] = [
                (lpos[f][j][0] - lpos[f-1][j][0]) / dt,
                (lpos[f][j][1] - lpos[f-1][j][1]) / dt,
                (lpos[f][j][2] - lpos[f-1][j][2]) / dt,
            ];
        }
    }
    // Frame 0: extrapolate as v[1] - (v[3] - v[2])
    for j in 0..nj {
        lvel[0][j] = [
            lvel[1][j][0] - (lvel[3][j][0] - lvel[2][j][0]),
            lvel[1][j][1] - (lvel[3][j][1] - lvel[2][j][1]),
            lvel[1][j][2] - (lvel[3][j][2] - lvel[2][j][2]),
        ];
    }

    let mut lvrt: Vec<Vec<[f32; 3]>> = vec![vec![[0.0; 3]; nj]; nf];
    for f in 1..nf {
        for j in 0..nj {
            let q = quat_abs(quat_mul(lrot[f][j], quat_inv(lrot[f-1][j])));
            let h = quat_to_helical(q);
            lvrt[f][j] = [h[0]/dt, h[1]/dt, h[2]/dt];
        }
    }
    for j in 0..nj {
        lvrt[0][j] = [
            lvrt[1][j][0] - (lvrt[3][j][0] - lvrt[2][j][0]),
            lvrt[1][j][1] - (lvrt[3][j][1] - lvrt[2][j][1]),
            lvrt[1][j][2] - (lvrt[3][j][2] - lvrt[2][j][2]),
        ];
    }

    // ---- Root velocities (angular + linear), both in previous-frame root space ----
    let mut root_vrt: Vec<[f32; 3]> = vec![[0.0; 3]; nf];
    for f in 1..nf {
        let q = quat_abs(quat_mul(root_rot[f], quat_inv(root_rot[f-1])));
        let h = quat_to_helical(q);
        root_vrt[f] = [h[0]/dt, h[1]/dt, h[2]/dt];
    }
    root_vrt[0] = [
        root_vrt[1][0] - (root_vrt[3][0] - root_vrt[2][0]),
        root_vrt[1][1] - (root_vrt[3][1] - root_vrt[2][1]),
        root_vrt[1][2] - (root_vrt[3][2] - root_vrt[2][2]),
    ];
    // Transform: for f in 1..nf, root_vrt[f] = mul_vec(inv(root_rot[f-1]), root_vrt[f])
    //            for f == 0,    root_vrt[0] = mul_vec(inv(root_rot[0]), root_vrt[0])
    // numpy does this in-place after assignment, so frame 0 uses untransformed root_vrt[0].
    // Match exactly:
    let mut root_vrt2 = vec![[0.0_f32; 3]; nf];
    for f in 1..nf { root_vrt2[f] = quat_mul_vec(quat_inv(root_rot[f-1]), root_vrt[f]); }
    root_vrt2[0] = quat_mul_vec(quat_inv(root_rot[0]), root_vrt[0]);
    let root_vrt = root_vrt2;

    let mut root_vel: Vec<[f32; 3]> = vec![[0.0; 3]; nf];
    for f in 1..nf {
        root_vel[f] = [
            (root_pos[f][0] - root_pos[f-1][0]) / dt,
            (root_pos[f][1] - root_pos[f-1][1]) / dt,
            (root_pos[f][2] - root_pos[f-1][2]) / dt,
        ];
    }
    root_vel[0] = [
        root_vel[1][0] - (root_vel[3][0] - root_vel[2][0]),
        root_vel[1][1] - (root_vel[3][1] - root_vel[2][1]),
        root_vel[1][2] - (root_vel[3][2] - root_vel[2][2]),
    ];
    let mut root_vel2 = vec![[0.0_f32; 3]; nf];
    for f in 1..nf { root_vel2[f] = quat_mul_vec(quat_inv(root_rot[f-1]), root_vel[f]); }
    root_vel2[0] = quat_mul_vec(quat_inv(root_rot[0]), root_vel[0]);
    let root_vel = root_vel2;

    // ---- ltxy = [mul_vec(lrot, [1,0,0]), mul_vec(lrot, [0,1,0])] per joint ----
    let ltxy: Vec<Vec<[[f32; 3]; 2]>> = (0..nf).map(|f| {
        (0..nj).map(|j| {
            let x = quat_mul_vec(lrot[f][j], [1.0, 0.0, 0.0]);
            let y = quat_mul_vec(lrot[f][j], [0.0, 1.0, 0.0]);
            [x, y]
        }).collect()
    }).collect();

    // Silence unused warnings for intermediates retained for clarity
    let _ = root_pos.as_mut_ptr();

    Ok(ProcessedAnim { root_pos, root_rot, root_vel, root_vrt, lpos, ltxy, lvel, lvrt, gaze_pos })
}

// ---- Packing helpers: ProcessedAnim → ndarray views for ORT input ----

/// Style example feature vector per frame: 1134 dims (for J=75).
/// Matches `generate.py` layout:
///   [root_vel(3), root_vrt(3), lpos(J*3), ltxy(J*6), lvel(J*3), lvrt(J*3), zeros(3)]
pub fn pack_style_example(p: &ProcessedAnim) -> Array3<f32> {
    let nf = p.root_vel.len();
    let nj = p.lpos[0].len();
    let dim = 3 + 3 + nj*3 + nj*6 + nj*3 + nj*3 + 3;
    let mut a = Array3::<f32>::zeros((1, nf, dim));
    for f in 0..nf {
        let row = a.slice_mut(ndarray::s![0, f, ..]);
        let mut row = row;
        let mut o = 0;
        for v in &p.root_vel[f] { row[o] = *v; o += 1; }
        for v in &p.root_vrt[f] { row[o] = *v; o += 1; }
        for j in 0..nj { for v in &p.lpos[f][j] { row[o] = *v; o += 1; } }
        for j in 0..nj { for ax in 0..2 { for v in &p.ltxy[f][j][ax] { row[o] = *v; o += 1; } } }
        for j in 0..nj { for v in &p.lvel[f][j] { row[o] = *v; o += 1; } }
        for j in 0..nj { for v in &p.lvrt[f][j] { row[o] = *v; o += 1; } }
        // trailing zeros (3)
        o += 3;
        debug_assert_eq!(o, dim);
    }
    a
}

/// Extract the first frame as a `PoseState`-shaped tuple.
pub fn first_pose(p: &ProcessedAnim) -> FirstPose {
    let nj = p.lpos[0].len();
    let mut root_pos = Array2::<f32>::zeros((1, 3));
    let mut root_rot = Array2::<f32>::zeros((1, 4));
    let mut root_vel = Array2::<f32>::zeros((1, 3));
    let mut root_vrt = Array2::<f32>::zeros((1, 3));
    let mut lpos = Array3::<f32>::zeros((1, nj, 3));
    let mut ltxy = Array4::<f32>::zeros((1, nj, 2, 3));
    let mut lvel = Array3::<f32>::zeros((1, nj, 3));
    let mut lvrt = Array3::<f32>::zeros((1, nj, 3));
    for k in 0..3 { root_pos[[0, k]] = p.root_pos[0][k]; }
    for k in 0..4 { root_rot[[0, k]] = p.root_rot[0][k]; }
    for k in 0..3 { root_vel[[0, k]] = p.root_vel[0][k]; }
    for k in 0..3 { root_vrt[[0, k]] = p.root_vrt[0][k]; }
    for j in 0..nj {
        for k in 0..3 {
            lpos[[0, j, k]] = p.lpos[0][j][k];
            lvel[[0, j, k]] = p.lvel[0][j][k];
            lvrt[[0, j, k]] = p.lvrt[0][j][k];
            ltxy[[0, j, 0, k]] = p.ltxy[0][j][0][k];
            ltxy[[0, j, 1, k]] = p.ltxy[0][j][1][k];
        }
    }
    let mut gaze = Array2::<f32>::zeros((1, 3));
    for k in 0..3 { gaze[[0, k]] = p.gaze_pos[0][k]; }
    FirstPose { root_pos, root_rot, root_vel, root_vrt, lpos, ltxy, lvel, lvrt, gaze }
}

pub struct FirstPose {
    pub root_pos: Array2<f32>,
    pub root_rot: Array2<f32>,
    pub root_vel: Array2<f32>,
    pub root_vrt: Array2<f32>,
    pub lpos: Array3<f32>,
    pub ltxy: Array4<f32>,
    pub lvel: Array3<f32>,
    pub lvrt: Array3<f32>,
    pub gaze: Array2<f32>,
}
