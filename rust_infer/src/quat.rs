//! Quaternion + simple xform ops. Convention matches `ZEGGS/anim/quat.py`:
//! quaternion is (w, x, y, z), applied as q*v*q^-1. All ops operate on Vec3/Vec4
//! represented as plain `[f32; N]` — ndarray-friendly batching is done at the
//! call sites in `anim.rs`.

#[inline] pub fn quat_mul(x: [f32; 4], y: [f32; 4]) -> [f32; 4] {
    let (x0, x1, x2, x3) = (x[0], x[1], x[2], x[3]);
    let (y0, y1, y2, y3) = (y[0], y[1], y[2], y[3]);
    [
        y0 * x0 - y1 * x1 - y2 * x2 - y3 * x3,
        y0 * x1 + y1 * x0 - y2 * x3 + y3 * x2,
        y0 * x2 + y1 * x3 + y2 * x0 - y3 * x1,
        y0 * x3 - y1 * x2 + y2 * x1 + y3 * x0,
    ]
}

#[inline] fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline] pub fn quat_mul_vec(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let qv = [q[1], q[2], q[3]];
    let t = cross(qv, v);
    let t = [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]];
    let c = cross(qv, t);
    [v[0] + q[0] * t[0] + c[0], v[1] + q[0] * t[1] + c[1], v[2] + q[0] * t[2] + c[2]]
}

#[inline] pub fn quat_inv(q: [f32; 4]) -> [f32; 4] { [q[0], -q[1], -q[2], -q[3]] }

#[inline] pub fn quat_abs(q: [f32; 4]) -> [f32; 4] {
    if q[0] >= 0.0 { q } else { [-q[0], -q[1], -q[2], -q[3]] }
}

#[inline] pub fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let n = (q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]).sqrt().max(1e-20);
    [q[0]/n, q[1]/n, q[2]/n, q[3]/n]
}

/// Log map: quaternion → half-angle-scaled axis (vec3).
pub fn quat_log(q: [f32; 4]) -> [f32; 3] {
    let v = [q[1], q[2], q[3]];
    let length = (v[0]*v[0] + v[1]*v[1] + v[2]*v[2]).sqrt();
    if length < 1e-5 {
        [v[0], v[1], v[2]]
    } else {
        let half = length.atan2(q[0]) / length;
        [half*v[0], half*v[1], half*v[2]]
    }
}

pub fn quat_to_helical(q: [f32; 4]) -> [f32; 3] {
    let l = quat_log(q); [2.0*l[0], 2.0*l[1], 2.0*l[2]]
}

/// Rotation that takes unit-vector x to unit-vector y (numpy: quat.between).
pub fn quat_between(x: [f32; 3], y: [f32; 3]) -> [f32; 4] {
    let xm = (x[0]*x[0] + x[1]*x[1] + x[2]*x[2]).sqrt();
    let ym = (y[0]*y[0] + y[1]*y[1] + y[2]*y[2]).sqrt();
    let dot = x[0]*y[0] + x[1]*y[1] + x[2]*y[2];
    let c = cross(x, y);
    [xm*ym + dot, c[0], c[1], c[2]]
}

/// Quaternion from axis-angle (angle in radians).
pub fn quat_from_angle_axis(angle: f32, axis: [f32; 3]) -> [f32; 4] {
    let c = (angle * 0.5).cos();
    let s = (angle * 0.5).sin();
    [c, s*axis[0], s*axis[1], s*axis[2]]
}

/// Build a quaternion from Euler angles (radians). Order is char triple like
/// "zyx" — matches `quat.from_euler`.
pub fn quat_from_euler(e: [f32; 3], order: &str) -> [f32; 4] {
    let ax = |c: char| -> [f32; 3] { match c { 'x' => [1.0,0.0,0.0], 'y' => [0.0,1.0,0.0], 'z' => [0.0,0.0,1.0], _ => panic!("bad order") } };
    let b = order.as_bytes();
    let q0 = quat_from_angle_axis(e[0], ax(b[0] as char));
    let q1 = quat_from_angle_axis(e[1], ax(b[1] as char));
    let q2 = quat_from_angle_axis(e[2], ax(b[2] as char));
    quat_mul(q0, quat_mul(q1, q2))
}

/// Quaternion → Euler angles (radians) in `order` (currently only "zyx").
pub fn quat_to_euler(q: [f32; 4], order: &str) -> [f32; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    match order {
        "zyx" => [
            (2.0*(w*z + x*y)).atan2(1.0 - 2.0*(y*y + z*z)),
            (2.0*(w*y - z*x)).clamp(-1.0, 1.0).asin(),
            (2.0*(w*x + y*z)).atan2(1.0 - 2.0*(x*x + y*y)),
        ],
        _ => unimplemented!("quat_to_euler order={order}"),
    }
}

/// From a 3x3 rotation matrix (row-major [[r00 r01 r02],[r10 r11 r12],[r20 r21 r22]])
/// to a quaternion. Ports `quat.from_xform` branch-by-branch.
pub fn quat_from_xform(m: [[f32; 3]; 3]) -> [f32; 4] {
    let (m00, m01, m02) = (m[0][0], m[0][1], m[0][2]);
    let (m10, m11, m12) = (m[1][0], m[1][1], m[1][2]);
    let (m20, m21, m22) = (m[2][0], m[2][1], m[2][2]);
    let t = m00 + m11 + m22;
    let eps = 1e-10_f32;
    if t > 0.0 {
        let s = 0.5 / (t + 1.0).max(eps).sqrt();
        [0.25 / s, s*(m21 - m12), s*(m02 - m20), s*(m10 - m01)]
    } else if m00 > m11 && m00 > m22 {
        let s0 = 2.0 * (1.0 + m00 - m11 - m22).max(eps).sqrt();
        [(m21 - m12)/s0, s0*0.25, (m01 + m10)/s0, (m02 + m20)/s0]
    } else if m11 > m22 {
        let s1 = 2.0 * (1.0 + m11 - m00 - m22).max(eps).sqrt();
        [(m02 - m20)/s1, (m01 + m10)/s1, s1*0.25, (m12 + m21)/s1]
    } else {
        let s2 = 2.0 * (1.0 + m22 - m00 - m11).max(eps).sqrt();
        [(m10 - m01)/s2, (m02 + m20)/s2, (m12 + m21)/s2, s2*0.25]
    }
}

/// Orthogonalize from a 2-axis (x, y) basis encoded as `[[x], [y]]` → 3x3 matrix.
/// Mirror of `xform_orthogonalize_from_xy`.
pub fn orthogonalize_from_xy(xy: [[f32; 3]; 2]) -> [[f32; 3]; 3] {
    let x = xy[0];
    let z = cross(x, xy[1]);
    let y = cross(z, x);
    let n = |v: [f32; 3]| -> [f32; 3] {
        let m = (v[0]*v[0] + v[1]*v[1] + v[2]*v[2]).sqrt().max(1e-10);
        [v[0]/m, v[1]/m, v[2]/m]
    };
    let (x, y, z) = (n(x), n(y), n(z));
    // numpy version stacks rows then transposes, i.e. columns are x, y, z.
    [
        [x[0], y[0], z[0]],
        [x[1], y[1], z[1]],
        [x[2], y[2], z[2]],
    ]
}

/// Unroll a sequence of quaternions in place so neighbours are on the same hemisphere.
pub fn unroll(qs: &mut [[f32; 4]]) {
    for i in 1..qs.len() {
        let d0 = qs[i][0]*qs[i-1][0] + qs[i][1]*qs[i-1][1] + qs[i][2]*qs[i-1][2] + qs[i][3]*qs[i-1][3];
        if d0 < -d0 { qs[i] = [-qs[i][0], -qs[i][1], -qs[i][2], -qs[i][3]]; }
    }
}
