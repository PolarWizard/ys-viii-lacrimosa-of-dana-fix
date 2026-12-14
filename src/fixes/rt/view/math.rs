//! The 4x4 row-major matrix helpers of the traced scene, and the tests of
//! an instance's bounds against the view.

use ash::vk;

use super::capture::Draw;

/// `a * b` for 4x4 row-major matrices.
pub(super) fn multiply(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    std::array::from_fn(|i| (0..4).map(|k| a[i / 4 * 4 + k] * b[k * 4 + i % 4]).sum())
}

/// The inverse of a 4x4 row-major matrix, by Gauss-Jordan elimination.
pub(super) fn invert(m: &[f64; 16]) -> Option<[f64; 16]> {
    let mut a = *m;
    let mut inverse: [f64; 16] = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    for col in 0..4 {
        let pivot = (col..4).max_by(|&x, &y| a[x * 4 + col].abs().total_cmp(&a[y * 4 + col].abs()))?;
        if a[pivot * 4 + col].abs() < 1e-12 {
            return None;
        }
        for k in 0..4 {
            a.swap(col * 4 + k, pivot * 4 + k);
            inverse.swap(col * 4 + k, pivot * 4 + k);
        }
        let scale = 1.0 / a[col * 4 + col];
        for k in 0..4 {
            a[col * 4 + k] *= scale;
            inverse[col * 4 + k] *= scale;
        }
        for row in (0..4).filter(|&row| row != col) {
            let f = a[row * 4 + col];
            for k in 0..4 {
                a[row * 4 + k] -= f * a[col * 4 + k];
                inverse[row * 4 + k] -= f * inverse[col * 4 + k];
            }
        }
    }
    Some(inverse)
}

/// Whether a box, its least and greatest corners in model space, lies wholly
/// outside the view frustum of `to_clip`, the row-vector matrix from model
/// space to D3D clip space: all its corners beyond one of the six planes.
///
/// # How it was found
///
/// In the Castaway Village rest cave the rock round the exit arch carried
/// black straight-edged wedges that the debug key for the occlusion removed
/// and the harness's switch that leaves the undrawn instances out removed
/// too (237 of 1169 instances there). The cave is a node group of the
/// village's own map: the entry script hides the outdoor group and shows the
/// cave's, with no map change and no camera jump, so the outdoor terrain
/// stayed in the scene, crossing the cave's walls. Those pieces are large and
/// lay across the view's edge, never wholly inside it.
///
/// # Why it works
///
/// The game's frustum test is the looser one, so a mesh it culls for the
/// view is always outside here and stays. `Node_CullCallback` (0x1401c1100,
/// `ys8.exe+0x1c1100`) rejects a node whose bounding sphere lies wholly
/// beyond one of six planes: the near plane at half the camera's near
/// distance, the far plane at 1.1 times its far distance, and the four side
/// planes (`Camera_SelectActive` 0x140208e20 sets them). The sphere is
/// centred on the box of the node's vertices with half the box's diagonal as
/// its radius (`Node_ComputeBoundsFromPacks` 0x140391e80), times the node
/// matrix's largest scale (`Node_Draw` 0x14037d060), so it holds the box of
/// each of the node's meshes. The test has no term for distance or level of
/// detail. A mesh whose box is not wholly outside and that the frame did not
/// draw is therefore one the game hides or has freed: by a script's node
/// group, by the callback's visibility boxes, or by `Node_Draw`'s group
/// fade (the node's +0x10e at 0). The callback's cover clipping
/// (`Map_IsMeshBGClipped` 0x1402a3bb0) hides none of the map's meshes: the
/// callback calls it only while bit 0x100 of the scene's flag word
/// (GameMain+0x1dd50) is set, and `Game_Draw3DPass` sets that bit
/// (0x14028e91c) only round the backdrop's `Map_DrawModels(GameMain, 1)`,
/// clearing it after (0x14028e960). A box outside the frustum past a corner,
/// beyond no single plane, reads as in view and is dropped until the game
/// draws it again; the game's sphere test reads such a node as in view
/// too, and draws it.
pub(super) fn outside(bounds: &[f32; 6], to_clip: &[f64; 16]) -> bool {
    let corners: [[f64; 4]; 8] = std::array::from_fn(|corner| {
        let p: [f64; 3] = std::array::from_fn(|axis| f64::from(bounds[axis + 3 * (corner >> axis & 1)]));
        std::array::from_fn(|j| p[0] * to_clip[j] + p[1] * to_clip[4 + j] + p[2] * to_clip[8 + j] + to_clip[12 + j])
    });
    let planes: [fn(&[f64; 4]) -> bool; 6] =
        [|c| c[0] < -c[3], |c| c[0] > c[3], |c| c[1] < -c[3], |c| c[1] > c[3], |c| c[2] < 0.0, |c| c[2] > c[3]];
    planes.iter().any(|beyond| corners.iter().all(beyond))
}

/// Whether a mesh placed by `world`, with model-space `bounds`, has its origin
/// within half the box's world-space diagonal of `at`: a pose that close to
/// one the game drew this frame and not the frame before is the same object
/// moved there.
pub(super) fn near(bounds: &[f32; 6], world: &[f64; 16], at: &[f64; 3]) -> bool {
    let diagonal: [f64; 3] = std::array::from_fn(|j| (0..3).map(|i| f64::from(bounds[i + 3] - bounds[i]) * world[4 * i + j]).sum());
    let distance: f64 = (0..3).map(|i| (world[12 + i] - at[i]).powi(2)).sum();
    distance < diagonal.iter().map(|d| d * d).sum::<f64>() / 4.0
}

/// Whether `world` scales its mesh to nothing: by under a millionth along
/// each axis, going by its determinant.
///
/// # How it was found
///
/// With the camera still, the harness's count of instances kept undrawn rose
/// by some 150 at a time, to over a thousand in a minute, all of one mesh:
/// 192 triangles, 2.5 m long and a hand wide, drawn every frame at the hand
/// of a party member standing across the screen's edge, with the axes of its
/// world matrix 9.5e-13 long. The game hides it by scaling it to 1e-12.
///
/// # Why it works
///
/// A mesh that small has no surface a ray could hit. Kept, it also has no
/// size by which [`near`] could tell an earlier pose of it as the same
/// object moved, so while its point lay outside the view every frame's pose
/// would stay in the scene.
pub(super) fn vanishing(world: &[f32]) -> bool {
    volume(world).abs() < 1e-18
}

/// The determinant of a 4x4 row-major matrix's upper 3x3: how it scales a
/// volume, negative where it mirrors.
fn volume(m: &[f32]) -> f32 {
    m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8])
}

/// The game's row-vector matrix `t` (translation in row 3) as a Vulkan
/// instance transform, which acts on column vectors: the transpose without
/// its last row.
pub(super) fn instance_transform(t: &[f32; 16]) -> vk::TransformMatrixKHR {
    vk::TransformMatrixKHR { matrix: [t[0], t[4], t[8], t[12], t[1], t[5], t[9], t[13], t[2], t[6], t[10], t[14]] }
}

/// Whether an instance placed by `t`, from model to view space, needs its
/// triangles' facing flipped for a ray to cull the faces the game's
/// rasterizer culls: when `t` mirrors, unless the draw takes
/// counter-clockwise triangles as front faces.
pub(super) fn flips_facing(t: &[f32; 16], front_ccw: bool) -> bool {
    (volume(t) < 0.0) != front_ccw
}

/// The view matrix most of the frame's draws were recorded with, the grass
/// shaders' aside, many of which the late passes draw, unless there are no
/// others.
pub(super) fn shared_view(draws: &[Draw]) -> Option<[f32; 16]> {
    let most = |foliage: bool| {
        // A frame's draws share two or three views: a list, compared by bits.
        let mut counts: Vec<([u32; 16], usize)> = Vec::new();
        for draw in draws.iter().filter(|d| d.foliage == foliage) {
            let bits: [u32; 16] = std::array::from_fn(|i| draw.matrices[16 + i].to_bits());
            match counts.iter_mut().find(|(view, _)| *view == bits) {
                Some((_, n)) => *n += 1,
                None => counts.push((bits, 1)),
            }
        }
        counts.into_iter().max_by_key(|(_, n)| *n).map(|(bits, _)| bits.map(f32::from_bits))
    };
    most(false).or_else(|| most(true))
}

/// The matrix taking a point's clip position (NDC and depth) in this frame to
/// its clip position in the previous one, from both frames' view and
/// projection matrices. It is worked out in f64, as the world's points are
/// far from its origin.
pub(super) fn reprojection(view: &[f32; 16], projection: &[f32; 16], old_view: &[f32; 16], old_projection: &[f32; 16]) -> Option<[f32; 16]> {
    let wide = |m: &[f32; 16]| m.map(f64::from);
    let back = multiply(&invert(&wide(projection))?, &invert(&wide(view))?);
    Some(multiply(&multiply(&back, &wide(old_view)), &wide(old_projection)).map(|x| x as f32))
}

#[cfg(test)]
mod tests {
    use super::{invert, multiply, near, outside, vanishing};

    #[test]
    fn mesh_scaled_to_nothing() {
        let scaled = |s: f32| [s, 0., 0., 0., 0., 0., s, 0., 0., -s, 0., 0., 100., -1370., 11., 1.];
        assert!(vanishing(&scaled(1e-12)));
        assert!(vanishing(&scaled(0.0)));
        // A model in millimetres, drawn in meters.
        assert!(!vanishing(&scaled(0.001)));
        assert!(!vanishing(&scaled(1.0)));
    }

    #[test]
    fn pose_near_drawn_pose() {
        // A 2 m box, scaled by 3 and placed at x = 10: half its diagonal is 3 * sqrt(3).
        let bounds = [-1., -1., -1., 1., 1., 1.];
        let world = [3., 0., 0., 0., 0., 3., 0., 0., 0., 0., 3., 0., 10., 0., 0., 1.];
        assert!(near(&bounds, &world, &[10., 0., 0.]));
        assert!(near(&bounds, &world, &[15., 0., 0.]));
        assert!(!near(&bounds, &world, &[16., 0., 0.]));
    }

    #[test]
    fn box_outside_frustum() {
        // Row-vector projection: x and y over z, D3D depth from near 1 to far 100.
        let (near, far) = (1.0, 100.0);
        let q = far / (far - near);
        let projection = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., q, 1., 0., 0., -q * near, 0.];
        // In view, straddling the right edge, straddling the far plane.
        assert!(!outside(&[-1., -1., 5., 1., 1., 6.], &projection));
        assert!(!outside(&[4., -1., 5., 6., 1., 6.], &projection));
        assert!(!outside(&[-1., -1., 50., 1., 1., 150.], &projection));
        // Behind the eye, right of the view, past the far plane.
        assert!(outside(&[-1., -1., -6., 1., 1., -5.], &projection));
        assert!(outside(&[7., -1., 5., 9., 1., 6.], &projection));
        assert!(outside(&[-1., -1., 120., 1., 1., 150.], &projection));
    }

    #[test]
    fn world_then_view() {
        // Row-vector: translate by (1, 2, 3), then rotate 90 degrees about z and translate by (10, 0, 0).
        let world = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 1., 2., 3., 1.];
        let view = [0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 1., 0., 10., 0., 0., 1.];
        let m = multiply(&world, &view);
        // The origin goes to (1, 2, 3), then to (-2 + 10, 1, 3).
        assert_eq!(&m[12..], &[8., 1., 3., 1.]);
        assert_eq!(&m[..12], &view[..12]);
    }

    #[test]
    fn inverse_undoes() {
        let m = [2., 0., 0., 0., 0., 0., 3., 0., 0., 1., 0., 0., 5., 6., 7., 1.];
        let product = multiply(&m, &invert(&m).unwrap());
        for (i, x) in product.iter().enumerate() {
            assert!((x - if i % 5 == 0 { 1.0 } else { 0.0 }).abs() < 1e-12, "{product:?}");
        }
        assert!(invert(&[0.0; 16]).is_none());
    }
}
