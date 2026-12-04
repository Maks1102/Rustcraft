//! Voxel raycasting — **DDA** (Amanatides & Woo) grid traversal. Pure, testable.
//!
//! Walk a ray cell-by-cell through the voxel grid; stop at the first `is_solid` cell within
//! `max_dist`. `RayHit` reports the hit cell, the cell *before* it (`prev_pos`, where to place
//! a block), the face `normal`, and `distance` along the ray.

use glam::{IVec3, Vec3};

use crate::world::BlockPos;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayHit {
    /// Cell containing the targeted (solid) block.
    pub block_pos: BlockPos,
    /// Cell you came from before entering `block_pos`. `block_pos + normal == prev_pos`.
    /// Use this to place a block adjacent. (Equals `block_pos` if the ray started inside.)
    pub prev_pos: BlockPos,
    /// Unit normal of the face that was hit (the axis stepped into the cell).
    pub normal: IVec3,
    /// Distance from `origin` to `block_pos` along the ray.
    pub distance: f32,
}

/// Cast `dir` (normalized internally) from `origin`, up to `max_dist`. `is_solid` queries
/// world voxels. `None` if nothing solid is hit.
pub fn raycast(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    is_solid: impl Fn(BlockPos) -> bool,
) -> Option<RayHit> {
    let dir = dir.normalize_or_zero();
    if dir == Vec3::ZERO || max_dist <= 0.0 {
        return None;
    }

    let mut cell = BlockPos::new(
        origin.x.floor() as i32,
        origin.y.floor() as i32,
        origin.z.floor() as i32,
    );

    // If we start inside a solid cell, hit it immediately.
    if is_solid(cell) {
        return Some(RayHit {
            block_pos: cell,
            prev_pos: cell,
            normal: IVec3::ZERO,
            distance: 0.0,
        });
    }

    let step = IVec3::new(sign(dir.x), sign(dir.y), sign(dir.z));

    // distance along the ray to the next grid boundary on each axis
    let mut t_max = Vec3::new(
        boundary_t(origin.x, dir.x, cell.x, step.x),
        boundary_t(origin.y, dir.y, cell.y, step.y),
        boundary_t(origin.z, dir.z, cell.z, step.z),
    );
    // distance along the ray to cross one cell on each axis
    let t_delta = Vec3::new(
        if dir.x != 0.0 {
            dir.x.abs().recip()
        } else {
            f32::INFINITY
        },
        if dir.y != 0.0 {
            dir.y.abs().recip()
        } else {
            f32::INFINITY
        },
        if dir.z != 0.0 {
            dir.z.abs().recip()
        } else {
            f32::INFINITY
        },
    );

    let mut prev;

    loop {
        // choose the axis whose next boundary is nearest
        let (axis, t) = if t_max.x <= t_max.y && t_max.x <= t_max.z {
            (0, t_max.x)
        } else if t_max.y <= t_max.z {
            (1, t_max.y)
        } else {
            (2, t_max.z)
        };

        if t > max_dist {
            return None;
        }

        prev = cell;
        match axis {
            0 => {
                cell.x += step.x;
                t_max.x += t_delta.x;
            }
            1 => {
                cell.y += step.y;
                t_max.y += t_delta.y;
            }
            _ => {
                cell.z += step.z;
                t_max.z += t_delta.z;
            }
        }

        if is_solid(cell) {
            let mut normal = IVec3::ZERO;
            normal[axis] = -step[axis];
            return Some(RayHit {
                block_pos: cell,
                prev_pos: prev,
                normal,
                distance: t,
            });
        }
    }
}

fn sign(v: f32) -> i32 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

/// `t` to reach the next integer boundary on an axis.
fn boundary_t(origin: f32, dir: f32, cell: i32, step: i32) -> f32 {
    if dir == 0.0 {
        return f32::INFINITY;
    }
    let next = if step > 0 { cell + 1 } else { cell };
    (next as f32 - origin) / dir
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is(p: BlockPos) -> bool {
        // single solid block at (5,0,0)
        p == BlockPos::new(5, 0, 0)
    }

    #[test]
    fn zero_direction_is_none() {
        assert!(raycast(Vec3::ZERO, Vec3::ZERO, 10.0, |_| true).is_none());
    }

    #[test]
    fn nothing_hit_is_none() {
        assert!(raycast(Vec3::ZERO, Vec3::X, 10.0, |_| false).is_none());
    }

    #[test]
    fn max_dist_limits() {
        // block at x=5; cast only 4
        assert!(raycast(Vec3::new(0.0, 0.0, 0.0), Vec3::X, 4.0, is).is_none());
        // cast 5+; hit
        assert!(raycast(Vec3::new(0.0, 0.0, 0.0), Vec3::X, 6.0, is).is_some());
    }

    #[test]
    fn hits_block_along_x() {
        let hit = raycast(Vec3::new(0.0, 0.5, 0.5), Vec3::X, 10.0, is).unwrap();
        assert_eq!(hit.block_pos, BlockPos::new(5, 0, 0));
        assert_eq!(hit.normal, IVec3::new(-1, 0, 0)); // hit -X face
        assert!((hit.distance - 5.0).abs() < 1e-3, "dist {}", hit.distance);
    }

    #[test]
    fn prev_pos_is_cell_before() {
        let hit = raycast(Vec3::new(0.0, 0.5, 0.5), Vec3::X, 10.0, is).unwrap();
        assert_eq!(hit.prev_pos, BlockPos::new(4, 0, 0));
        // block_pos + normal == prev_pos
        assert_eq!(
            hit.block_pos
                .offset(hit.normal.x, hit.normal.y, hit.normal.z),
            hit.prev_pos
        );
    }

    #[test]
    fn hit_negative_direction() {
        // block at origin, cast from +X going -X
        let hit = raycast(Vec3::new(5.5, 0.5, 0.5), Vec3::NEG_X, 10.0, |p| {
            p == BlockPos::ZERO
        })
        .unwrap();
        assert_eq!(hit.block_pos, BlockPos::ZERO);
        assert_eq!(hit.normal, IVec3::X); // hit +X face
    }

    #[test]
    fn hit_along_y() {
        let hit = raycast(Vec3::new(0.5, 5.0, 0.5), Vec3::NEG_Y, 10.0, |p| {
            p == BlockPos::ZERO
        })
        .unwrap();
        assert_eq!(hit.block_pos, BlockPos::ZERO);
        assert_eq!(hit.normal, IVec3::Y);
    }

    #[test]
    fn hit_along_z() {
        let hit = raycast(Vec3::new(0.5, 0.5, 5.0), Vec3::NEG_Z, 10.0, |p| {
            p == BlockPos::ZERO
        })
        .unwrap();
        assert_eq!(hit.block_pos, BlockPos::ZERO);
        assert_eq!(hit.normal, IVec3::Z);
    }

    #[test]
    fn starts_inside_solid() {
        let hit = raycast(Vec3::new(0.5, 0.5, 0.5), Vec3::X, 10.0, |p| {
            p == BlockPos::ZERO
        })
        .unwrap();
        assert_eq!(hit.block_pos, BlockPos::ZERO);
        assert_eq!(hit.distance, 0.0);
    }

    #[test]
    fn diagonal_ray_finds_block() {
        // cast at 45° down-forward onto a floor at y=-1
        let hit = raycast(
            Vec3::new(0.5, 1.0, 0.5),
            Vec3::new(1.0, -1.0, 0.0),
            10.0,
            |p| p.y < 0,
        )
        .unwrap();
        assert!(hit.block_pos.y < 0);
        assert!(hit.distance < 10.0);
    }

    #[test]
    fn picks_nearest_solid() {
        // two blocks; nearest along ray wins
        let hit = raycast(Vec3::new(0.0, 0.5, 0.5), Vec3::X, 100.0, |p| {
            p.x == 3 || p.x == 9
        })
        .unwrap();
        assert_eq!(hit.block_pos.x, 3);
    }

    #[test]
    fn normal_is_unit_axis() {
        let hit = raycast(Vec3::new(0.0, 0.5, 0.5), Vec3::X, 10.0, is).unwrap();
        let n = hit.normal;
        assert!(n.abs().max_element() == 1 && (n.x.abs() + n.y.abs() + n.z.abs()) == 1);
    }
}
