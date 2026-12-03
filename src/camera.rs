//! A simple perspective camera. Right-handed world, `+Y` up, `-Z` forward (wgpu convention),
//! projection produces NDC `z ∈ [0,1]` for `wgpu`.

use glam::{Mat4, Vec3};

#[derive(Copy, Clone, Debug)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    /// Vertical field of view, radians.
    pub fovy: f32,
    /// `width / height`. Updated on resize.
    pub aspect: f32,
    pub znear: f32,
    pub zfar: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: Vec3::new(24.0, 20.0, 24.0),
            target: Vec3::new(8.0, 8.0, 8.0),
            up: Vec3::Y,
            fovy: std::f32::consts::FRAC_PI_4, // 45°
            aspect: 16.0 / 9.0,
            znear: 0.1,
            zfar: 1000.0,
        }
    }
}

impl Camera {
    /// `proj * view`. Multiply a world point by this to get clip space.
    pub fn view_proj(&self) -> Mat4 {
        let view = glam::camera::rh::view::look_at_mat4(self.eye, self.target, self.up);
        // wgpu / DirectX-style: NDC z in [0,1], y up, right-handed view.
        let proj = glam::camera::rh::proj::directx::perspective(
            self.fovy,
            self.aspect,
            self.znear,
            self.zfar,
        );
        proj * view
    }

    /// Column-major `[[f32;4];4]`, ready for a `mat4x4<f32>` uniform.
    pub fn view_proj_cols(&self) -> [[f32; 4]; 4] {
        self.view_proj().to_cols_array_2d()
    }

    pub fn set_aspect(&mut self, width: u32, height: u32) {
        if height != 0 {
            self.aspect = width as f32 / height as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_proj_is_finite() {
        let cam = Camera::default();
        for col in cam.view_proj_cols() {
            for v in col {
                assert!(v.is_finite());
            }
        }
    }

    #[test]
    fn target_maps_near_center() {
        let cam = Camera::default();
        let clip = cam.view_proj() * cam.target.extend(1.0);
        // The look-at target projects to the centre of NDC (x=0,y=0).
        let ndc = clip / clip.w;
        assert!(ndc.x.abs() < 1e-3, "target x ~0, got {}", ndc.x);
        assert!(ndc.y.abs() < 1e-3, "target y ~0, got {}", ndc.y);
    }

    #[test]
    fn set_aspect() {
        let mut cam = Camera::default();
        cam.set_aspect(1920, 1080);
        assert!((cam.aspect - 1920.0 / 1080.0).abs() < 1e-6);
        cam.set_aspect(100, 0); // no divide by zero
        assert!((cam.aspect - 1920.0 / 1080.0).abs() < 1e-6);
    }
}
