//! Cámara dual del motor Vox:
//! - `FirstPerson`: cámara libre fluida con inercia, sprint y lectura real de velocidad (m/s).
//! - `Isometric`: proyección ortográfica isométrica rotable con zoom (estilo `@jj3maj`).

use glam::{Mat4, Vec3};

use crate::CameraMode;

#[derive(Debug, Clone, Default)]
pub struct CameraInput {
    pub forward: bool,
    pub backward: bool,
    pub left: bool,
    pub right: bool,
    pub up: bool,
    pub down: bool,
    pub sprint: bool,
    pub orbit_left: bool,
    pub orbit_right: bool,
}

#[derive(Debug, Clone)]
pub struct DualCamera {
    pub mode: CameraMode,
    pub position: Vec3,
    pub velocity: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y_rad: f32,
    /// Escala de vista ortográfica en modo Isométrico (altura media en metros).
    pub iso_zoom: f32,
    pub iso_yaw: f32,
    pub speed_mps: f32,
}

impl DualCamera {
    pub fn new(start_pos: Vec3) -> Self {
        Self {
            mode: CameraMode::FirstPerson,
            position: start_pos,
            velocity: Vec3::ZERO,
            yaw: -0.65,
            pitch: -0.18,
            fov_y_rad: 72.0_f32.to_radians(),
            iso_zoom: 52.0,
            iso_yaw: std::f32::consts::FRAC_PI_4,
            speed_mps: 0.0,
        }
    }

    pub fn toggle_mode(&mut self) {
        self.mode = match self.mode {
            CameraMode::FirstPerson => CameraMode::Isometric,
            CameraMode::Isometric => CameraMode::FirstPerson,
        };
    }

    pub fn add_mouse_delta(&mut self, dx: f32, dy: f32) {
        let sens = 0.0024;
        match self.mode {
            CameraMode::FirstPerson => {
                self.yaw += dx * sens;
                self.pitch = (self.pitch - dy * sens).clamp(-1.54, 1.54);
            }
            CameraMode::Isometric => {
                self.iso_yaw += dx * sens;
            }
        }
    }

    pub fn add_scroll(&mut self, delta: f32) {
        if self.mode == CameraMode::Isometric {
            self.iso_zoom = (self.iso_zoom * (1.0 - delta * 0.12)).clamp(14.0, 220.0);
        }
    }

    #[inline]
    pub fn forward_fps(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(cy * cp, sp, sy * cp).normalize()
    }

    pub fn update(&mut self, input: &CameraInput, dt: f32) {
        let dt = dt.clamp(0.0001, 0.1);
        let base_speed = if input.sprint { 72.0 } else { 24.0 };

        match self.mode {
            CameraMode::FirstPerson => {
                let fwd = self.forward_fps();
                let right = fwd.cross(Vec3::Y).normalize_or_zero();
                let mut wish = Vec3::ZERO;
                if input.forward {
                    wish += fwd;
                }
                if input.backward {
                    wish -= fwd;
                }
                if input.right {
                    wish += right;
                }
                if input.left {
                    wish -= right;
                }
                if input.up {
                    wish += Vec3::Y;
                }
                if input.down {
                    wish -= Vec3::Y;
                }
                let target_vel = wish.normalize_or_zero() * base_speed;
                let blend = (1.0 - (-12.0 * dt).exp()).clamp(0.0, 1.0);
                self.velocity = self.velocity.lerp(target_vel, blend);
                self.position += self.velocity * dt;
                self.speed_mps = self.velocity.length();
            }
            CameraMode::Isometric => {
                if input.orbit_left {
                    self.iso_yaw -= 1.4 * dt;
                }
                if input.orbit_right {
                    self.iso_yaw += 1.4 * dt;
                }
                let (sy, cy) = self.iso_yaw.sin_cos();
                let flat_fwd = Vec3::new(-cy, 0.0, -sy).normalize();
                let flat_right = Vec3::new(-sy, 0.0, cy).normalize();
                let mut wish = Vec3::ZERO;
                if input.forward {
                    wish += flat_fwd;
                }
                if input.backward {
                    wish -= flat_fwd;
                }
                if input.right {
                    wish += flat_right;
                }
                if input.left {
                    wish -= flat_right;
                }
                if input.up {
                    wish += Vec3::Y;
                }
                if input.down {
                    wish -= Vec3::Y;
                }
                let iso_speed = base_speed * (self.iso_zoom / 45.0).max(0.6);
                let target_vel = wish.normalize_or_zero() * iso_speed;
                let blend = (1.0 - (-10.0 * dt).exp()).clamp(0.0, 1.0);
                self.velocity = self.velocity.lerp(target_vel, blend);
                self.position += self.velocity * dt;
                self.speed_mps = self.velocity.length();
            }
        }
    }

    /// Calcula `(view_proj, inv_view_proj, eye_pos)` para subir a GPU.
    pub fn matrices(&self, aspect: f32) -> (Mat4, Mat4, Vec3) {
        let aspect = aspect.max(0.1);
        match self.mode {
            CameraMode::FirstPerson => {
                let fwd = self.forward_fps();
                let view = Mat4::look_to_rh(self.position, fwd, Vec3::Y);
                let proj = Mat4::perspective_rh(self.fov_y_rad, aspect, 0.15, 1600.0);
                let vp = proj * view;
                (vp, vp.inverse(), self.position)
            }
            CameraMode::Isometric => {
                let pitch = 35.264_f32.to_radians();
                let dist = 260.0;
                let (sy, cy) = self.iso_yaw.sin_cos();
                let (sp, cp) = pitch.sin_cos();
                let offset = Vec3::new(cy * cp, sp, sy * cp) * dist;
                let eye = self.position + offset;
                let view = Mat4::look_at_rh(eye, self.position, Vec3::Y);
                let half_h = self.iso_zoom;
                let half_w = half_h * aspect;
                let proj = Mat4::orthographic_rh(-half_w, half_w, -half_h, half_h, -300.0, 1400.0);
                let vp = proj * view;
                (vp, vp.inverse(), eye)
            }
        }
    }
}
