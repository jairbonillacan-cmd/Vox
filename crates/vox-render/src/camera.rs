//! Cámara dual del motor Vox con proyección Reversed-Z infinita y Frustum Culling:
//! - `FirstPerson`: proyección perspectiva infinita Reversed-Z (`near -> 1.0`, `inf -> 0.0`).
//! - `Isometric`: proyección ortográfica Reversed-Z (`near -> 1.0`, `far -> 0.0`) rotable con zoom.
//! - `Frustum`: extracción de 6 planos desde `view_proj` Reversed-Z para culling rápido por AABB de chunk.

use glam::{Mat4, Vec3, Vec4};
use vox_core::ChunkPos;
use vox_voxel::CHUNK_SIZE;

use crate::CameraMode;

/// Plano cercano estándar para proyección perspectiva infinita Reversed-Z.
pub const PERSPECTIVE_NEAR: f32 = 0.15;
/// Rango ortográfico Reversed-Z para modo Isométrico (`near -> 1.0`, `far -> 0.0`).
/// Ampliado para enmarcar torres monumentales de 150-200 m sin recorte cercano/lejano.
pub const ISO_NEAR: f32 = -420.0;
pub const ISO_FAR: f32 = 1800.0;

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

/// Frustum de 6 planos (`ax + by + cz + d >= 0` indica interior del frustum) en espacio de mundo.
#[derive(Debug, Clone, Copy)]
pub struct Frustum {
    /// Orden: `[Left, Right, Bottom, Top, Far, Near]`.
    pub planes: [Vec4; 6],
}

impl Frustum {
    /// Extrae los 6 planos de recorte de una matriz `view_proj` en convención `wgpu` Reversed-Z (`z ∈ [0, w]`).
    /// Maneja automáticamente el plano lejano degenerado de la proyección perspectiva infinita.
    pub fn from_view_proj_reversed_z(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        let raw = [
            r3 + r0, // Left:   x >= -w
            r3 - r0, // Right:  x <=  w
            r3 + r1, // Bottom: y >= -w
            r3 - r1, // Top:    y <=  w
            r2,      // Far (Reversed-Z):  z >= 0
            r3 - r2, // Near (Reversed-Z): z <= w
        ];

        let mut planes = [Vec4::ZERO; 6];
        for (i, p) in raw.into_iter().enumerate() {
            let len = Vec3::new(p.x, p.y, p.z).length();
            if len > 1e-6 {
                planes[i] = p / len;
            } else {
                // Plano infinito (ej. far plane de perspective_infinite_reverse_rh): siempre interior.
                planes[i] = Vec4::new(0.0, 0.0, 0.0, 1.0);
            }
        }
        Self { planes }
    }

    /// Comprueba si un AABB `[min, max]` intersecta o está contenido dentro del frustum.
    #[inline]
    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        for p in self.planes {
            let px = if p.x >= 0.0 { max.x } else { min.x };
            let py = if p.y >= 0.0 { max.y } else { min.y };
            let pz = if p.z >= 0.0 { max.z } else { min.z };
            if p.x * px + p.y * py + p.z * pz + p.w < 0.0 {
                return false;
            }
        }
        true
    }

    /// Comprueba si un `Chunk64` (con un pequeño margen de seguridad por viento de follaje) es visible.
    #[inline]
    pub fn is_chunk_visible(&self, pos: ChunkPos) -> bool {
        let (min, max) = chunk_aabb(pos);
        self.intersects_aabb(min, max)
    }
}

/// Devuelve el AABB `[min, max]` en coordenadas de mundo de un `Chunk64` (con margen para viento).
#[inline]
pub fn chunk_aabb(pos: ChunkPos) -> (Vec3, Vec3) {
    let size = CHUNK_SIZE as f32;
    let margin = 0.5;
    let min = Vec3::new(
        pos.0.x as f32 * size - margin,
        pos.0.y as f32 * size - margin,
        pos.0.z as f32 * size - margin,
    );
    let max = min + Vec3::splat(size + margin * 2.0);
    (min, max)
}

/// Convierte la hora del día (`0.0..24.0`, donde `7.5` = hora dorada matutina, `12.0` = mediodía)
/// en una dirección solar normalizada.
pub fn sun_direction_from_time_of_day(time_of_day_hours: f32) -> Vec3 {
    let hours = time_of_day_hours.rem_euclid(24.0);
    // 6.0h -> 0 rad (amanecer), 12.0h -> PI/2 (cenit), 18.0h -> PI (atardecer)
    let angle = ((hours - 6.0) / 24.0) * std::f32::consts::TAU;
    let elev = angle.sin();
    let horiz = angle.cos();
    // Ligera inclinación axial para sombras escénicas y evitar cenit totalmente vertical
    Vec3::new(horiz * 0.82, elev * 0.94, -horiz * 0.52 - 0.22).normalize()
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

    pub fn set_fov_deg(&mut self, fov_deg: f32) {
        self.fov_y_rad = fov_deg.clamp(45.0, 115.0).to_radians();
    }

    pub fn toggle_mode(&mut self) {
        self.mode = match self.mode {
            CameraMode::FirstPerson => CameraMode::Isometric,
            CameraMode::Isometric => CameraMode::FirstPerson,
        };
    }

    pub fn add_mouse_delta(&mut self, dx: f32, dy: f32) {
        self.add_mouse_delta_with_settings(dx, dy, 1.0, false);
    }

    pub fn add_mouse_delta_with_settings(
        &mut self,
        dx: f32,
        dy: f32,
        sensitivity: f32,
        invert_y: bool,
    ) {
        let sens = 0.0024 * sensitivity.clamp(0.1, 5.0);
        let y_sign = if invert_y { 1.0 } else { -1.0 };
        match self.mode {
            CameraMode::FirstPerson => {
                self.yaw += dx * sens;
                self.pitch = (self.pitch + dy * sens * y_sign).clamp(-1.54, 1.54);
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

    /// Calcula `(view_proj, inv_view_proj, eye_pos)` en proyección Reversed-Z (`far -> 0.0, near -> 1.0`).
    pub fn matrices(&self, aspect: f32) -> (Mat4, Mat4, Vec3) {
        let aspect = aspect.max(0.1);
        match self.mode {
            CameraMode::FirstPerson => {
                let fwd = self.forward_fps();
                let view = Mat4::look_to_rh(self.position, fwd, Vec3::Y);
                let proj = Mat4::perspective_infinite_reverse_rh(
                    self.fov_y_rad,
                    aspect,
                    PERSPECTIVE_NEAR,
                );
                let vp = proj * view;
                (vp, vp.inverse(), self.position)
            }
            CameraMode::Isometric => {
                let pitch = 35.264_f32.to_radians();
                let dist = 340.0;
                let (sy, cy) = self.iso_yaw.sin_cos();
                let (sp, cp) = pitch.sin_cos();
                let offset = Vec3::new(cy * cp, sp, sy * cp) * dist;
                let eye = self.position + offset;
                let view = Mat4::look_at_rh(eye, self.position, Vec3::Y);
                let half_h = self.iso_zoom;
                let half_w = half_h * aspect;
                // Reversed-Z ortográfico: intercambiar near/far mapea `far -> 0.0` y `near -> 1.0`.
                let proj =
                    Mat4::orthographic_rh(-half_w, half_w, -half_h, half_h, ISO_FAR, ISO_NEAR);
                let vp = proj * view;
                (vp, vp.inverse(), eye)
            }
        }
    }

    /// Calcula el frustum actual en espacio de mundo para culling por chunk.
    pub fn frustum(&self, aspect: f32) -> Frustum {
        let (vp, _, _) = self.matrices(aspect);
        Frustum::from_view_proj_reversed_z(vp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perspective_reversed_z_maps_near_to_one_and_far_toward_zero() {
        let mut cam = DualCamera::new(Vec3::ZERO);
        cam.yaw = 0.0; // mira hacia +X
        cam.pitch = 0.0;
        let (vp, inv_vp, eye) = cam.matrices(16.0 / 9.0);
        assert_eq!(eye, Vec3::ZERO);

        let p_near = vp * Vec4::new(PERSPECTIVE_NEAR, 0.0, 0.0, 1.0);
        let z_near = p_near.z / p_near.w;
        assert!((z_near - 1.0).abs() < 1e-4, "near z should be 1.0, got {z_near}");

        let p_mid = vp * Vec4::new(50.0, 0.0, 0.0, 1.0);
        let z_mid = p_mid.z / p_mid.w;

        let p_far = vp * Vec4::new(5000.0, 0.0, 0.0, 1.0);
        let z_far = p_far.z / p_far.w;

        assert!(z_near > z_mid && z_mid > z_far && z_far > 0.0);

        // Unproject a un punto de profundidad z=0.5 (cielo) debe producir rayo finito hacia +X
        let sky_clip = inv_vp * Vec4::new(0.0, 0.0, 0.5, 1.0);
        assert!(sky_clip.w.abs() > 1e-5);
        let ray = (sky_clip.truncate() / sky_clip.w - eye).normalize();
        assert!((ray - Vec3::X).length() < 1e-4, "ray = {ray:?}");
    }

    #[test]
    fn isometric_reversed_z_maps_near_to_one_and_far_to_zero() {
        let mut cam = DualCamera::new(Vec3::ZERO);
        cam.mode = CameraMode::Isometric;
        let (vp, inv_vp, eye) = cam.matrices(16.0 / 9.0);
        let fwd = (cam.position - eye).normalize();

        let near_pt = eye + fwd * ISO_NEAR;
        let far_pt = eye + fwd * ISO_FAR;
        let mid_pt = cam.position;

        let z_near = (vp * near_pt.extend(1.0)).z;
        let z_mid = (vp * mid_pt.extend(1.0)).z;
        let z_far = (vp * far_pt.extend(1.0)).z;

        assert!((z_near - 1.0).abs() < 1e-4, "iso near z = {z_near}");
        assert!(z_far.abs() < 1e-4, "iso far z = {z_far}");
        assert!(z_near > z_mid && z_mid > z_far);

        // Round-trip de unproject en el centro
        let clip = vp * mid_pt.extend(1.0);
        let world = inv_vp * clip;
        assert!((world.truncate() / world.w - mid_pt).length() < 1e-3);
    }

    #[test]
    fn frustum_culling_accepts_front_and_rejects_behind_and_side() {
        let mut cam = DualCamera::new(Vec3::new(0.0, 32.0, 0.0));
        cam.yaw = 0.0; // mira hacia +X
        cam.pitch = 0.0;
        let frustum = cam.frustum(16.0 / 9.0);

        // Chunk directamente enfrente (+X)
        assert!(frustum.is_chunk_visible(ChunkPos::new(2, 0, 0)));
        // Chunk lejano enfrente (+X = 1000m, infinito Reversed-Z debe aceptarlo)
        assert!(frustum.is_chunk_visible(ChunkPos::new(20, 0, 0)));
        // Chunk detrás de la cámara (-X)
        assert!(!frustum.is_chunk_visible(ChunkPos::new(-3, 0, 0)));
        // Chunk muy lejos a un costado (+Z)
        assert!(!frustum.is_chunk_visible(ChunkPos::new(0, 0, 10)));

        // Modo isométrico
        cam.mode = CameraMode::Isometric;
        let iso_frustum = cam.frustum(16.0 / 9.0);
        assert!(iso_frustum.is_chunk_visible(ChunkPos::new(0, 0, 0)));
        assert!(!iso_frustum.is_chunk_visible(ChunkPos::new(20, 0, 20)));
    }
}
