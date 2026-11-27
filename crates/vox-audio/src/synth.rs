//! Real-time, zero-allocation procedural stereo DSP synthesizer for Vox Engine v4.
//!
//! Architecture:
//! - Generative ambient music across all three dimensions (`Overworld`, `Aetherium`, `Umbra`)
//!   with smooth crossfading and warm low-pass filtering.
//! - Fixed polyphonic SFX voice pool (`[SfxVoice; MAX_SFX_VOICES]`) with distinct
//!   material-aware synthesis for all [`SurfaceSoundKind`] values, block break/place,
//!   grapple launch/latch, portal travel chord sweeps, and rolling thunder.
//! - Continuous dynamic weather ambience (rain patter + droplets, sweeping wind/sandstorm)
//!   muffled naturally by cave enclosure.
//! - Lightweight Schroeder/Freeverb-inspired stereo cave reverb whose wet mix and feedback
//!   scale smoothly with [`AcousticEnvironment`], finished with a DC blocker and `tanh`
//!   soft limiter so output is guaranteed finite and strictly within `-1.0..=1.0`.

use std::f32::consts::{FRAC_PI_2, TAU};

use vox_core::{AudioSettings, DimensionId, WeatherKind, WeatherState};
use vox_voxel::SurfaceSoundKind;

use crate::{AcousticEnvironment, AudioConfig};

/// Maximum simultaneous polyphonic SFX voices (fixed stack array, zero heap allocations).
pub const MAX_SFX_VOICES: usize = 16;
/// Maximum simultaneous melodic music notes in the generative ambient music engine.
pub const MAX_MUSIC_NOTES: usize = 8;
/// Bounded command channel capacity between the game thread and real-time audio callback.
pub const COMMAND_QUEUE_CAPACITY: usize = 256;

/// Lock-free commands sent from simulation/gameplay to the real-time synthesizer.
#[derive(Debug, Clone)]
pub enum AudioCommand {
    SetSettings(AudioSettings),
    SetVoxelReverbEnabled(bool),
    SetEnvironment {
        dimension: DimensionId,
        weather: WeatherState,
        acoustic: AcousticEnvironment,
        time_of_day: f32,
    },
    PlayFootstep(SurfaceSoundKind),
    PlayBlockBreak(SurfaceSoundKind),
    PlayBlockPlace(SurfaceSoundKind),
    PlayGrapple {
        latched: bool,
    },
    PlayGrappleDetach,
    PlayVoidRescue,
    PlayPortalTravel(DimensionId),
    PlayThunder {
        distance_01: f32,
    },
}

/// Deterministic fast xorshift64 PRNG for real-time noise and organic variation.
#[derive(Debug, Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform random float in `0.0..1.0`.
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    /// Bipolar uniform random float in `-1.0..1.0`.
    #[inline]
    fn next_bipolar(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }

    /// Uniform random float in `lo..hi`.
    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

/// Simple zero-allocation Chamberlin state-variable filter (LP / BP / HP).
#[derive(Debug, Clone, Copy, Default)]
struct SvfFilter {
    lp: f32,
    bp: f32,
}

impl SvfFilter {
    #[inline]
    fn process(&mut self, input: f32, cutoff_hz: f32, q: f32, sample_rate: f32) -> (f32, f32, f32) {
        let f = (2.0 * (std::f32::consts::PI * cutoff_hz / sample_rate).min(0.45)).sin();
        let damp = (1.0 / q.max(0.5)).clamp(0.15, 2.0);
        let hp = input - self.lp - damp * self.bp;
        self.bp = flush_denormal(self.bp + f * hp);
        self.lp = flush_denormal(self.lp + f * self.bp);
        // Clamp internal states against extreme inputs for unconditional stability.
        self.bp = self.bp.clamp(-8.0, 8.0);
        self.lp = self.lp.clamp(-8.0, 8.0);
        (self.lp, self.bp, hp)
    }
}

/// Single damped/swept sinusoidal or gentle-FM tonal partial inside an SFX voice.
#[derive(Debug, Clone, Copy, Default)]
struct TonePartial {
    freq_start: f32,
    freq_end: f32,
    phase: f32,
    mod_phase: f32,
    fm_ratio: f32,
    fm_index: f32,
    amp: f32,
    /// Exponential decay per second (`e^(-decay * t)`).
    decay_rate: f32,
}

#[derive(Debug, Clone, Copy, Default)]
enum NoiseFilterMode {
    #[default]
    Band,
    Low,
    High,
}

/// Fixed-size polyphonic SFX voice (zero heap allocation).
#[derive(Debug, Clone, Copy, Default)]
struct SfxVoice {
    active: bool,
    age: u32,
    duration: u32,
    attack_samples: u32,
    gain: f32,
    pan_l: f32,
    pan_r: f32,
    reverb_send: f32,
    tones: [TonePartial; 3],
    noise_amp: f32,
    noise_decay_rate: f32,
    noise_cutoff_start: f32,
    noise_cutoff_end: f32,
    noise_q: f32,
    noise_mode: NoiseFilterMode,
    noise_filter: SvfFilter,
    /// Optional slow amplitude rumble modulation (used by rolling thunder & portal swell).
    rumble_hz: f32,
    rumble_phase: f32,
    rumble_depth: f32,
}

impl SfxVoice {
    fn reset_common(
        duration_secs: f32,
        attack_secs: f32,
        gain: f32,
        pan: f32,
        reverb_send: f32,
        sample_rate: f32,
    ) -> Self {
        let clamped_pan = pan.clamp(-1.0, 1.0);
        let angle = (clamped_pan + 1.0) * 0.5 * FRAC_PI_2;
        Self {
            active: true,
            age: 0,
            duration: (duration_secs * sample_rate).max(16.0) as u32,
            attack_samples: (attack_secs * sample_rate).max(1.0) as u32,
            gain,
            pan_l: angle.cos(),
            pan_r: angle.sin(),
            reverb_send: reverb_send.clamp(0.0, 1.0),
            ..Self::default()
        }
    }

    #[inline]
    fn sample(&mut self, rng: &mut XorShift64, sample_rate: f32, inv_sr: f32) -> (f32, f32, f32) {
        if !self.active {
            return (0.0, 0.0, 0.0);
        }
        let t_norm = self.age as f32 / self.duration.max(1) as f32;
        let t_sec = self.age as f32 * inv_sr;

        let attack = if self.age < self.attack_samples {
            self.age as f32 / self.attack_samples.max(1) as f32
        } else {
            1.0
        };
        // Smooth cosine fade on final 10% to prevent clicks when the voice completes.
        let release = if t_norm > 0.90 {
            ((1.0 - t_norm) / 0.10).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let mut sig = 0.0f32;

        // Tonal partials
        for tone in &mut self.tones {
            if tone.amp <= 1e-5 {
                continue;
            }
            let env = (-tone.decay_rate * t_sec).exp();
            let freq = tone.freq_start + (tone.freq_end - tone.freq_start) * t_norm;
            tone.phase = wrap_phase(tone.phase + freq * inv_sr);
            let sample = if tone.fm_index > 1e-4 {
                tone.mod_phase = wrap_phase(tone.mod_phase + freq * tone.fm_ratio * inv_sr);
                let mod_env = (-tone.decay_rate * 2.4 * t_sec).exp();
                let fm = (tone.mod_phase * TAU).sin() * tone.fm_index * mod_env;
                (tone.phase * TAU + fm).sin()
            } else {
                (tone.phase * TAU).sin()
            };
            sig += sample * tone.amp * env;
        }

        // Filtered noise layer
        if self.noise_amp > 1e-5 {
            let n_env = (-self.noise_decay_rate * t_sec).exp();
            let cutoff = (self.noise_cutoff_start
                + (self.noise_cutoff_end - self.noise_cutoff_start) * t_norm)
                .clamp(35.0, sample_rate * 0.42);
            let white = rng.next_bipolar();
            let (lp, bp, hp) = self.noise_filter.process(white, cutoff, self.noise_q, sample_rate);
            let filtered = match self.noise_mode {
                NoiseFilterMode::Band => bp,
                NoiseFilterMode::Low => lp,
                NoiseFilterMode::High => hp,
            };
            sig += filtered * self.noise_amp * n_env;
        }

        // Optional rolling modulation (thunder / dimensional portal shimmer)
        let rumble_mod = if self.rumble_depth > 1e-4 {
            self.rumble_phase = wrap_phase(self.rumble_phase + self.rumble_hz * inv_sr);
            1.0 - self.rumble_depth * (0.5 - 0.5 * (self.rumble_phase * TAU).sin())
        } else {
            1.0
        };

        let out = sig * attack * release * rumble_mod * self.gain;

        self.age += 1;
        if self.age >= self.duration {
            self.active = false;
        }

        (out * self.pan_l, out * self.pan_r, self.reverb_send)
    }
}

/// Melodic voice used by the generative ambient music system (felt-piano / Lydian chime / crystal ping).
#[derive(Debug, Clone, Copy, Default)]
struct MusicNote {
    active: bool,
    dimension: DimensionId,
    age: u32,
    duration: u32,
    attack_samples: u32,
    freq: f32,
    phase: f32,
    mod_phase: f32,
    gain: f32,
    pan_l: f32,
    pan_r: f32,
    decay_rate: f32,
    /// Soft felt-piano warmth vs bright crystalline bell timbre.
    brightness: f32,
    fm_ratio: f32,
    fm_index: f32,
}

impl MusicNote {
    #[inline]
    fn sample(&mut self, inv_sr: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let t_sec = self.age as f32 * inv_sr;
        let t_norm = self.age as f32 / self.duration.max(1) as f32;
        let attack = if self.age < self.attack_samples {
            // Smooth raised-cosine onset (zero click)
            let p = self.age as f32 / self.attack_samples.max(1) as f32;
            0.5 - 0.5 * (p * std::f32::consts::PI).cos()
        } else {
            1.0
        };
        let tail_fade = if t_norm > 0.88 {
            ((1.0 - t_norm) / 0.12).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let env = (-self.decay_rate * t_sec).exp();
        let overtone_env = (-self.decay_rate * 2.2 * t_sec).exp();

        self.phase = wrap_phase(self.phase + self.freq * inv_sr);
        let core = if self.fm_index > 1e-4 {
            self.mod_phase = wrap_phase(self.mod_phase + self.freq * self.fm_ratio * inv_sr);
            let fm = (self.mod_phase * TAU).sin() * self.fm_index * overtone_env;
            (self.phase * TAU + fm).sin()
        } else {
            // Warm felt-piano fundamental + gentle octave & 3rd overtone roll-off
            let f1 = (self.phase * TAU).sin();
            let f2 = (self.phase * 2.0 * TAU).sin() * 0.22 * self.brightness * overtone_env;
            let f3 = (self.phase * 3.0 * TAU).sin() * 0.07 * self.brightness * overtone_env;
            f1 + f2 + f3
        };

        let out = core * env * attack * tail_fade * self.gain;

        self.age += 1;
        if self.age >= self.duration {
            self.active = false;
        }
        (out * self.pan_l, out * self.pan_r)
    }
}

/// Continuous warm harmonic pad for one dimension.
#[derive(Debug, Clone, Copy)]
struct DimPad {
    phases_l: [f32; 4],
    phases_r: [f32; 4],
    current_freqs: [f32; 4],
    target_freqs: [f32; 4],
    chord_idx: usize,
    chord_timer: f32,
    breath_phase: f32,
    lp_l: f32,
    lp_r: f32,
}

impl DimPad {
    fn new(initial_freqs: [f32; 4]) -> Self {
        Self {
            phases_l: [0.0, 0.17, 0.39, 0.61],
            phases_r: [0.08, 0.24, 0.52, 0.77],
            current_freqs: initial_freqs,
            target_freqs: initial_freqs,
            chord_idx: 0,
            chord_timer: 7.5,
            breath_phase: 0.0,
            lp_l: 0.0,
            lp_r: 0.0,
        }
    }
}

/// Generative ambient music engine with 3 dimension-specific soundscapes.
struct MusicEngine {
    overworld_pad: DimPad,
    aetherium_pad: DimPad,
    umbra_pad: DimPad,
    notes: [MusicNote; MAX_MUSIC_NOTES],
    note_timers: [f32; 3],
    arp_step: usize,
}

const OVERWORLD_CHORDS: [[f32; 4]; 4] = [
    [130.81, 196.00, 261.63, 329.63], // C3, G3, C4, E4 (warm Cmaj)
    [110.00, 164.81, 220.00, 261.63], // A2, E3, A3, C4 (gentle Am)
    [174.61, 220.00, 261.63, 329.63], // F3, A3, C4, E4 (Fmaj7)
    [146.83, 196.00, 246.94, 293.66], // D3, G3, B3, D4 (Gsus/G6)
];
const OVERWORLD_SCALE: [f32; 10] = [
    261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33, 659.25, 783.99, 880.00,
];

const AETHERIUM_CHORDS: [[f32; 4]; 4] = [
    [174.61, 261.63, 392.00, 493.88], // F3, C4, G4, B4 (airy F Lydian)
    [196.00, 293.66, 440.00, 523.25], // G3, D4, A4, C5 (floating Gsus)
    [220.00, 329.63, 493.88, 659.25], // A3, E4, B4, E5 (open fifths)
    [174.61, 261.63, 329.63, 587.33], // F3, C4, E4, D5 (Fmaj13 shimmer)
];
const AETHERIUM_LYDIAN: [f32; 9] = [
    349.23, 392.00, 440.00, 493.88, 523.25, 659.25, 698.46, 783.99, 880.00,
];

const UMBRA_CHORDS: [[f32; 4]; 4] = [
    [73.42, 110.00, 146.83, 174.61], // D2, A2, D3, F3 (velvety Dm drone)
    [65.41, 98.00, 146.83, 164.81],  // C2, G2, D3, E3 (cavernous open fifth)
    [69.30, 110.00, 130.81, 164.81], // C#2/Db2 dark pedal -> A2/C3
    [73.42, 110.00, 155.56, 220.00], // D2, A2, Eb3, A3 (Phrygian shadow)
];
const UMBRA_CRYSTAL_SCALE: [f32; 7] = [293.66, 311.13, 440.00, 466.16, 587.33, 659.25, 880.00];

#[derive(Debug, Clone, Copy)]
struct PadConfig {
    chord_period: f32,
    breath_hz: f32,
    detune_hz: f32,
    cutoff_hz: f32,
    harmonic2: f32,
}

impl MusicEngine {
    fn new() -> Self {
        Self {
            overworld_pad: DimPad::new(OVERWORLD_CHORDS[0]),
            aetherium_pad: DimPad::new(AETHERIUM_CHORDS[0]),
            umbra_pad: DimPad::new(UMBRA_CHORDS[0]),
            notes: [MusicNote::default(); MAX_MUSIC_NOTES],
            // Trigger first melodic notes quickly so each dimension feels alive right away.
            note_timers: [0.06, 0.04, 0.08],
            arp_step: 0,
        }
    }

    fn spawn_note(&mut self, note: MusicNote) {
        if let Some(slot) = self.notes.iter_mut().find(|n| !n.active) {
            *slot = note;
            return;
        }
        // Steal oldest note if all slots are busy.
        if let Some(oldest) = self.notes.iter_mut().max_by_key(|n| n.age) {
            *oldest = note;
        }
    }

    #[inline]
    fn sample_pad(
        pad: &mut DimPad,
        chords: &[[f32; 4]; 4],
        cfg: PadConfig,
        inv_sr: f32,
    ) -> (f32, f32) {
        pad.chord_timer -= inv_sr;
        if pad.chord_timer <= 0.0 {
            pad.chord_timer = cfg.chord_period;
            pad.chord_idx = (pad.chord_idx + 1) % chords.len();
            pad.target_freqs = chords[pad.chord_idx];
        }

        let glide = (1.5 * inv_sr).min(1.0);
        pad.breath_phase = wrap_phase(pad.breath_phase + cfg.breath_hz * inv_sr);
        let breath = 0.72 + 0.28 * (pad.breath_phase * TAU).sin();

        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;
        for i in 0..4 {
            pad.current_freqs[i] += (pad.target_freqs[i] - pad.current_freqs[i]) * glide;
            let f_base = pad.current_freqs[i];
            let spread = cfg.detune_hz * (if i % 2 == 0 { 1.0 } else { -1.0 });
            pad.phases_l[i] = wrap_phase(pad.phases_l[i] + (f_base + spread) * inv_sr);
            pad.phases_r[i] = wrap_phase(pad.phases_r[i] + (f_base - spread) * inv_sr);

            let weight = if i == 0 { 0.34 } else { 0.22 };
            let sl = (pad.phases_l[i] * TAU).sin()
                + cfg.harmonic2 * (pad.phases_l[i] * 2.0 * TAU).sin();
            let sr = (pad.phases_r[i] * TAU).sin()
                + cfg.harmonic2 * (pad.phases_r[i] * 2.0 * TAU).sin();
            sum_l += sl * weight;
            sum_r += sr * weight;
        }

        // Smooth 1-pole low-pass for velvet pad warmth.
        let lp_alpha = (TAU * cfg.cutoff_hz * inv_sr).clamp(0.001, 0.85);
        pad.lp_l = flush_denormal(pad.lp_l + lp_alpha * (sum_l * breath - pad.lp_l));
        pad.lp_r = flush_denormal(pad.lp_r + lp_alpha * (sum_r * breath - pad.lp_r));
        (pad.lp_l, pad.lp_r)
    }

    fn step(
        &mut self,
        dim_weights: [f32; 3],
        time_of_day: f32,
        rng: &mut XorShift64,
        sample_rate: f32,
        inv_sr: f32,
    ) -> (f32, f32) {
        // Gentle daylight brightness factor for Overworld (brighter midday, warmer at night).
        let day_phase = ((time_of_day - 6.0) / 12.0 * std::f32::consts::PI)
            .sin()
            .clamp(0.0, 1.0);

        let mut out_l = 0.0f32;
        let mut out_r = 0.0f32;

        // 1. Overworld: gentle pentatonic felt-piano + slow breathing warm pad
        let w_ow = dim_weights[DimensionId::Overworld.index()];
        if w_ow > 0.001 {
            let cutoff = 420.0 + 260.0 * day_phase;
            let (pl, pr) = Self::sample_pad(
                &mut self.overworld_pad,
                &OVERWORLD_CHORDS,
                PadConfig {
                    chord_period: 8.5,
                    breath_hz: 0.11,
                    detune_hz: 0.22,
                    cutoff_hz: cutoff,
                    harmonic2: 0.14,
                },
                inv_sr,
            );
            out_l += pl * 0.24 * w_ow;
            out_r += pr * 0.24 * w_ow;

            self.note_timers[0] -= inv_sr;
            if self.note_timers[0] <= 0.0 {
                self.note_timers[0] = rng.range(1.15, 2.85);
                let idx = (rng.next_u64() as usize) % OVERWORLD_SCALE.len();
                let freq = OVERWORLD_SCALE[idx];
                let pan = rng.range(-0.45, 0.45);
                let angle = (pan + 1.0) * 0.5 * FRAC_PI_2;
                self.spawn_note(MusicNote {
                    active: true,
                    dimension: DimensionId::Overworld,
                    age: 0,
                    duration: (2.6 * sample_rate) as u32,
                    attack_samples: (0.018 * sample_rate) as u32,
                    freq,
                    phase: 0.0,
                    mod_phase: 0.0,
                    gain: rng.range(0.16, 0.23),
                    pan_l: angle.cos(),
                    pan_r: angle.sin(),
                    decay_rate: 1.35,
                    brightness: 0.45 + 0.35 * day_phase,
                    fm_ratio: 0.0,
                    fm_index: 0.0,
                });
            }
        }

        // 2. Aetherium: ethereal Lydian crystalline arpeggio chimes + airy fifth harmonic shimmer
        let w_ae = dim_weights[DimensionId::Aetherium.index()];
        if w_ae > 0.001 {
            let (pl, pr) = Self::sample_pad(
                &mut self.aetherium_pad,
                &AETHERIUM_CHORDS,
                PadConfig {
                    chord_period: 7.2,
                    breath_hz: 0.17,
                    detune_hz: 0.45,
                    cutoff_hz: 1450.0,
                    harmonic2: 0.22,
                },
                inv_sr,
            );
            out_l += pl * 0.21 * w_ae;
            out_r += pr * 0.21 * w_ae;

            self.note_timers[1] -= inv_sr;
            if self.note_timers[1] <= 0.0 {
                self.note_timers[1] = rng.range(0.38, 1.05);
                let idx = (self.arp_step + (rng.next_u64() as usize % 3)) % AETHERIUM_LYDIAN.len();
                self.arp_step = (self.arp_step + 1) % AETHERIUM_LYDIAN.len();
                let freq = AETHERIUM_LYDIAN[idx];
                let pan = rng.range(-0.70, 0.70);
                let angle = (pan + 1.0) * 0.5 * FRAC_PI_2;
                self.spawn_note(MusicNote {
                    active: true,
                    dimension: DimensionId::Aetherium,
                    age: 0,
                    duration: (2.2 * sample_rate) as u32,
                    attack_samples: (0.008 * sample_rate) as u32,
                    freq,
                    phase: 0.0,
                    mod_phase: 0.0,
                    gain: rng.range(0.14, 0.21),
                    pan_l: angle.cos(),
                    pan_r: angle.sin(),
                    decay_rate: 1.65,
                    brightness: 0.9,
                    fm_ratio: 2.756,
                    fm_index: 0.36,
                });
            }
        }

        // 3. Umbra: deep velvety low-passed cavern drone + sparse resonant crystal pings
        let w_um = dim_weights[DimensionId::Umbra.index()];
        if w_um > 0.001 {
            let (pl, pr) = Self::sample_pad(
                &mut self.umbra_pad,
                &UMBRA_CHORDS,
                PadConfig {
                    chord_period: 11.0,
                    breath_hz: 0.075,
                    detune_hz: 0.16,
                    cutoff_hz: 210.0,
                    harmonic2: 0.10,
                },
                inv_sr,
            );
            out_l += pl * 0.30 * w_um;
            out_r += pr * 0.30 * w_um;

            self.note_timers[2] -= inv_sr;
            if self.note_timers[2] <= 0.0 {
                self.note_timers[2] = rng.range(1.60, 3.60);
                let idx = (rng.next_u64() as usize) % UMBRA_CRYSTAL_SCALE.len();
                let freq = UMBRA_CRYSTAL_SCALE[idx];
                let pan = rng.range(-0.80, 0.80);
                let angle = (pan + 1.0) * 0.5 * FRAC_PI_2;
                self.spawn_note(MusicNote {
                    active: true,
                    dimension: DimensionId::Umbra,
                    age: 0,
                    duration: (3.2 * sample_rate) as u32,
                    attack_samples: (0.012 * sample_rate) as u32,
                    freq,
                    phase: 0.0,
                    mod_phase: 0.0,
                    gain: rng.range(0.13, 0.19),
                    pan_l: angle.cos(),
                    pan_r: angle.sin(),
                    decay_rate: 1.10,
                    brightness: 0.75,
                    fm_ratio: 3.17,
                    fm_index: 0.28,
                });
            }
        }

        // Mix active melodic notes weighted by their dimension's crossfade weight.
        for note in &mut self.notes {
            if !note.active {
                continue;
            }
            let w = dim_weights[note.dimension.index()];
            let (nl, nr) = note.sample(inv_sr);
            out_l += nl * w;
            out_r += nr * w;
        }

        (out_l, out_r)
    }
}

/// Micro-droplet ping for continuous procedural rain patter.
#[derive(Debug, Clone, Copy, Default)]
struct RainDroplet {
    active: bool,
    phase: f32,
    freq: f32,
    amp: f32,
    pan_l: f32,
    pan_r: f32,
}

/// Continuous dynamic weather & environmental ambience synthesizer.
struct WeatherSynth {
    rain_bp_l: SvfFilter,
    rain_bp_r: SvfFilter,
    rain_body_l: f32,
    rain_body_r: f32,
    droplets: [RainDroplet; 4],
    wind_bp_l: SvfFilter,
    wind_bp_r: SvfFilter,
    sand_bp_l: SvfFilter,
    sand_bp_r: SvfFilter,
    wind_lfo_a: f32,
    wind_lfo_b: f32,
    cave_air_l: f32,
    cave_air_r: f32,
    /// Per-sample smoothed layer gains to eliminate stepped pops on weather transitions.
    rain_gain: f32,
    wind_gain: f32,
    sand_gain: f32,
    cave_gain: f32,
}

#[derive(Debug, Clone, Copy)]
struct WeatherParams {
    kind: WeatherKind,
    intensity: f32,
    wind_strength: f32,
    cave_enclosure: f32,
}

impl WeatherSynth {
    fn new() -> Self {
        Self {
            rain_bp_l: SvfFilter::default(),
            rain_bp_r: SvfFilter::default(),
            rain_body_l: 0.0,
            rain_body_r: 0.0,
            droplets: [RainDroplet::default(); 4],
            wind_bp_l: SvfFilter::default(),
            wind_bp_r: SvfFilter::default(),
            sand_bp_l: SvfFilter::default(),
            sand_bp_r: SvfFilter::default(),
            wind_lfo_a: 0.0,
            wind_lfo_b: 0.37,
            cave_air_l: 0.0,
            cave_air_r: 0.0,
            rain_gain: 0.0,
            wind_gain: 0.0,
            sand_gain: 0.0,
            cave_gain: 0.0,
        }
    }

    #[inline]
    fn target_gains(params: WeatherParams) -> (f32, f32, f32, f32) {
        let intensity = params.intensity.clamp(0.0, 1.0);
        let wind_strength = params.wind_strength.clamp(0.0, 2.0);
        let cave_enclosure = params.cave_enclosure.clamp(0.0, 1.0);

        let rain_target = match params.kind {
            WeatherKind::Rain | WeatherKind::Thunderstorm => intensity,
            _ => 0.0,
        };
        let sand_target = match params.kind {
            WeatherKind::Sandstorm => (0.25 + 0.85 * intensity + 0.35 * wind_strength).min(1.3),
            _ => 0.0,
        };
        let wind_target = match params.kind {
            WeatherKind::Sandstorm => 0.0,
            WeatherKind::Thunderstorm => (0.18 + 0.55 * intensity + 0.30 * wind_strength).min(1.1),
            WeatherKind::Snow => (0.12 + 0.45 * intensity + 0.25 * wind_strength).min(0.9),
            WeatherKind::Overcast | WeatherKind::Rain => (0.06 + 0.22 * wind_strength).min(0.55),
            WeatherKind::Clear => (0.04 * wind_strength).min(0.25),
        };
        let cave_target = (cave_enclosure - 0.08).clamp(0.0, 1.0) * 0.055;
        (rain_target, wind_target, sand_target, cave_target)
    }

    fn snap_gains(&mut self, params: WeatherParams) {
        let (rain_t, wind_t, sand_t, cave_t) = Self::target_gains(params);
        self.rain_gain = rain_t;
        self.wind_gain = wind_t;
        self.sand_gain = sand_t;
        self.cave_gain = cave_t;
    }

    fn step(
        &mut self,
        params: WeatherParams,
        rng: &mut XorShift64,
        sample_rate: f32,
        inv_sr: f32,
    ) -> (f32, f32) {
        let cave_enclosure = params.cave_enclosure.clamp(0.0, 1.0);
        let mut out_l = 0.0f32;
        let mut out_r = 0.0f32;

        // Smooth per-sample crossfade gains (~200ms time constant) so changing weather kind
        // never introduces stepped pops or filter discontinuities.
        let fade_alpha = (5.0 * inv_sr).clamp(0.00005, 0.02);
        let (rain_target, wind_target, sand_target, cave_target) = Self::target_gains(params);
        self.rain_gain = flush_denormal(self.rain_gain + (rain_target - self.rain_gain) * fade_alpha);
        self.wind_gain = flush_denormal(self.wind_gain + (wind_target - self.wind_gain) * fade_alpha);
        self.sand_gain = flush_denormal(self.sand_gain + (sand_target - self.sand_gain) * fade_alpha);
        self.cave_gain = flush_denormal(self.cave_gain + (cave_target - self.cave_gain) * fade_alpha);

        // Shelter factor: inside enclosed caves rain and open wind muffle gracefully.
        let shelter = 1.0 - 0.65 * cave_enclosure;

        // 1. Rain & thunderstorm patter
        if self.rain_gain > 1e-4 {
            let nl = rng.next_bipolar();
            let nr = rng.next_bipolar();
            let cutoff = (900.0 + 1300.0 * shelter).clamp(300.0, 3200.0);
            let (_, bp_l, _) = self.rain_bp_l.process(nl, cutoff, 0.75, sample_rate);
            let (_, bp_r, _) = self.rain_bp_r.process(nr, cutoff * 1.04, 0.75, sample_rate);

            let body_alpha = (TAU * 380.0 * inv_sr).clamp(0.001, 0.5);
            self.rain_body_l = flush_denormal(self.rain_body_l + body_alpha * (nl - self.rain_body_l));
            self.rain_body_r = flush_denormal(self.rain_body_r + body_alpha * (nr - self.rain_body_r));

            let rain_mix = self.rain_gain * (0.14 * shelter + 0.03);
            out_l += (bp_l * 0.72 + self.rain_body_l * 0.45) * rain_mix;
            out_r += (bp_r * 0.72 + self.rain_body_r * 0.45) * rain_mix;

            // Random raindrop micro-ticks (rate scales smoothly with rain_gain).
            let drop_prob = (45.0 * self.rain_gain * inv_sr).min(0.05);
            if rng.next_f32() < drop_prob
                && let Some(slot) = self.droplets.iter_mut().find(|d| !d.active)
            {
                let pan = rng.range(-0.9, 0.9);
                let angle = (pan + 1.0) * 0.5 * FRAC_PI_2;
                *slot = RainDroplet {
                    active: true,
                    phase: 0.0,
                    freq: rng.range(1050.0, 2600.0) * (0.65 + 0.35 * shelter),
                    amp: rng.range(0.03, 0.075) * self.rain_gain * shelter,
                    pan_l: angle.cos(),
                    pan_r: angle.sin(),
                };
            }
        }

        // Advance active rain droplets so they decay cleanly even after rain stops.
        let drop_decay = (-110.0 * inv_sr).exp();
        for d in &mut self.droplets {
            if !d.active {
                continue;
            }
            d.phase = wrap_phase(d.phase + d.freq * inv_sr);
            let s = (d.phase * TAU).sin() * d.amp;
            out_l += s * d.pan_l;
            out_r += s * d.pan_r;
            d.amp *= drop_decay;
            if d.amp < 1e-4 {
                d.active = false;
            }
        }

        // Shared smooth gust LFOs for wind and sandstorm layers.
        if self.wind_gain > 1e-4 || self.sand_gain > 1e-4 {
            self.wind_lfo_a = wrap_phase(self.wind_lfo_a + 0.13 * inv_sr);
            self.wind_lfo_b = wrap_phase(self.wind_lfo_b + 0.21 * inv_sr);
        }
        let sweep_a = 0.5 + 0.5 * (self.wind_lfo_a * TAU).sin();
        let sweep_b = 0.5 + 0.5 * (self.wind_lfo_b * TAU).sin();
        let gust = 0.65 + 0.35 * sweep_a;

        // 2a. Clear / Rain / Snow / Storm open wind swoosh
        if self.wind_gain > 1e-4 {
            let cut_l = (210.0 + 440.0 * sweep_a) * (0.55 + 0.45 * shelter);
            let cut_r = (210.0 + 440.0 * sweep_b) * (0.55 + 0.45 * shelter);
            let (_, wl, _) = self.wind_bp_l.process(rng.next_bipolar(), cut_l, 1.65, sample_rate);
            let (_, wr, _) = self.wind_bp_r.process(rng.next_bipolar(), cut_r, 1.65, sample_rate);

            let wg = self.wind_gain * 0.11 * shelter * gust;
            out_l += wl * wg;
            out_r += wr * wg;
        }

        // 2b. Dedicated Sandstorm higher-frequency sweeping grit layer (crossfades smoothly!)
        if self.sand_gain > 1e-4 {
            let cut_l = (480.0 + 950.0 * sweep_a) * (0.55 + 0.45 * shelter);
            let cut_r = (480.0 + 950.0 * sweep_b) * (0.55 + 0.45 * shelter);
            let (_, sl, _) = self.sand_bp_l.process(rng.next_bipolar(), cut_l, 1.35, sample_rate);
            let (_, sr_s, _) = self.sand_bp_r.process(rng.next_bipolar(), cut_r, 1.35, sample_rate);

            let sg = self.sand_gain * 0.11 * shelter * gust;
            out_l += sl * sg;
            out_r += sr_s * sg;
        }

        // 3. Subtle low cavern room tone when enclosed underground
        if self.cave_gain > 1e-4 {
            let alpha = (TAU * 135.0 * inv_sr).clamp(0.0005, 0.25);
            self.cave_air_l =
                flush_denormal(self.cave_air_l + alpha * (rng.next_bipolar() - self.cave_air_l));
            self.cave_air_r =
                flush_denormal(self.cave_air_r + alpha * (rng.next_bipolar() - self.cave_air_r));
            out_l += self.cave_air_l * self.cave_gain;
            out_r += self.cave_air_r * self.cave_gain;
        }

        (out_l, out_r)
    }
}

/// Low-pass damped comb filter with pre-allocated delay line (zero alloc in real-time audio).
struct CombFilter {
    buf: Box<[f32]>,
    idx: usize,
    filter_store: f32,
}

impl CombFilter {
    fn new(delay_samples: usize) -> Self {
        let len = delay_samples.max(16);
        Self {
            buf: vec![0.0; len].into_boxed_slice(),
            idx: 0,
            filter_store: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let output = self.buf[self.idx];
        self.filter_store =
            flush_denormal(output * (1.0 - damp) + self.filter_store * damp);
        self.buf[self.idx] = flush_denormal(input + self.filter_store * feedback);
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        output
    }
}

/// First-order Schroeder allpass diffuser with pre-allocated delay line.
struct AllpassFilter {
    buf: Box<[f32]>,
    idx: usize,
}

impl AllpassFilter {
    fn new(delay_samples: usize) -> Self {
        let len = delay_samples.max(8);
        Self {
            buf: vec![0.0; len].into_boxed_slice(),
            idx: 0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let buffered = self.buf[self.idx];
        let output = -input + buffered;
        self.buf[self.idx] = flush_denormal(input + buffered * 0.5);
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        output
    }
}

/// Lightweight real-time stereo feedback comb + allpass cave reverb with gentle LP damping.
struct CaveReverb {
    combs_l: [CombFilter; 4],
    combs_r: [CombFilter; 4],
    allpass_l: [AllpassFilter; 2],
    allpass_r: [AllpassFilter; 2],
    wet_lp_l: f32,
    wet_lp_r: f32,
}

impl CaveReverb {
    fn new(sample_rate: f32) -> Self {
        let ms = |m: f32| ((m * 0.001 * sample_rate).round() as usize).max(16);
        Self {
            combs_l: [
                CombFilter::new(ms(29.7)),
                CombFilter::new(ms(34.1)),
                CombFilter::new(ms(39.3)),
                CombFilter::new(ms(43.9)),
            ],
            combs_r: [
                CombFilter::new(ms(30.6)),
                CombFilter::new(ms(35.0)),
                CombFilter::new(ms(40.2)),
                CombFilter::new(ms(44.8)),
            ],
            allpass_l: [AllpassFilter::new(ms(5.1)), AllpassFilter::new(ms(7.3))],
            allpass_r: [AllpassFilter::new(ms(5.5)), AllpassFilter::new(ms(7.8))],
            wet_lp_l: 0.0,
            wet_lp_r: 0.0,
        }
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        enclosure: f32,
        decay_secs: f32,
        inv_sr: f32,
    ) -> (f32, f32) {
        let enc = enclosure.clamp(0.0, 1.0);
        let decay = decay_secs.clamp(0.0, 3.6);
        // Feedback unconditionally < 0.85 for guaranteed stability.
        let feedback = (0.28 + 0.54 * (decay / 3.6).sqrt()).clamp(0.20, 0.84);
        // Stone caves have slightly brighter reflections than damp soil, still gently damped.
        let damp = (0.48 - 0.18 * enc).clamp(0.25, 0.55);

        let mono_l = (in_l * 0.75 + in_r * 0.25) * 0.25;
        let mono_r = (in_r * 0.75 + in_l * 0.25) * 0.25;

        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;
        for c in &mut self.combs_l {
            acc_l += c.process(mono_l, feedback, damp);
        }
        for c in &mut self.combs_r {
            acc_r += c.process(mono_r, feedback, damp);
        }

        for ap in &mut self.allpass_l {
            acc_l = ap.process(acc_l);
        }
        for ap in &mut self.allpass_r {
            acc_r = ap.process(acc_r);
        }

        // Gentle master reverb low-pass for lush acoustic warmth.
        let lp_hz = 2600.0 + 1400.0 * enc;
        let alpha = (TAU * lp_hz * inv_sr).clamp(0.01, 0.85);
        self.wet_lp_l = flush_denormal(self.wet_lp_l + alpha * (acc_l - self.wet_lp_l));
        self.wet_lp_r = flush_denormal(self.wet_lp_r + alpha * (acc_r - self.wet_lp_r));

        let wet_mix = 0.06 + 0.44 * enc;
        (self.wet_lp_l * wet_mix, self.wet_lp_r * wet_mix)
    }
}

/// Complete real-time stereo DSP synthesizer state (zero allocations during `render_stereo`).
pub struct SynthState {
    sample_rate: f32,
    inv_sample_rate: f32,
    samples_rendered: u64,
    rng: XorShift64,

    settings: AudioSettings,
    smoothed_master: f32,
    smoothed_music: f32,
    smoothed_sfx: f32,
    smoothed_ambient: f32,
    mute_gain: f32,

    dimension: DimensionId,
    dim_weights: [f32; 3],
    weather: WeatherState,
    smoothed_weather_intensity: f32,
    smoothed_wind: f32,
    acoustic: AcousticEnvironment,
    smoothed_enclosure: f32,
    smoothed_reverb_decay: f32,
    reverb_enabled: bool,
    smoothed_reverb_enable: f32,
    time_of_day: f32,

    music: MusicEngine,
    weather_synth: WeatherSynth,
    voices: [SfxVoice; MAX_SFX_VOICES],
    reverb: CaveReverb,

    // Master stereo DC blocker state
    dc_prev_in_l: f32,
    dc_prev_out_l: f32,
    dc_prev_in_r: f32,
    dc_prev_out_r: f32,
}

impl SynthState {
    /// Creates a new synthesizer configured for `sample_rate` Hz (pre-allocating reverb delay lines once).
    pub fn new(sample_rate: u32) -> Self {
        let sr = if sample_rate == 0 {
            48_000.0
        } else {
            (sample_rate as f32).clamp(8_000.0, 192_000.0)
        };
        let settings = AudioSettings::default();
        let weather = WeatherState::default();
        let acoustic = AcousticEnvironment::default();
        Self {
            sample_rate: sr,
            inv_sample_rate: 1.0 / sr,
            samples_rendered: 0,
            rng: XorShift64::new(0x5EED_A0D1_0420_2619),
            smoothed_master: settings.master_volume,
            smoothed_music: settings.music_volume,
            smoothed_sfx: settings.sfx_volume,
            smoothed_ambient: settings.ambient_volume,
            mute_gain: if settings.muted { 0.0 } else { 1.0 },
            settings,
            dimension: DimensionId::Overworld,
            dim_weights: [1.0, 0.0, 0.0],
            smoothed_weather_intensity: weather.intensity,
            smoothed_wind: weather.wind_strength,
            weather,
            smoothed_enclosure: acoustic.cave_enclosure,
            smoothed_reverb_decay: acoustic.reverb_decay_secs,
            reverb_enabled: true,
            smoothed_reverb_enable: 1.0,
            acoustic,
            time_of_day: 9.0,
            music: MusicEngine::new(),
            weather_synth: WeatherSynth::new(),
            voices: [SfxVoice::default(); MAX_SFX_VOICES],
            reverb: CaveReverb::new(sr),
            dc_prev_in_l: 0.0,
            dc_prev_out_l: 0.0,
            dc_prev_in_r: 0.0,
            dc_prev_out_r: 0.0,
        }
    }

    #[inline]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    #[inline]
    pub fn current_dimension(&self) -> DimensionId {
        self.dimension
    }

    #[inline]
    pub fn active_voice_count(&self) -> usize {
        self.voices.iter().filter(|v| v.active).count()
    }

    /// Enables or disables voxel cave reverb processing smoothly without audio clicks.
    #[inline]
    pub fn set_voxel_reverb_enabled(&mut self, enabled: bool) {
        self.reverb_enabled = enabled;
        if self.samples_rendered == 0 {
            self.smoothed_reverb_enable = if enabled { 1.0 } else { 0.0 };
        }
    }

    /// Returns whether voxel cave reverb processing is currently enabled.
    #[inline]
    pub fn is_voxel_reverb_enabled(&self) -> bool {
        self.reverb_enabled
    }

    /// Applies an [`AudioConfig`] (master volume and `enable_voxel_reverb`) directly to the synth.
    pub fn apply_audio_config(&mut self, config: &AudioConfig) {
        self.settings.master_volume = sanitize_f32(config.master_volume, 0.8, 0.0, 1.0);
        self.reverb_enabled = config.enable_voxel_reverb;
        if self.samples_rendered == 0 {
            self.smoothed_master = self.settings.master_volume;
            self.smoothed_reverb_enable = if self.reverb_enabled { 1.0 } else { 0.0 };
        }
    }

    /// Applies an [`AudioCommand`] without allocating memory.
    pub fn apply_command(&mut self, cmd: AudioCommand) {
        let snap = self.samples_rendered == 0;
        match cmd {
            AudioCommand::SetSettings(raw) => {
                let sanitized = raw.sanitized();
                self.settings = sanitized;
                if snap {
                    self.smoothed_master = self.settings.master_volume;
                    self.smoothed_music = self.settings.music_volume;
                    self.smoothed_sfx = self.settings.sfx_volume;
                    self.smoothed_ambient = self.settings.ambient_volume;
                    self.mute_gain = if self.settings.muted { 0.0 } else { 1.0 };
                }
            }
            AudioCommand::SetVoxelReverbEnabled(enabled) => {
                self.set_voxel_reverb_enabled(enabled);
            }
            AudioCommand::SetEnvironment {
                dimension,
                weather,
                acoustic,
                time_of_day,
            } => {
                self.dimension = dimension;
                self.weather = weather.sanitized();
                self.acoustic = AcousticEnvironment {
                    cave_enclosure: sanitize_f32(acoustic.cave_enclosure, 0.0, 0.0, 1.0),
                    reverb_decay_secs: sanitize_f32(acoustic.reverb_decay_secs, 0.0, 0.0, 3.6),
                };
                self.time_of_day = if time_of_day.is_finite() {
                    time_of_day.rem_euclid(24.0)
                } else {
                    9.0
                };
                if snap {
                    self.dim_weights = [0.0; 3];
                    self.dim_weights[dimension.index()] = 1.0;
                    self.smoothed_weather_intensity = self.weather.intensity;
                    self.smoothed_wind = self.weather.wind_strength;
                    self.smoothed_enclosure = self.acoustic.cave_enclosure;
                    self.smoothed_reverb_decay = self.acoustic.reverb_decay_secs;
                    self.weather_synth.snap_gains(WeatherParams {
                        kind: self.weather.kind,
                        intensity: self.smoothed_weather_intensity,
                        wind_strength: self.smoothed_wind,
                        cave_enclosure: self.smoothed_enclosure,
                    });
                }
            }
            AudioCommand::PlayFootstep(surface) => self.trigger_footstep(surface),
            AudioCommand::PlayBlockBreak(surface) => self.trigger_block_break(surface),
            AudioCommand::PlayBlockPlace(surface) => self.trigger_block_place(surface),
            AudioCommand::PlayGrapple { latched } => self.trigger_grapple(latched),
            AudioCommand::PlayGrappleDetach => self.trigger_grapple_detach(),
            AudioCommand::PlayVoidRescue => self.trigger_void_rescue(),
            AudioCommand::PlayPortalTravel(target) => self.trigger_portal_travel(target),
            AudioCommand::PlayThunder { distance_01 } => self.trigger_thunder(distance_01),
        }
    }

    /// Renders interleaved stereo PCM frames `[L0, R0, L1, R1, ...]` strictly in `-1.0..=1.0`.
    /// Performs **zero heap allocations**.
    pub fn render_stereo(&mut self, interleaved_stereo: &mut [f32]) {
        let param_alpha = (35.0 * self.inv_sample_rate).clamp(0.0005, 0.2);
        let mute_alpha = (250.0 * self.inv_sample_rate).clamp(0.004, 0.5);
        let dim_alpha = (1.6 * self.inv_sample_rate).clamp(0.00002, 0.05);
        let dc_r = 1.0 - (TAU * 15.0 * self.inv_sample_rate).clamp(0.0005, 0.05);

        let target_mute = if self.settings.muted { 0.0 } else { 1.0 };
        let target_dim_idx = self.dimension.index();

        let (frames, remainder) = interleaved_stereo.as_chunks_mut::<2>();
        for frame in frames {
            self.samples_rendered = self.samples_rendered.saturating_add(1);

            // Smooth parameters to avoid zipper noise.
            self.smoothed_master += (self.settings.master_volume - self.smoothed_master) * param_alpha;
            self.smoothed_music += (self.settings.music_volume - self.smoothed_music) * param_alpha;
            self.smoothed_sfx += (self.settings.sfx_volume - self.smoothed_sfx) * param_alpha;
            self.smoothed_ambient +=
                (self.settings.ambient_volume - self.smoothed_ambient) * param_alpha;
            self.mute_gain += (target_mute - self.mute_gain) * mute_alpha;
            if self.settings.muted && self.mute_gain < 1e-4 {
                self.mute_gain = 0.0;
            }

            self.smoothed_weather_intensity +=
                (self.weather.intensity - self.smoothed_weather_intensity) * param_alpha;
            self.smoothed_wind += (self.weather.wind_strength - self.smoothed_wind) * param_alpha;
            self.smoothed_enclosure +=
                (self.acoustic.cave_enclosure - self.smoothed_enclosure) * param_alpha;
            self.smoothed_reverb_decay +=
                (self.acoustic.reverb_decay_secs - self.smoothed_reverb_decay) * param_alpha;
            let target_reverb_enable = if self.reverb_enabled { 1.0 } else { 0.0 };
            self.smoothed_reverb_enable +=
                (target_reverb_enable - self.smoothed_reverb_enable) * param_alpha;
            if !self.reverb_enabled && self.smoothed_reverb_enable < 1e-4 {
                self.smoothed_reverb_enable = 0.0;
            }

            for (i, w) in self.dim_weights.iter_mut().enumerate() {
                let target = if i == target_dim_idx { 1.0 } else { 0.0 };
                *w += (target - *w) * dim_alpha;
            }

            // 1. Generative dimensional ambient music
            let (mut mus_l, mut mus_r) = self.music.step(
                self.dim_weights,
                self.time_of_day,
                &mut self.rng,
                self.sample_rate,
                self.inv_sample_rate,
            );
            mus_l *= self.smoothed_music;
            mus_r *= self.smoothed_music;

            // 2. Dynamic weather & environmental ambience
            let (mut amb_l, mut amb_r) = self.weather_synth.step(
                WeatherParams {
                    kind: self.weather.kind,
                    intensity: self.smoothed_weather_intensity,
                    wind_strength: self.smoothed_wind,
                    cave_enclosure: self.smoothed_enclosure,
                },
                &mut self.rng,
                self.sample_rate,
                self.inv_sample_rate,
            );
            amb_l *= self.smoothed_ambient;
            amb_r *= self.smoothed_ambient;

            // 3. Polyphonic SFX pool
            let mut sfx_l = 0.0f32;
            let mut sfx_r = 0.0f32;
            let mut rev_in_l = mus_l * 0.35;
            let mut rev_in_r = mus_r * 0.35;

            for voice in &mut self.voices {
                if !voice.active {
                    continue;
                }
                let (vl, vr, send) = voice.sample(&mut self.rng, self.sample_rate, self.inv_sample_rate);
                let sl = vl * self.smoothed_sfx;
                let sr = vr * self.smoothed_sfx;
                sfx_l += sl;
                sfx_r += sr;
                rev_in_l += sl * send;
                rev_in_r += sr * send;
            }

            // 4. Real-time cave reverb (gated smoothly by `enable_voxel_reverb`)
            let (wet_l, wet_r) = if self.smoothed_reverb_enable > 1e-4 {
                let (rl, rr) = self.reverb.process(
                    rev_in_l,
                    rev_in_r,
                    self.smoothed_enclosure,
                    self.smoothed_reverb_decay,
                    self.inv_sample_rate,
                );
                (
                    rl * self.smoothed_reverb_enable,
                    rr * self.smoothed_reverb_enable,
                )
            } else {
                (0.0, 0.0)
            };

            // 5. Master mix + DC blocker + soft tanh limiter
            let raw_l = mus_l + amb_l + sfx_l + wet_l;
            let raw_r = mus_r + amb_r + sfx_r + wet_r;

            let dc_l = flush_denormal(raw_l - self.dc_prev_in_l + dc_r * self.dc_prev_out_l);
            self.dc_prev_in_l = raw_l;
            self.dc_prev_out_l = dc_l;

            let dc_r_out = flush_denormal(raw_r - self.dc_prev_in_r + dc_r * self.dc_prev_out_r);
            self.dc_prev_in_r = raw_r;
            self.dc_prev_out_r = dc_r_out;

            let master = self.smoothed_master * self.mute_gain;
            let out_l = soft_limit(dc_l * master);
            let out_r = soft_limit(dc_r_out * master);

            frame[0] = out_l;
            frame[1] = out_r;
        }

        // Zero any stray odd trailing sample safely.
        for sample in remainder {
            *sample = 0.0;
        }
    }

    fn alloc_voice(&mut self, voice: SfxVoice) {
        if let Some(slot) = self.voices.iter_mut().find(|v| !v.active) {
            *slot = voice;
            return;
        }
        // Steal oldest active voice when pool is saturated.
        if let Some(oldest) = self.voices.iter_mut().max_by_key(|v| v.age) {
            *oldest = voice;
        }
    }

    fn trigger_footstep(&mut self, surface: SurfaceSoundKind) {
        let sr = self.sample_rate;
        let pitch = self.rng.range(0.93, 1.07);
        let pan = self.rng.range(-0.18, 0.18);
        let mut v = match surface {
            SurfaceSoundKind::Grass => {
                let mut v = SfxVoice::reset_common(0.11, 0.004, 0.42, pan, 0.45, sr);
                v.tones[0] = TonePartial {
                    freq_start: 105.0 * pitch,
                    freq_end: 62.0 * pitch,
                    amp: 0.35,
                    decay_rate: 32.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.62;
                v.noise_decay_rate = 24.0;
                v.noise_cutoff_start = 1850.0 * pitch;
                v.noise_cutoff_end = 900.0;
                v.noise_q = 1.1;
                v.noise_mode = NoiseFilterMode::Band;
                v
            }
            SurfaceSoundKind::Stone => {
                let mut v = SfxVoice::reset_common(0.095, 0.001, 0.48, pan, 0.80, sr);
                v.tones[0] = TonePartial {
                    freq_start: 380.0 * pitch,
                    freq_end: 190.0 * pitch,
                    amp: 0.45,
                    decay_rate: 46.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 860.0 * pitch,
                    freq_end: 520.0 * pitch,
                    amp: 0.28,
                    decay_rate: 60.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.55;
                v.noise_decay_rate = 48.0;
                v.noise_cutoff_start = 2400.0 * pitch;
                v.noise_cutoff_end = 1100.0;
                v.noise_q = 1.4;
                v.noise_mode = NoiseFilterMode::Band;
                v
            }
            SurfaceSoundKind::Wood => {
                let mut v = SfxVoice::reset_common(0.12, 0.002, 0.48, pan, 0.65, sr);
                v.tones[0] = TonePartial {
                    freq_start: 195.0 * pitch,
                    freq_end: 140.0 * pitch,
                    amp: 0.62,
                    decay_rate: 28.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 375.0 * pitch,
                    freq_end: 295.0 * pitch,
                    amp: 0.34,
                    decay_rate: 38.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.32;
                v.noise_decay_rate = 52.0;
                v.noise_cutoff_start = 1500.0 * pitch;
                v.noise_cutoff_end = 700.0;
                v.noise_q = 1.2;
                v.noise_mode = NoiseFilterMode::Band;
                v
            }
            SurfaceSoundKind::Sand => {
                let mut v = SfxVoice::reset_common(0.15, 0.008, 0.42, pan, 0.35, sr);
                v.tones[0] = TonePartial {
                    freq_start: 88.0 * pitch,
                    freq_end: 58.0 * pitch,
                    amp: 0.20,
                    decay_rate: 28.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.78;
                v.noise_decay_rate = 18.0;
                v.noise_cutoff_start = 3100.0 * pitch;
                v.noise_cutoff_end = 1500.0;
                v.noise_q = 0.9;
                v.noise_mode = NoiseFilterMode::Band;
                v.rumble_hz = 48.0;
                v.rumble_depth = 0.35;
                v
            }
            SurfaceSoundKind::Snow => {
                let mut v = SfxVoice::reset_common(0.16, 0.010, 0.42, pan, 0.30, sr);
                v.tones[0] = TonePartial {
                    freq_start: 78.0 * pitch,
                    freq_end: 52.0 * pitch,
                    amp: 0.28,
                    decay_rate: 22.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.68;
                v.noise_decay_rate = 16.0;
                v.noise_cutoff_start = 1450.0 * pitch;
                v.noise_cutoff_end = 780.0;
                v.noise_q = 1.05;
                v.noise_mode = NoiseFilterMode::Band;
                v
            }
            SurfaceSoundKind::Water => {
                let mut v = SfxVoice::reset_common(0.19, 0.005, 0.46, pan, 0.75, sr);
                // Pitch-rising bubble chirp + splash noise
                v.tones[0] = TonePartial {
                    freq_start: 270.0 * pitch,
                    freq_end: 690.0 * pitch,
                    amp: 0.36,
                    decay_rate: 16.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.72;
                v.noise_decay_rate = 13.0;
                v.noise_cutoff_start = 1900.0 * pitch;
                v.noise_cutoff_end = 680.0;
                v.noise_q = 1.0;
                v.noise_mode = NoiseFilterMode::Band;
                v
            }
            SurfaceSoundKind::Crystal => {
                let mut v = SfxVoice::reset_common(0.32, 0.001, 0.44, pan, 0.95, sr);
                v.tones[0] = TonePartial {
                    freq_start: 1175.0 * pitch,
                    freq_end: 1170.0 * pitch,
                    amp: 0.42,
                    decay_rate: 9.5,
                    fm_ratio: 2.76,
                    fm_index: 0.45,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 1760.0 * pitch,
                    freq_end: 1760.0 * pitch,
                    amp: 0.26,
                    decay_rate: 13.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.22;
                v.noise_decay_rate = 55.0;
                v.noise_cutoff_start = 3600.0;
                v.noise_cutoff_end = 2200.0;
                v.noise_q = 1.2;
                v.noise_mode = NoiseFilterMode::High;
                v
            }
            SurfaceSoundKind::Glass => {
                let mut v = SfxVoice::reset_common(0.18, 0.001, 0.44, pan, 0.85, sr);
                v.tones[0] = TonePartial {
                    freq_start: 1680.0 * pitch,
                    freq_end: 1660.0 * pitch,
                    amp: 0.38,
                    decay_rate: 18.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 2840.0 * pitch,
                    freq_end: 2810.0 * pitch,
                    amp: 0.26,
                    decay_rate: 24.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.30;
                v.noise_decay_rate = 62.0;
                v.noise_cutoff_start = 4200.0;
                v.noise_cutoff_end = 2800.0;
                v.noise_q = 1.1;
                v.noise_mode = NoiseFilterMode::High;
                v
            }
            SurfaceSoundKind::Metal => {
                let mut v = SfxVoice::reset_common(0.25, 0.001, 0.46, pan, 0.85, sr);
                v.tones[0] = TonePartial {
                    freq_start: 490.0 * pitch,
                    freq_end: 485.0 * pitch,
                    amp: 0.44,
                    decay_rate: 12.5,
                    fm_ratio: 2.31,
                    fm_index: 0.65,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 1180.0 * pitch,
                    freq_end: 1170.0 * pitch,
                    amp: 0.28,
                    decay_rate: 17.0,
                    ..TonePartial::default()
                };
                v.tones[2] = TonePartial {
                    freq_start: 1920.0 * pitch,
                    freq_end: 1900.0 * pitch,
                    amp: 0.16,
                    decay_rate: 22.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.25;
                v.noise_decay_rate = 58.0;
                v.noise_cutoff_start = 2800.0;
                v.noise_cutoff_end = 1500.0;
                v.noise_q = 1.4;
                v.noise_mode = NoiseFilterMode::Band;
                v
            }
        };
        v.noise_filter = SvfFilter::default();
        self.alloc_voice(v);
    }

    fn trigger_block_break(&mut self, surface: SurfaceSoundKind) {
        let sr = self.sample_rate;
        let pitch = self.rng.range(0.92, 1.08);
        let pan = self.rng.range(-0.12, 0.12);
        let mut v = SfxVoice::reset_common(0.26, 0.0015, 0.62, pan, 0.85, sr);
        match surface {
            SurfaceSoundKind::Glass | SurfaceSoundKind::Crystal => {
                v.duration = (0.38 * sr) as u32;
                let base = if matches!(surface, SurfaceSoundKind::Crystal) {
                    1046.5
                } else {
                    1568.0
                };
                v.tones[0] = TonePartial {
                    freq_start: base * pitch,
                    freq_end: base * 0.96 * pitch,
                    amp: 0.42,
                    decay_rate: 8.5,
                    fm_ratio: 2.75,
                    fm_index: 0.55,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: base * 1.498 * pitch,
                    freq_end: base * 1.47 * pitch,
                    amp: 0.30,
                    decay_rate: 11.0,
                    ..TonePartial::default()
                };
                v.tones[2] = TonePartial {
                    freq_start: base * 2.12 * pitch,
                    freq_end: base * 2.02 * pitch,
                    amp: 0.22,
                    decay_rate: 14.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.58;
                v.noise_decay_rate = 18.0;
                v.noise_cutoff_start = 4600.0;
                v.noise_cutoff_end = 2100.0;
                v.noise_q = 1.2;
                v.noise_mode = NoiseFilterMode::High;
            }
            SurfaceSoundKind::Metal => {
                v.duration = (0.34 * sr) as u32;
                v.tones[0] = TonePartial {
                    freq_start: 360.0 * pitch,
                    freq_end: 345.0 * pitch,
                    amp: 0.50,
                    decay_rate: 9.0,
                    fm_ratio: 2.41,
                    fm_index: 0.85,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 980.0 * pitch,
                    freq_end: 950.0 * pitch,
                    amp: 0.32,
                    decay_rate: 12.5,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.45;
                v.noise_decay_rate = 24.0;
                v.noise_cutoff_start = 2600.0;
                v.noise_cutoff_end = 900.0;
                v.noise_q = 1.3;
                v.noise_mode = NoiseFilterMode::Band;
            }
            SurfaceSoundKind::Wood => {
                v.tones[0] = TonePartial {
                    freq_start: 210.0 * pitch,
                    freq_end: 95.0 * pitch,
                    amp: 0.65,
                    decay_rate: 18.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 460.0 * pitch,
                    freq_end: 260.0 * pitch,
                    amp: 0.32,
                    decay_rate: 25.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.62;
                v.noise_decay_rate = 19.0;
                v.noise_cutoff_start = 1750.0 * pitch;
                v.noise_cutoff_end = 520.0;
                v.noise_q = 1.1;
                v.noise_mode = NoiseFilterMode::Band;
            }
            SurfaceSoundKind::Water => {
                v.tones[0] = TonePartial {
                    freq_start: 240.0 * pitch,
                    freq_end: 620.0 * pitch,
                    amp: 0.38,
                    decay_rate: 13.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.85;
                v.noise_decay_rate = 11.0;
                v.noise_cutoff_start = 2100.0;
                v.noise_cutoff_end = 540.0;
                v.noise_q = 0.9;
                v.noise_mode = NoiseFilterMode::Band;
            }
            SurfaceSoundKind::Grass | SurfaceSoundKind::Sand | SurfaceSoundKind::Snow => {
                let cut = match surface {
                    SurfaceSoundKind::Sand => 2700.0,
                    SurfaceSoundKind::Snow => 1300.0,
                    _ => 1700.0,
                };
                v.tones[0] = TonePartial {
                    freq_start: 130.0 * pitch,
                    freq_end: 58.0 * pitch,
                    amp: 0.48,
                    decay_rate: 22.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.84;
                v.noise_decay_rate = 14.0;
                v.noise_cutoff_start = cut * pitch;
                v.noise_cutoff_end = cut * 0.35;
                v.noise_q = 0.95;
                v.noise_mode = NoiseFilterMode::Band;
            }
            SurfaceSoundKind::Stone => {
                v.tones[0] = TonePartial {
                    freq_start: 165.0 * pitch,
                    freq_end: 64.0 * pitch,
                    amp: 0.68,
                    decay_rate: 18.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 520.0 * pitch,
                    freq_end: 210.0 * pitch,
                    amp: 0.30,
                    decay_rate: 28.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.82;
                v.noise_decay_rate = 16.0;
                v.noise_cutoff_start = 2300.0 * pitch;
                v.noise_cutoff_end = 480.0;
                v.noise_q = 1.15;
                v.noise_mode = NoiseFilterMode::Band;
            }
        }
        self.alloc_voice(v);
    }

    fn trigger_block_place(&mut self, surface: SurfaceSoundKind) {
        let sr = self.sample_rate;
        let pitch = self.rng.range(0.95, 1.06);
        let pan = self.rng.range(-0.10, 0.10);
        let mut v = SfxVoice::reset_common(0.14, 0.001, 0.56, pan, 0.72, sr);
        // Upward pitch settle ("thock") tailored per surface material.
        let (f0, f1, noise_cut, chime) = match surface {
            SurfaceSoundKind::Stone => (145.0, 220.0, 1400.0, 0.0),
            SurfaceSoundKind::Wood => (175.0, 265.0, 1100.0, 0.0),
            SurfaceSoundKind::Grass | SurfaceSoundKind::Snow => (95.0, 140.0, 950.0, 0.0),
            SurfaceSoundKind::Sand => (110.0, 155.0, 2100.0, 0.0),
            SurfaceSoundKind::Water => (240.0, 520.0, 1600.0, 0.0),
            SurfaceSoundKind::Crystal => (880.0, 1175.0, 2900.0, 0.35),
            SurfaceSoundKind::Glass => (1240.0, 1560.0, 3400.0, 0.30),
            SurfaceSoundKind::Metal => (390.0, 520.0, 2100.0, 0.40),
        };
        v.tones[0] = TonePartial {
            freq_start: f0 * pitch,
            freq_end: f1 * pitch,
            amp: 0.68,
            decay_rate: 28.0,
            fm_ratio: if chime > 0.0 { 2.45 } else { 0.0 },
            fm_index: chime,
            ..TonePartial::default()
        };
        v.tones[1] = TonePartial {
            freq_start: f1 * 1.5 * pitch,
            freq_end: f1 * 1.45 * pitch,
            amp: 0.24,
            decay_rate: 36.0,
            ..TonePartial::default()
        };
        v.noise_amp = 0.42;
        v.noise_decay_rate = 38.0;
        v.noise_cutoff_start = noise_cut;
        v.noise_cutoff_end = noise_cut * 0.55;
        v.noise_q = 1.25;
        v.noise_mode = NoiseFilterMode::Band;
        self.alloc_voice(v);
    }

    fn trigger_grapple(&mut self, latched: bool) {
        let sr = self.sample_rate;
        if latched {
            // Metallic hook latch + taut rope twang
            let mut v = SfxVoice::reset_common(0.24, 0.001, 0.62, 0.0, 0.80, sr);
            v.tones[0] = TonePartial {
                freq_start: 165.0,
                freq_end: 235.0,
                amp: 0.52,
                decay_rate: 15.0,
                ..TonePartial::default()
            };
            v.tones[1] = TonePartial {
                freq_start: 780.0,
                freq_end: 770.0,
                amp: 0.40,
                decay_rate: 16.0,
                fm_ratio: 2.71,
                fm_index: 0.72,
                ..TonePartial::default()
            };
            v.tones[2] = TonePartial {
                freq_start: 1640.0,
                freq_end: 1620.0,
                amp: 0.26,
                decay_rate: 24.0,
                ..TonePartial::default()
            };
            v.noise_amp = 0.35;
            v.noise_decay_rate = 42.0;
            v.noise_cutoff_start = 3200.0;
            v.noise_cutoff_end = 1400.0;
            v.noise_q = 1.5;
            v.noise_mode = NoiseFilterMode::Band;
            self.alloc_voice(v);
        } else {
            // Zippy grapple cast / cable launch whoosh
            let mut v = SfxVoice::reset_common(0.22, 0.004, 0.58, 0.0, 0.60, sr);
            v.tones[0] = TonePartial {
                freq_start: 280.0,
                freq_end: 1240.0,
                amp: 0.44,
                decay_rate: 11.0,
                ..TonePartial::default()
            };
            v.tones[1] = TonePartial {
                freq_start: 560.0,
                freq_end: 1960.0,
                amp: 0.24,
                decay_rate: 14.0,
                ..TonePartial::default()
            };
            v.noise_amp = 0.72;
            v.noise_decay_rate = 10.5;
            v.noise_cutoff_start = 750.0;
            v.noise_cutoff_end = 3600.0;
            v.noise_q = 1.7;
            v.noise_mode = NoiseFilterMode::Band;
            v.rumble_hz = 52.0;
            v.rumble_depth = 0.30;
            self.alloc_voice(v);
        }
    }

    fn trigger_grapple_detach(&mut self) {
        let sr = self.sample_rate;
        let pitch = self.rng.range(0.96, 1.05);
        // Crisp short metallic retract click & spring seat (distinct from launch whoosh!)
        let mut v = SfxVoice::reset_common(0.11, 0.001, 0.54, 0.0, 0.55, sr);
        v.tones[0] = TonePartial {
            freq_start: 1480.0 * pitch,
            freq_end: 620.0 * pitch,
            amp: 0.48,
            decay_rate: 44.0,
            ..TonePartial::default()
        };
        v.tones[1] = TonePartial {
            freq_start: 2350.0 * pitch,
            freq_end: 1120.0 * pitch,
            amp: 0.30,
            decay_rate: 56.0,
            fm_ratio: 2.42,
            fm_index: 0.36,
            ..TonePartial::default()
        };
        v.tones[2] = TonePartial {
            freq_start: 320.0 * pitch,
            freq_end: 175.0 * pitch,
            amp: 0.24,
            decay_rate: 40.0,
            ..TonePartial::default()
        };
        v.noise_amp = 0.26;
        v.noise_decay_rate = 62.0;
        v.noise_cutoff_start = 3800.0;
        v.noise_cutoff_end = 1500.0;
        v.noise_q = 1.8;
        v.noise_mode = NoiseFilterMode::Band;
        self.alloc_voice(v);
    }

    fn trigger_void_rescue(&mut self) {
        let sr = self.sample_rate;
        // Airy uplifting stereo wind swell + gentle celestial ascending fifth shimmer.
        for &(pan, detune) in &[(-0.38_f32, 0.997_f32), (0.38_f32, 1.003_f32)] {
            let mut v = SfxVoice::reset_common(1.05, 0.075, 0.54, pan, 0.92, sr);
            v.tones[0] = TonePartial {
                freq_start: 293.66 * detune,
                freq_end: 440.00 * detune,
                amp: 0.34,
                decay_rate: 2.2,
                ..TonePartial::default()
            };
            v.tones[1] = TonePartial {
                freq_start: 440.00 * detune,
                freq_end: 659.25 * detune,
                amp: 0.26,
                decay_rate: 2.5,
                fm_ratio: 2.0,
                fm_index: 0.18,
                ..TonePartial::default()
            };
            v.tones[2] = TonePartial {
                freq_start: 659.25 * detune,
                freq_end: 880.00 * detune,
                amp: 0.16,
                decay_rate: 2.8,
                ..TonePartial::default()
            };
            v.noise_amp = 0.64;
            v.noise_decay_rate = 2.05;
            v.noise_cutoff_start = 360.0;
            v.noise_cutoff_end = 2250.0;
            v.noise_q = 1.55;
            v.noise_mode = NoiseFilterMode::Band;
            v.rumble_hz = 4.2;
            v.rumble_depth = 0.16;
            self.alloc_voice(v);
        }
    }

    fn trigger_portal_travel(&mut self, target: DimensionId) {
        let sr = self.sample_rate;
        let (chord_start, chord_end, cut_start, cut_end) = match target {
            DimensionId::Aetherium => (
                [261.63, 392.00, 587.33], // Rising bright Lydian shimmer
                [349.23, 523.25, 783.99],
                500.0,
                3200.0,
            ),
            DimensionId::Umbra => (
                [146.83, 220.00, 311.13], // Deep descending obsidian resonance
                [73.42, 110.00, 293.66],
                1800.0,
                260.0,
            ),
            DimensionId::Overworld => (
                [196.00, 293.66, 440.00], // Warm grounding major-9th resolve
                [261.63, 329.63, 523.25],
                420.0,
                1900.0,
            ),
        };

        // Layered stereo pair for wide majestic portal sweep.
        for &(pan, detune) in &[(-0.45_f32, 0.996_f32), (0.45_f32, 1.004_f32)] {
            let mut v = SfxVoice::reset_common(1.45, 0.12, 0.56, pan, 1.0, sr);
            for i in 0..3 {
                v.tones[i] = TonePartial {
                    freq_start: chord_start[i] * detune,
                    freq_end: chord_end[i] * detune,
                    amp: [0.44, 0.34, 0.24][i],
                    decay_rate: 1.65 + (i as f32) * 0.25,
                    fm_ratio: 2.0,
                    fm_index: 0.32,
                    ..TonePartial::default()
                };
            }
            v.noise_amp = 0.42;
            v.noise_decay_rate = 1.9;
            v.noise_cutoff_start = cut_start;
            v.noise_cutoff_end = cut_end;
            v.noise_q = 2.1;
            v.noise_mode = NoiseFilterMode::Band;
            v.rumble_hz = 5.5;
            v.rumble_depth = 0.22;
            self.alloc_voice(v);
        }
    }

    fn trigger_thunder(&mut self, distance_01: f32) {
        let sr = self.sample_rate;
        let dist = sanitize_f32(distance_01, 0.5, 0.0, 1.0);
        let proximity = 1.0 - dist;
        let duration = 2.1 + 1.2 * dist;
        let attack = 0.006 + 0.14 * dist;
        let gain = 0.42 + 0.52 * proximity;

        // Deep low-passed rolling rumble
        let mut rumble = SfxVoice::reset_common(duration, attack, gain, self.rng.range(-0.35, 0.35), 0.90, sr);
        rumble.tones[0] = TonePartial {
            freq_start: 68.0 - 22.0 * dist,
            freq_end: 30.0,
            amp: 0.58 * (0.5 + 0.5 * proximity),
            decay_rate: 1.35 - 0.35 * dist,
            ..TonePartial::default()
        };
        rumble.tones[1] = TonePartial {
            freq_start: 112.0 - 38.0 * dist,
            freq_end: 42.0,
            amp: 0.34 * proximity,
            decay_rate: 2.2,
            ..TonePartial::default()
        };
        rumble.noise_amp = 0.95;
        rumble.noise_decay_rate = 1.05 - 0.25 * dist;
        rumble.noise_cutoff_start = 520.0 * proximity + 150.0;
        rumble.noise_cutoff_end = 75.0;
        rumble.noise_q = 0.85;
        rumble.noise_mode = NoiseFilterMode::Low;
        rumble.rumble_hz = 3.2 + 2.4 * proximity;
        rumble.rumble_depth = 0.45;
        self.alloc_voice(rumble);

        // Close lightning strike adds a sharp initial atmospheric crack.
        if proximity > 0.35 {
            let mut crack = SfxVoice::reset_common(
                0.38,
                0.001,
                0.60 * proximity,
                self.rng.range(-0.25, 0.25),
                0.95,
                sr,
            );
            crack.noise_amp = 0.92;
            crack.noise_decay_rate = 9.5;
            crack.noise_cutoff_start = 2600.0 * proximity + 600.0;
            crack.noise_cutoff_end = 180.0;
            crack.noise_q = 0.9;
            crack.noise_mode = NoiseFilterMode::Low;
            self.alloc_voice(crack);
        }
    }
}

#[inline]
fn wrap_phase(p: f32) -> f32 {
    p - p.floor()
}

#[inline]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < 1e-20 || !x.is_finite() {
        0.0
    } else {
        x
    }
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    (x * 1.15).tanh().clamp(-1.0, 1.0)
}

#[inline]
fn sanitize_f32(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (sum_sq / samples.len() as f64).sqrt() as f32
    }

    fn zero_crossing_rate(stereo: &[f32]) -> f32 {
        let mut crossings = 0usize;
        let mut prev = 0.0f32;
        let mut count = 0usize;
        for frame in stereo.as_chunks::<2>().0 {
            let s = frame[0];
            if count > 0 && ((prev < 0.0 && s >= 0.0) || (prev >= 0.0 && s < 0.0)) {
                crossings += 1;
            }
            prev = s;
            count += 1;
        }
        if count <= 1 {
            0.0
        } else {
            crossings as f32 / (count - 1) as f32
        }
    }

    fn assert_valid_pcm(buf: &[f32]) {
        for (i, &s) in buf.iter().enumerate() {
            assert!(s.is_finite(), "non-finite PCM sample at {i}: {s}");
            assert!(
                (-1.0..=1.0).contains(&s),
                "clipping PCM sample at {i}: {s}"
            );
        }
    }

    #[test]
    fn offline_render_produces_finite_non_clipping_distinct_music_per_dimension() {
        let sr = 48_000u32;
        let frames = 48_000usize; // 1.0 second stereo

        let mut buffers = Vec::new();
        for dim in DimensionId::ALL {
            let mut synth = SynthState::new(sr);
            synth.apply_command(AudioCommand::SetSettings(AudioSettings {
                master_volume: 0.85,
                music_volume: 0.90,
                sfx_volume: 0.0,
                ambient_volume: 0.0,
                muted: false,
            }));
            synth.apply_command(AudioCommand::SetEnvironment {
                dimension: dim,
                weather: WeatherState::default(),
                acoustic: AcousticEnvironment::default(),
                time_of_day: 11.0,
            });
            let mut buf = vec![0.0f32; frames * 2];
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);

            let energy = rms(&buf);
            assert!(
                energy > 0.01,
                "{dim:?} music should have audible RMS energy, got {energy}"
            );
            buffers.push((dim, buf));
        }

        // Verify every pair of dimensions produces distinct stereo audio.
        for i in 0..buffers.len() {
            for j in (i + 1)..buffers.len() {
                let diff_sq: f64 = buffers[i]
                    .1
                    .iter()
                    .zip(&buffers[j].1)
                    .map(|(&a, &b)| {
                        let d = (a - b) as f64;
                        d * d
                    })
                    .sum();
                let diff_rms = (diff_sq / buffers[i].1.len() as f64).sqrt();
                assert!(
                    diff_rms > 0.02,
                    "{:?} and {:?} music buffers were too similar (diff_rms={diff_rms})",
                    buffers[i].0,
                    buffers[j].0
                );
            }
        }

        // Aetherium (bright Lydian chimes) should have higher zero-crossing rate than Umbra (deep cavern drone).
        let zcr_aether = zero_crossing_rate(&buffers[DimensionId::Aetherium.index()].1);
        let zcr_umbra = zero_crossing_rate(&buffers[DimensionId::Umbra.index()].1);
        assert!(
            zcr_aether > zcr_umbra,
            "Aetherium ZCR ({zcr_aether}) should exceed Umbra ZCR ({zcr_umbra})"
        );
    }

    #[test]
    fn sfx_footsteps_thunder_portal_grapple_produce_active_energy_and_respect_limiter() {
        let sr = 48_000u32;
        let sfx_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 1.0,
            ambient_volume: 0.0,
            muted: false,
        };

        // Every surface footstep produces active non-clipping energy.
        let surfaces = [
            SurfaceSoundKind::Stone,
            SurfaceSoundKind::Grass,
            SurfaceSoundKind::Wood,
            SurfaceSoundKind::Sand,
            SurfaceSoundKind::Snow,
            SurfaceSoundKind::Water,
            SurfaceSoundKind::Crystal,
            SurfaceSoundKind::Glass,
            SurfaceSoundKind::Metal,
        ];
        for surface in surfaces {
            let mut synth = SynthState::new(sr);
            synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            synth.apply_command(AudioCommand::PlayFootstep(surface));
            assert_eq!(synth.active_voice_count(), 1);
            let mut buf = vec![0.0f32; 4800 * 2]; // 100ms
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);
            assert!(
                rms(&buf) > 0.005,
                "footstep for {surface:?} produced near-silent RMS {}",
                rms(&buf)
            );
        }

        // Thunder produces substantial rolling energy and never clips even when stacked.
        {
            let mut synth = SynthState::new(sr);
            synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            synth.apply_command(AudioCommand::PlayThunder { distance_01: 0.1 });
            synth.apply_command(AudioCommand::PlayThunder { distance_01: 0.0 });
            let mut buf = vec![0.0f32; 24_000 * 2]; // 500ms
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);
            assert!(rms(&buf) > 0.03, "thunder RMS too low: {}", rms(&buf));
        }

        // Portal travel chord sweep produces stereo energy across all targets.
        for target in DimensionId::ALL {
            let mut synth = SynthState::new(sr);
            synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            synth.apply_command(AudioCommand::PlayPortalTravel(target));
            let mut buf = vec![0.0f32; 24_000 * 2];
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);
            assert!(
                rms(&buf) > 0.02,
                "portal sweep for {target:?} RMS too low: {}",
                rms(&buf)
            );
        }

        // Voice pool stress: triggering > MAX_SFX_VOICES steals cleanly without panics or clipping.
        {
            let mut synth = SynthState::new(sr);
            synth.apply_command(AudioCommand::SetSettings(sfx_only));
            for i in 0..32 {
                synth.apply_command(AudioCommand::PlayBlockBreak(surfaces[i % surfaces.len()]));
                synth.apply_command(AudioCommand::PlayBlockPlace(surfaces[(i + 1) % surfaces.len()]));
                synth.apply_command(AudioCommand::PlayGrapple { latched: i % 2 == 0 });
            }
            assert_eq!(synth.active_voice_count(), MAX_SFX_VOICES);
            let mut buf = vec![0.0f32; 12_000 * 2];
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);
            assert!(rms(&buf) > 0.05);
        }
    }

    #[test]
    fn muted_synth_renders_exact_silence() {
        let mut synth = SynthState::new(48_000);
        synth.apply_command(AudioCommand::SetSettings(AudioSettings {
            master_volume: 1.0,
            music_volume: 1.0,
            sfx_volume: 1.0,
            ambient_volume: 1.0,
            muted: true,
        }));
        synth.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Aetherium,
            weather: WeatherState {
                kind: WeatherKind::Thunderstorm,
                intensity: 1.0,
                wind_strength: 1.5,
                ..WeatherState::default()
            },
            acoustic: AcousticEnvironment {
                cave_enclosure: 0.9,
                reverb_decay_secs: 2.5,
            },
            time_of_day: 12.0,
        });
        synth.apply_command(AudioCommand::PlayThunder { distance_01: 0.0 });
        synth.apply_command(AudioCommand::PlayPortalTravel(DimensionId::Umbra));

        let mut buf = vec![0.0f32; 24_000 * 2];
        synth.render_stereo(&mut buf);
        assert!(
            buf.iter().all(|&s| s == 0.0),
            "muted synth must output exact silence"
        );
    }

    #[test]
    fn cave_reverb_extends_sfx_tail_when_enclosed() {
        let sr = 48_000u32;
        let sfx_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 1.0,
            ambient_volume: 0.0,
            muted: false,
        };

        let mut open_synth = SynthState::new(sr);
        open_synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
        open_synth.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState::default(),
            acoustic: AcousticEnvironment {
                cave_enclosure: 0.0,
                reverb_decay_secs: 0.0,
            },
            time_of_day: 12.0,
        });
        open_synth.apply_command(AudioCommand::PlayFootstep(SurfaceSoundKind::Stone));

        let mut cave_synth = SynthState::new(sr);
        cave_synth.apply_command(AudioCommand::SetSettings(sfx_only));
        cave_synth.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState::default(),
            acoustic: AcousticEnvironment {
                cave_enclosure: 0.95,
                reverb_decay_secs: 2.6,
            },
            time_of_day: 12.0,
        });
        cave_synth.apply_command(AudioCommand::PlayFootstep(SurfaceSoundKind::Stone));

        // Render 0.6s; compare tail energy after the dry 95ms footstep finishes (200ms..600ms).
        let mut open_buf = vec![0.0f32; 28_800 * 2];
        let mut cave_buf = vec![0.0f32; 28_800 * 2];
        open_synth.render_stereo(&mut open_buf);
        cave_synth.render_stereo(&mut cave_buf);
        assert_valid_pcm(&open_buf);
        assert_valid_pcm(&cave_buf);

        let tail_start = 9_600 * 2; // 200ms
        let open_tail = rms(&open_buf[tail_start..]);
        let cave_tail = rms(&cave_buf[tail_start..]);
        assert!(
            cave_tail > open_tail * 2.5,
            "enclosed cave reverb tail ({cave_tail}) should strongly exceed open sky tail ({open_tail})"
        );
    }

    #[test]
    fn weather_rain_and_sandstorm_generate_distinct_ambient_energy() {
        let sr = 48_000u32;
        let amb_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 0.0,
            ambient_volume: 1.0,
            muted: false,
        };

        let mut rain = SynthState::new(sr);
        rain.apply_command(AudioCommand::SetSettings(amb_only.clone()));
        rain.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState {
                kind: WeatherKind::Rain,
                intensity: 0.9,
                wind_strength: 0.6,
                ..WeatherState::default()
            },
            acoustic: AcousticEnvironment::default(),
            time_of_day: 14.0,
        });
        let mut rain_buf = vec![0.0f32; 24_000 * 2];
        rain.render_stereo(&mut rain_buf);
        assert_valid_pcm(&rain_buf);
        assert!(rms(&rain_buf) > 0.008, "rain ambience RMS too low");

        let mut storm = SynthState::new(sr);
        storm.apply_command(AudioCommand::SetSettings(amb_only));
        storm.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState {
                kind: WeatherKind::Sandstorm,
                intensity: 0.95,
                wind_strength: 1.6,
                ..WeatherState::default()
            },
            acoustic: AcousticEnvironment::default(),
            time_of_day: 14.0,
        });
        let mut storm_buf = vec![0.0f32; 24_000 * 2];
        storm.render_stereo(&mut storm_buf);
        assert_valid_pcm(&storm_buf);
        assert!(rms(&storm_buf) > 0.008, "sandstorm ambience RMS too low");
    }

    #[test]
    fn grapple_detach_and_void_rescue_produce_distinct_active_sfx() {
        let sr = 48_000u32;
        let sfx_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 1.0,
            ambient_volume: 0.0,
            muted: false,
        };

        // Compare PlayGrappleDetach (crisp short retract click) vs PlayGrapple { latched: false } (launch whoosh).
        let mut detach_synth = SynthState::new(sr);
        detach_synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
        detach_synth.apply_command(AudioCommand::PlayGrappleDetach);
        assert_eq!(detach_synth.active_voice_count(), 1);
        let mut detach_buf = vec![0.0f32; 14_400 * 2]; // 300ms
        detach_synth.render_stereo(&mut detach_buf);
        assert_valid_pcm(&detach_buf);

        let mut launch_synth = SynthState::new(sr);
        launch_synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
        launch_synth.apply_command(AudioCommand::PlayGrapple { latched: false });
        let mut launch_buf = vec![0.0f32; 14_400 * 2];
        launch_synth.render_stereo(&mut launch_buf);
        assert_valid_pcm(&launch_buf);

        // Detach should have crisp front-loaded click energy and be finished cleanly by 150ms..300ms.
        let detach_early_rms = rms(&detach_buf[..4_800 * 2]);
        let detach_late_rms = rms(&detach_buf[7_200 * 2..]);
        assert!(
            detach_early_rms > 0.02,
            "grapple detach click RMS too low: {detach_early_rms}"
        );
        assert!(
            detach_late_rms < detach_early_rms * 0.25,
            "grapple detach should be short & crisp (early={detach_early_rms}, late={detach_late_rms})"
        );
        let diff_sq: f64 = detach_buf
            .iter()
            .zip(&launch_buf)
            .map(|(&a, &b)| {
                let d = (a - b) as f64;
                d * d
            })
            .sum();
        let diff_rms = (diff_sq / detach_buf.len() as f64).sqrt();
        assert!(
            diff_rms > 0.03,
            "grapple detach must be distinctly different from launch whoosh (diff_rms={diff_rms})"
        );

        // Void rescue swell produces lush uplifting stereo energy.
        let mut rescue_synth = SynthState::new(sr);
        rescue_synth.apply_command(AudioCommand::SetSettings(sfx_only));
        rescue_synth.apply_command(AudioCommand::PlayVoidRescue);
        assert_eq!(rescue_synth.active_voice_count(), 2);
        let mut rescue_buf = vec![0.0f32; 36_000 * 2]; // 750ms
        rescue_synth.render_stereo(&mut rescue_buf);
        assert_valid_pcm(&rescue_buf);
        assert!(
            rms(&rescue_buf) > 0.025,
            "void rescue swell RMS too low: {}",
            rms(&rescue_buf)
        );
    }

    #[test]
    fn weather_kind_crossfade_has_zero_amplitude_spikes() {
        let sr = 48_000u32;
        let mut synth = SynthState::new(sr);
        synth.apply_command(AudioCommand::SetSettings(AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 0.0,
            ambient_volume: 1.0,
            muted: false,
        }));

        let states = [
            WeatherState {
                kind: WeatherKind::Rain,
                intensity: 1.0,
                wind_strength: 0.8,
                ..WeatherState::default()
            },
            WeatherState {
                kind: WeatherKind::Sandstorm,
                intensity: 1.0,
                wind_strength: 1.8,
                ..WeatherState::default()
            },
            WeatherState {
                kind: WeatherKind::Clear,
                intensity: 0.0,
                wind_strength: 0.2,
                ..WeatherState::default()
            },
            WeatherState {
                kind: WeatherKind::Thunderstorm,
                intensity: 1.0,
                wind_strength: 1.5,
                ..WeatherState::default()
            },
        ];

        // Render chunks across abrupt weather-kind switches and verify zero boundary step pops.
        let mut prev_tail = [0.0f32; 2];
        let mut max_boundary_delta = 0.0f32;
        let mut buf = vec![0.0f32; 8_000 * 2];
        for (idx, weather) in states.into_iter().enumerate() {
            synth.apply_command(AudioCommand::SetEnvironment {
                dimension: DimensionId::Overworld,
                weather,
                acoustic: AcousticEnvironment::default(),
                time_of_day: 12.0,
            });
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);
            if idx > 0 {
                let dl = (buf[0] - prev_tail[0]).abs();
                let dr = (buf[1] - prev_tail[1]).abs();
                max_boundary_delta = max_boundary_delta.max(dl.max(dr));
            }
            prev_tail = [buf[buf.len() - 2], buf[buf.len() - 1]];
        }
        assert!(
            max_boundary_delta < 0.08,
            "weather kind switch produced an audible step pop: boundary delta={max_boundary_delta}"
        );
    }

    #[test]
    fn voxel_reverb_toggle_cleanly_disables_and_enables_cave_reverb() {
        let sr = 48_000u32;
        let sfx_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 1.0,
            ambient_volume: 0.0,
            muted: false,
        };
        let cave = AcousticEnvironment {
            cave_enclosure: 0.95,
            reverb_decay_secs: 2.6,
        };

        let mut reverb_on = SynthState::new(sr);
        reverb_on.apply_audio_config(&AudioConfig {
            master_volume: 1.0,
            enable_voxel_reverb: true,
        });
        reverb_on.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
        reverb_on.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState::default(),
            acoustic: cave,
            time_of_day: 12.0,
        });
        reverb_on.apply_command(AudioCommand::PlayFootstep(SurfaceSoundKind::Stone));

        let mut reverb_off = SynthState::new(sr);
        reverb_off.apply_audio_config(&AudioConfig {
            master_volume: 1.0,
            enable_voxel_reverb: false,
        });
        assert!(!reverb_off.is_voxel_reverb_enabled());
        reverb_off.apply_command(AudioCommand::SetSettings(sfx_only));
        reverb_off.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState::default(),
            acoustic: cave,
            time_of_day: 12.0,
        });
        reverb_off.apply_command(AudioCommand::PlayFootstep(SurfaceSoundKind::Stone));

        let mut on_buf = vec![0.0f32; 28_800 * 2];
        let mut off_buf = vec![0.0f32; 28_800 * 2];
        reverb_on.render_stereo(&mut on_buf);
        reverb_off.render_stereo(&mut off_buf);
        assert_valid_pcm(&on_buf);
        assert_valid_pcm(&off_buf);

        let tail_start = 9_600 * 2; // 200ms (after 95ms dry footstep ends)
        let on_tail = rms(&on_buf[tail_start..]);
        let off_tail = rms(&off_buf[tail_start..]);
        assert!(
            on_tail > 0.002 && off_tail < 1e-5 && on_tail > off_tail * 100.0,
            "disabling enable_voxel_reverb should silence cave tail: on={on_tail}, off={off_tail}"
        );
    }
}
