//! Real-time `cpal` (Windows WASAPI / OS default host) audio engine handle.
//!
//! Feeds a dedicated zero-allocation stereo synthesis callback ([`SynthState`]) over a bounded
//! lock-free [`crossbeam_channel::bounded`] command queue (`256` commands). Hardened for Windows
//! WASAPI with non-blocking startup timeout detach, `SampleFormat::I32` (24-bit/32-bit DACs) and
//! fallback `supported_output_configs()` probing, and automatic hot-swap disconnect recovery.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Sample, SampleFormat, SampleRate, SizedSample, Stream, StreamConfig};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded, select};
use vox_core::{AudioSettings, DimensionId, WeatherState};
use vox_voxel::SurfaceSoundKind;

use crate::synth::{AudioCommand, COMMAND_QUEUE_CAPACITY, SynthState};
use crate::{AcousticEnvironment, AudioConfig};

/// Maximum time [`AudioEngine::start`] waits for initial OS audio driver open before detaching.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(2);
/// Initial reconnect backoff after an audio device disconnect / hot-swap event.
const RECONNECT_BACKOFF_INITIAL: Duration = Duration::from_millis(250);
/// Maximum reconnect backoff between hot-swap device re-open attempts.
const RECONNECT_BACKOFF_MAX: Duration = Duration::from_secs(4);

/// Converts a normalized `f32` PCM sample (`-1.0..=1.0`, NaN-safe) into a 32-bit signed PCM sample
/// (`i32`) for 24-bit/32-bit WASAPI DACs (`SampleFormat::I32`).
#[inline]
pub fn f32_to_i32_sample(sample: f32) -> i32 {
    if !sample.is_finite() {
        return 0;
    }
    let clamped = sample.clamp(-1.0, 1.0);
    // Use f64 scaling so +1.0 maps exactly to i32::MAX without f32 rounding past 2^31 - 1.
    ((clamped as f64) * (i32::MAX as f64)).round() as i32
}

/// Snapshot of non-transient audio state used ONLY on stream open / hot-swap reconnect
/// (never locked inside the real-time `cpal` audio callback).
#[derive(Debug, Clone)]
struct SharedAudioState {
    settings: AudioSettings,
    enable_voxel_reverb: bool,
    underwater: bool,
    dimension: DimensionId,
    weather: WeatherState,
    acoustic: AcousticEnvironment,
    time_of_day: f32,
    has_environment: bool,
}

impl Default for SharedAudioState {
    fn default() -> Self {
        Self {
            settings: AudioSettings::default(),
            enable_voxel_reverb: true,
            underwater: false,
            dimension: DimensionId::Overworld,
            weather: WeatherState::default(),
            acoustic: AcousticEnvironment::default(),
            time_of_day: 9.0,
            has_environment: false,
        }
    }
}

impl SharedAudioState {
    fn from_config(config: &AudioConfig) -> Self {
        let mut settings = AudioSettings::default();
        if config.master_volume.is_finite() {
            settings.master_volume = config.master_volume.clamp(0.0, 1.0);
        }
        Self {
            settings,
            enable_voxel_reverb: config.enable_voxel_reverb,
            ..Self::default()
        }
    }

    fn apply_to_synth(&self, synth: &mut SynthState) {
        synth.set_voxel_reverb_enabled(self.enable_voxel_reverb);
        synth.apply_command(AudioCommand::SetSettings(self.settings.clone()));
        synth.apply_command(AudioCommand::SetUnderwater(self.underwater));
        if self.has_environment {
            synth.apply_command(AudioCommand::SetEnvironment {
                dimension: self.dimension,
                weather: self.weather,
                acoustic: self.acoustic,
                time_of_day: self.time_of_day,
            });
        }
    }
}

/// Thread-safe handle to the real-time Vox procedural audio engine.
pub struct AudioEngine {
    tx: Option<Sender<AudioCommand>>,
    active: Arc<AtomicBool>,
    shared_state: Arc<Mutex<SharedAudioState>>,
    shutdown_tx: Option<Sender<()>>,
    host_thread: Option<JoinHandle<()>>,
}

impl AudioEngine {
    /// Starts the real-time audio engine on the OS default output device (WASAPI on Windows).
    ///
    /// If `headless` is `true`, no output device/config can be initialized, or the OS audio driver
    /// stalls past 2 seconds, returns a silent no-op handle cleanly without deadlocking startup.
    pub fn start(headless: bool) -> Self {
        Self::start_with_config(headless, AudioConfig::default())
    }

    /// Starts the real-time audio engine configured with [`AudioConfig`] (including
    /// `enable_voxel_reverb` and initial `master_volume`).
    pub fn start_with_config(headless: bool, config: AudioConfig) -> Self {
        if headless {
            return Self::silent_noop(config);
        }

        let (cmd_tx, cmd_rx) = bounded::<AudioCommand>(COMMAND_QUEUE_CAPACITY);
        let (shutdown_tx, shutdown_rx) = bounded::<()>(1);
        let (ready_tx, ready_rx) = bounded::<bool>(1);
        let active = Arc::new(AtomicBool::new(false));
        let active_worker = Arc::clone(&active);
        let shared_state = Arc::new(Mutex::new(SharedAudioState::from_config(&config)));
        let shared_worker = Arc::clone(&shared_state);

        let spawn_res = thread::Builder::new()
            .name("vox-audio-host".to_string())
            .spawn(move || {
                audio_host_loop(cmd_rx, shutdown_rx, ready_tx, active_worker, shared_worker);
            });

        let Ok(handle) = spawn_res else {
            return Self::silent_noop(config);
        };

        // Wait briefly for initial stream setup so `is_active()` reflects reality immediately.
        // CRITICAL: if the audio driver hangs past `STARTUP_TIMEOUT`, NEVER block on `handle.join()`
        // — detach cleanly and fall back to silent mode so app boot never deadlocks!
        match ready_rx.recv_timeout(STARTUP_TIMEOUT) {
            Ok(true) => Self {
                tx: Some(cmd_tx),
                active,
                shared_state,
                shutdown_tx: Some(shutdown_tx),
                host_thread: Some(handle),
            },
            Ok(false) => {
                let _ = shutdown_tx.try_send(());
                let _ = handle.join();
                Self::silent_noop(config)
            }
            Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => {
                let _ = shutdown_tx.try_send(());
                // Intentionally drop `handle` without joining so a hung OS driver cannot deadlock startup.
                drop(handle);
                Self::silent_noop(config)
            }
        }
    }

    fn silent_noop(config: AudioConfig) -> Self {
        Self {
            tx: None,
            active: Arc::new(AtomicBool::new(false)),
            shared_state: Arc::new(Mutex::new(SharedAudioState::from_config(&config))),
            shutdown_tx: None,
            host_thread: None,
        }
    }

    /// Returns `true` if a live hardware audio output stream is currently playing.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    #[inline]
    fn send_cmd(&self, cmd: AudioCommand) {
        if let Some(tx) = &self.tx {
            // Non-blocking: never stall the main/render thread if the queue fills up.
            let _ = tx.try_send(cmd);
        }
    }

    /// Applies high-level [`AudioConfig`] (`master_volume` and `enable_voxel_reverb`).
    pub fn apply_config(&self, config: &AudioConfig) {
        let updated_settings = if let Ok(mut guard) = self.shared_state.lock() {
            if config.master_volume.is_finite() {
                guard.settings.master_volume = config.master_volume.clamp(0.0, 1.0);
            }
            guard.enable_voxel_reverb = config.enable_voxel_reverb;
            Some(guard.settings.clone())
        } else {
            None
        };
        self.send_cmd(AudioCommand::SetVoxelReverbEnabled(config.enable_voxel_reverb));
        if let Some(settings) = updated_settings {
            self.send_cmd(AudioCommand::SetSettings(settings));
        }
    }

    /// Enables or disables real-time voxel cave reverb processing smoothly.
    pub fn set_voxel_reverb_enabled(&self, enabled: bool) {
        if let Ok(mut guard) = self.shared_state.lock() {
            guard.enable_voxel_reverb = enabled;
        }
        self.send_cmd(AudioCommand::SetVoxelReverbEnabled(enabled));
    }

    /// Updates master/music/sfx/ambient mix gains and mute state.
    pub fn set_settings(&self, settings: AudioSettings) {
        let sanitized = settings.sanitized();
        if let Ok(mut guard) = self.shared_state.lock() {
            guard.settings = sanitized.clone();
        }
        self.send_cmd(AudioCommand::SetSettings(sanitized));
    }

    /// Updates active dimension soundtrack, weather ambience, cave acoustics, and time of day.
    pub fn set_environment(
        &self,
        dim: DimensionId,
        weather: WeatherState,
        acoustic: AcousticEnvironment,
        time_of_day: f32,
    ) {
        if let Ok(mut guard) = self.shared_state.lock() {
            guard.dimension = dim;
            guard.weather = weather;
            guard.acoustic = acoustic;
            guard.time_of_day = time_of_day;
            guard.has_environment = true;
        }
        self.send_cmd(AudioCommand::SetEnvironment {
            dimension: dim,
            weather,
            acoustic,
            time_of_day,
        });
    }

    /// Triggers a material-specific footstep SFX.
    pub fn play_footstep(&self, surface: SurfaceSoundKind) {
        self.send_cmd(AudioCommand::PlayFootstep(surface));
    }

    /// Triggers a material-specific block break SFX.
    pub fn play_block_break(&self, surface: SurfaceSoundKind) {
        self.send_cmd(AudioCommand::PlayBlockBreak(surface));
    }

    /// Triggers a material-specific block placement SFX.
    pub fn play_block_place(&self, surface: SurfaceSoundKind) {
        self.send_cmd(AudioCommand::PlayBlockPlace(surface));
    }

    /// Triggers a grapple cast (`latched = false`) or anchor latch (`latched = true`) SFX.
    pub fn play_grapple(&self, latched: bool) {
        self.send_cmd(AudioCommand::PlayGrapple { latched });
    }

    /// Triggers a crisp short metallic grapple retract/detach click (distinct from cast whoosh).
    pub fn play_grapple_detach(&self) {
        self.send_cmd(AudioCommand::PlayGrappleDetach);
    }

    /// Triggers an airy uplifting wind swell SFX when rescued from a dimension void.
    pub fn play_void_rescue(&self) {
        self.send_cmd(AudioCommand::PlayVoidRescue);
    }

    /// Triggers a dimensional portal sweep SFX tailored to `target`.
    pub fn play_portal_travel(&self, target: DimensionId) {
        self.send_cmd(AudioCommand::PlayPortalTravel(target));
    }

    /// Triggers a rolling thunderclap SFX (`distance_01`: `0.0` overhead .. `1.0` distant).
    pub fn play_thunder(&self, distance_01: f32) {
        self.send_cmd(AudioCommand::PlayThunder { distance_01 });
    }

    /// Engages or disengages real-time underwater muffled acoustics (`~380 Hz` warm low-pass
    /// across SFX, weather, and ambience + subtle deep hydrophone aquatic rumble).
    pub fn set_underwater(&self, submerged: bool) {
        if let Ok(mut guard) = self.shared_state.lock() {
            guard.underwater = submerged;
        }
        self.send_cmd(AudioCommand::SetUnderwater(submerged));
    }

    /// Triggers a soft airy cloth/push takeoff jump SFX.
    pub fn play_jump(&self) {
        self.send_cmd(AudioCommand::PlayJump);
    }

    /// Triggers a weighty material-specific landing thud scaled by `impact_speed` (`m/s`).
    pub fn play_land(&self, surface: SurfaceSoundKind, impact_speed: f32) {
        self.send_cmd(AudioCommand::PlayLand {
            surface,
            impact_speed,
        });
    }

    /// Triggers a tactile ledge grab and hoist rustle mantle SFX.
    pub fn play_mantle(&self) {
        self.send_cmd(AudioCommand::PlayMantle);
    }

    /// Triggers a crisp tactile mining pick/hand hit rising gently in pitch with `progress_01` (`0.0..=1.0`).
    pub fn play_mine_hit(&self, surface: SurfaceSoundKind, progress_01: f32) {
        self.send_cmd(AudioCommand::PlayMineHit {
            surface,
            progress_01,
        });
    }

    /// Triggers a rich water plunge (`entering = true`) or surfacing spray (`entering = false`) splash SFX.
    pub fn play_water_splash(&self, entering: bool, speed: f32) {
        self.send_cmd(AudioCommand::PlayWaterSplash { entering, speed });
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        if let Some(shutdown_tx) = self.shutdown_tx.take() {
            let _ = shutdown_tx.try_send(());
        }
        if let Some(handle) = self.host_thread.take() {
            let _ = handle.join();
        }
    }
}

fn audio_host_loop(
    cmd_rx: Receiver<AudioCommand>,
    shutdown_rx: Receiver<()>,
    ready_tx: Sender<bool>,
    active: Arc<AtomicBool>,
    shared_state: Arc<Mutex<SharedAudioState>>,
) {
    let (disconnect_tx, disconnect_rx) = bounded::<()>(1);
    let Some(initial_stream) = start_output_stream(
        cmd_rx.clone(),
        Arc::clone(&active),
        disconnect_tx.clone(),
        &shared_state,
    ) else {
        active.store(false, Ordering::Release);
        let _ = ready_tx.send(false);
        return;
    };

    active.store(true, Ordering::Release);
    let _ = ready_tx.send(true);

    let mut stream: Option<Stream> = Some(initial_stream);
    let mut backoff = RECONNECT_BACKOFF_INITIAL;

    loop {
        if stream.is_some() {
            select! {
                recv(shutdown_rx) -> _ => {
                    drop(stream.take());
                    active.store(false, Ordering::Release);
                    break;
                }
                recv(disconnect_rx) -> _ => {
                    // Device disconnected or invalidated (e.g. headphones unplugged / DAC switched).
                    drop(stream.take());
                    active.store(false, Ordering::Release);
                    backoff = RECONNECT_BACKOFF_INITIAL;
                }
            }
        } else {
            // Wait with exponential backoff while still honoring immediate shutdown.
            match shutdown_rx.recv_timeout(backoff) {
                Ok(()) | Err(RecvTimeoutError::Disconnected) => {
                    active.store(false, Ordering::Release);
                    break;
                }
                Err(RecvTimeoutError::Timeout) => {
                    // Drain any queued duplicate disconnect notifications before attempting re-open.
                    while disconnect_rx.try_recv().is_ok() {}
                    if let Some(new_stream) = start_output_stream(
                        cmd_rx.clone(),
                        Arc::clone(&active),
                        disconnect_tx.clone(),
                        &shared_state,
                    ) {
                        stream = Some(new_stream);
                        active.store(true, Ordering::Release);
                        backoff = RECONNECT_BACKOFF_INITIAL;
                    } else {
                        backoff = (backoff.saturating_mul(2)).min(RECONNECT_BACKOFF_MAX);
                    }
                }
            }
        }
    }
}

fn is_supported_sample_format(format: SampleFormat) -> bool {
    matches!(
        format,
        SampleFormat::F32 | SampleFormat::I32 | SampleFormat::I16 | SampleFormat::U16
    )
}

fn format_priority(format: SampleFormat) -> u8 {
    match format {
        SampleFormat::F32 => 0,
        SampleFormat::I32 => 1,
        SampleFormat::I16 => 2,
        SampleFormat::U16 => 3,
        _ => 255,
    }
}

fn channel_priority(channels: u16) -> u8 {
    match channels {
        2 => 0,
        3.. => 1,
        1 => 2,
        0 => 255,
    }
}

fn select_preferred_sample_rate(min_hz: u32, max_hz: u32) -> u32 {
    if (min_hz..=max_hz).contains(&48_000) {
        48_000
    } else if (min_hz..=max_hz).contains(&44_100) {
        44_100
    } else {
        48_000.clamp(min_hz, max_hz)
    }
}

/// Probes the OS default output config first, then falls back through `supported_output_configs()`
/// prioritizing `F32`/`I32`/`I16`/`U16` stereo/multi-channel configs near 48kHz / 44.1kHz.
fn collect_candidate_output_configs(device: &cpal::Device) -> Vec<(SampleFormat, StreamConfig)> {
    let mut candidates: Vec<(SampleFormat, StreamConfig)> = Vec::new();

    if let Ok(default_cfg) = device.default_output_config() {
        let fmt = default_cfg.sample_format();
        if is_supported_sample_format(fmt) {
            candidates.push((fmt, default_cfg.into()));
        }
    }

    if let Ok(ranges) = device.supported_output_configs() {
        let mut fallback: Vec<((u8, u8, u32), SampleFormat, StreamConfig)> = Vec::new();
        for range in ranges {
            let fmt = range.sample_format();
            let channels = range.channels();
            if !is_supported_sample_format(fmt) || channels == 0 {
                continue;
            }
            let min_hz = range.min_sample_rate().0;
            let max_hz = range.max_sample_rate().0;
            let chosen_hz = select_preferred_sample_rate(min_hz, max_hz);
            let cfg: StreamConfig = range.with_sample_rate(SampleRate(chosen_hz)).into();
            let rate_penalty = chosen_hz.abs_diff(48_000);
            let key = (format_priority(fmt), channel_priority(channels), rate_penalty);
            fallback.push((key, fmt, cfg));
        }
        fallback.sort_by_key(|(key, _, _)| *key);
        for (_, fmt, cfg) in fallback {
            let duplicate = candidates.iter().any(|(existing_fmt, existing_cfg)| {
                *existing_fmt == fmt
                    && existing_cfg.channels == cfg.channels
                    && existing_cfg.sample_rate == cfg.sample_rate
            });
            if !duplicate {
                candidates.push((fmt, cfg));
            }
        }
    }

    candidates
}

fn start_output_stream(
    rx: Receiver<AudioCommand>,
    active: Arc<AtomicBool>,
    disconnect_tx: Sender<()>,
    shared_state: &Arc<Mutex<SharedAudioState>>,
) -> Option<Stream> {
    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let candidates = collect_candidate_output_configs(&device);
    let snapshot = shared_state.lock().ok().map(|g| g.clone());

    for (sample_format, config) in candidates {
        let built = match sample_format {
            SampleFormat::F32 => build_typed_stream::<f32>(
                &device,
                &config,
                rx.clone(),
                Arc::clone(&active),
                disconnect_tx.clone(),
                snapshot.as_ref(),
                f32::from_sample,
            ),
            SampleFormat::I32 => build_typed_stream::<i32>(
                &device,
                &config,
                rx.clone(),
                Arc::clone(&active),
                disconnect_tx.clone(),
                snapshot.as_ref(),
                f32_to_i32_sample,
            ),
            SampleFormat::I16 => build_typed_stream::<i16>(
                &device,
                &config,
                rx.clone(),
                Arc::clone(&active),
                disconnect_tx.clone(),
                snapshot.as_ref(),
                i16::from_sample,
            ),
            SampleFormat::U16 => build_typed_stream::<u16>(
                &device,
                &config,
                rx.clone(),
                Arc::clone(&active),
                disconnect_tx.clone(),
                snapshot.as_ref(),
                u16::from_sample,
            ),
            _ => continue,
        };

        if let Ok(stream) = built
            && stream.play().is_ok()
        {
            return Some(stream);
        }
    }

    None
}

fn build_typed_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    rx: Receiver<AudioCommand>,
    active: Arc<AtomicBool>,
    disconnect_tx: Sender<()>,
    snapshot: Option<&SharedAudioState>,
    convert_sample: fn(f32) -> T,
) -> Result<Stream, cpal::BuildStreamError>
where
    T: SizedSample + 'static,
{
    let channels = usize::from(config.channels);
    let sample_rate = config.sample_rate.0;
    // Allocate SynthState & its reverb buffers ONCE before entering the real-time audio callback.
    let mut synth = Box::new(SynthState::new(sample_rate));
    if let Some(state) = snapshot {
        state.apply_to_synth(&mut synth);
    }

    device.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
            // Drain at most one queue capacity per callback so audio deadline stays bounded.
            for _ in 0..COMMAND_QUEUE_CAPACITY {
                match rx.try_recv() {
                    Ok(cmd) => synth.apply_command(cmd),
                    Err(_) => break,
                }
            }

            if channels == 0 {
                return;
            }

            // Stack-only scratch buffer (128 stereo frames per chunk): ZERO heap allocations.
            const CHUNK_FRAMES: usize = 128;
            let mut stereo_buf = [0.0f32; CHUNK_FRAMES * 2];

            for out_chunk in data.chunks_mut(CHUNK_FRAMES * channels) {
                let frames = out_chunk.len() / channels;
                if frames == 0 {
                    break;
                }
                let stereo_slice = &mut stereo_buf[..frames * 2];
                synth.render_stereo(stereo_slice);

                match channels {
                    2 => {
                        for (dst, &src) in out_chunk.iter_mut().zip(stereo_slice.iter()) {
                            *dst = convert_sample(src);
                        }
                    }
                    1 => {
                        for (dst, lr) in out_chunk.iter_mut().zip(stereo_slice.as_chunks::<2>().0) {
                            *dst = convert_sample(0.5 * (lr[0] + lr[1]));
                        }
                    }
                    _ => {
                        let zero = convert_sample(0.0f32);
                        for (frame_dst, lr) in out_chunk
                            .chunks_exact_mut(channels)
                            .zip(stereo_slice.as_chunks::<2>().0)
                        {
                            frame_dst[0] = convert_sample(lr[0]);
                            frame_dst[1] = convert_sample(lr[1]);
                            for extra in &mut frame_dst[2..] {
                                *extra = zero;
                            }
                        }
                    }
                }
            }
        },
        move |_err| {
            // Atomically mark stream inactive and wake host thread to re-open device on hot-swap.
            active.store(false, Ordering::Release);
            let _ = disconnect_tx.try_send(());
        },
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_audio_engine_is_clean_silent_noop() {
        let engine = AudioEngine::start(true);
        assert!(!engine.is_active());
        engine.apply_config(&AudioConfig {
            master_volume: 0.7,
            enable_voxel_reverb: false,
        });
        engine.set_voxel_reverb_enabled(true);
        engine.set_settings(AudioSettings::default());
        engine.set_environment(
            DimensionId::Aetherium,
            WeatherState::default(),
            AcousticEnvironment::default(),
            10.0,
        );
        engine.play_footstep(SurfaceSoundKind::Crystal);
        engine.play_block_break(SurfaceSoundKind::Stone);
        engine.play_block_place(SurfaceSoundKind::Wood);
        engine.play_grapple(false);
        engine.play_grapple(true);
        engine.play_grapple_detach();
        engine.play_void_rescue();
        engine.play_portal_travel(DimensionId::Umbra);
        engine.play_thunder(0.25);
        engine.set_underwater(true);
        engine.set_underwater(false);
        engine.play_jump();
        engine.play_land(SurfaceSoundKind::Grass, 8.5);
        engine.play_mantle();
        engine.play_mine_hit(SurfaceSoundKind::Stone, 0.65);
        engine.play_water_splash(true, 9.0);
        engine.play_water_splash(false, 4.5);
        assert!(!engine.is_active());

        let configured = AudioEngine::start_with_config(
            true,
            AudioConfig {
                master_volume: 0.5,
                enable_voxel_reverb: false,
            },
        );
        assert!(!configured.is_active());
    }

    #[test]
    fn i32_sample_conversion_scales_clamps_and_handles_non_finite() {
        assert_eq!(f32_to_i32_sample(0.0), 0);
        assert_eq!(f32_to_i32_sample(1.0), i32::MAX);
        assert_eq!(f32_to_i32_sample(-1.0), -i32::MAX);
        assert_eq!(f32_to_i32_sample(2.5), i32::MAX);
        assert_eq!(f32_to_i32_sample(-4.0), -i32::MAX);
        assert_eq!(f32_to_i32_sample(f32::NAN), 0);
        assert_eq!(f32_to_i32_sample(f32::INFINITY), 0);
        assert_eq!(f32_to_i32_sample(f32::NEG_INFINITY), 0);

        let half = f32_to_i32_sample(0.5);
        assert!(
            (half - (i32::MAX / 2)).abs() <= 1,
            "expected ~half i32::MAX, got {half}"
        );
        let neg_half = f32_to_i32_sample(-0.5);
        assert!(
            (neg_half + (i32::MAX / 2)).abs() <= 1,
            "expected ~-half i32::MAX, got {neg_half}"
        );
    }

    #[test]
    fn sample_rate_and_format_priorities_prefer_high_quality_stereo() {
        assert_eq!(select_preferred_sample_rate(44_100, 96_000), 48_000);
        assert_eq!(select_preferred_sample_rate(22_050, 44_100), 44_100);
        assert_eq!(select_preferred_sample_rate(96_000, 192_000), 96_000);
        assert!(is_supported_sample_format(SampleFormat::F32));
        assert!(is_supported_sample_format(SampleFormat::I32));
        assert!(is_supported_sample_format(SampleFormat::I16));
        assert!(is_supported_sample_format(SampleFormat::U16));
        assert!(format_priority(SampleFormat::F32) < format_priority(SampleFormat::I32));
        assert!(format_priority(SampleFormat::I32) < format_priority(SampleFormat::I16));
        assert!(channel_priority(2) < channel_priority(6));
        assert!(channel_priority(6) < channel_priority(1));
    }
}
