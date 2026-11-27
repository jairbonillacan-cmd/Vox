//! Real-time `cpal` (Windows WASAPI / OS default host) audio engine handle.
//!
//! Feeds a dedicated zero-allocation stereo synthesis callback ([`SynthState`]) over a bounded
//! lock-free [`crossbeam_channel::bounded`] command queue (`256` commands). When started in
//! headless mode or on hosts without an audio output device, [`AudioEngine::start`] cleanly
//! returns a silent no-op handle with zero errors or panics.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, Stream, StreamConfig};
use crossbeam_channel::{Receiver, Sender, bounded};
use vox_core::{AudioSettings, DimensionId, WeatherState};
use vox_voxel::SurfaceSoundKind;

use crate::AcousticEnvironment;
use crate::synth::{AudioCommand, COMMAND_QUEUE_CAPACITY, SynthState};

/// Thread-safe handle to the real-time Vox procedural audio engine.
pub struct AudioEngine {
    tx: Option<Sender<AudioCommand>>,
    active: Arc<AtomicBool>,
    shutdown_tx: Option<Sender<()>>,
    host_thread: Option<JoinHandle<()>>,
}

impl AudioEngine {
    /// Starts the real-time audio engine on the OS default output device (WASAPI on Windows).
    ///
    /// If `headless` is `true` OR no default audio output device/stream can be initialized,
    /// returns a silent no-op handle cleanly with `is_active() == false` and zero panics.
    pub fn start(headless: bool) -> Self {
        if headless {
            return Self::silent_noop();
        }

        let (cmd_tx, cmd_rx) = bounded::<AudioCommand>(COMMAND_QUEUE_CAPACITY);
        let (shutdown_tx, shutdown_rx) = bounded::<()>(1);
        let (ready_tx, ready_rx) = bounded::<bool>(1);
        let active = Arc::new(AtomicBool::new(false));
        let active_worker = Arc::clone(&active);

        let spawn_res = thread::Builder::new()
            .name("vox-audio-host".to_string())
            .spawn(move || {
                match start_output_stream(cmd_rx) {
                    Some(stream) => {
                        active_worker.store(true, Ordering::Release);
                        let _ = ready_tx.send(true);
                        // Keep the cpal::Stream alive until AudioEngine is dropped.
                        let _ = shutdown_rx.recv();
                        drop(stream);
                        active_worker.store(false, Ordering::Release);
                    }
                    None => {
                        active_worker.store(false, Ordering::Release);
                        let _ = ready_tx.send(false);
                    }
                }
            });

        let Ok(handle) = spawn_res else {
            return Self::silent_noop();
        };

        // Wait briefly for stream initialization so `is_active()` reflects reality immediately.
        let started = ready_rx
            .recv_timeout(Duration::from_secs(2))
            .unwrap_or(false);

        if !started {
            let _ = shutdown_tx.try_send(());
            let _ = handle.join();
            return Self::silent_noop();
        }

        Self {
            tx: Some(cmd_tx),
            active,
            shutdown_tx: Some(shutdown_tx),
            host_thread: Some(handle),
        }
    }

    fn silent_noop() -> Self {
        Self {
            tx: None,
            active: Arc::new(AtomicBool::new(false)),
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

    /// Updates master/music/sfx/ambient mix gains and mute state.
    pub fn set_settings(&self, settings: AudioSettings) {
        self.send_cmd(AudioCommand::SetSettings(settings));
    }

    /// Updates active dimension soundtrack, weather ambience, cave acoustics, and time of day.
    pub fn set_environment(
        &self,
        dim: DimensionId,
        weather: WeatherState,
        acoustic: AcousticEnvironment,
        time_of_day: f32,
    ) {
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

    /// Triggers a dimensional portal sweep SFX tailored to `target`.
    pub fn play_portal_travel(&self, target: DimensionId) {
        self.send_cmd(AudioCommand::PlayPortalTravel(target));
    }

    /// Triggers a rolling thunderclap SFX (`distance_01`: `0.0` overhead .. `1.0` distant).
    pub fn play_thunder(&self, distance_01: f32) {
        self.send_cmd(AudioCommand::PlayThunder { distance_01 });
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

fn start_output_stream(rx: Receiver<AudioCommand>) -> Option<Stream> {
    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let supported = device.default_output_config().ok()?;
    let sample_format = supported.sample_format();
    let config: StreamConfig = supported.into();

    let stream = match sample_format {
        SampleFormat::F32 => build_typed_stream::<f32>(&device, &config, rx).ok()?,
        SampleFormat::I16 => build_typed_stream::<i16>(&device, &config, rx).ok()?,
        SampleFormat::U16 => build_typed_stream::<u16>(&device, &config, rx).ok()?,
        _ => return None,
    };

    if stream.play().is_err() {
        return None;
    }
    Some(stream)
}

fn build_typed_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    rx: Receiver<AudioCommand>,
) -> Result<Stream, cpal::BuildStreamError>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = usize::from(config.channels);
    let sample_rate = config.sample_rate.0;
    // Allocate SynthState & its reverb buffers ONCE before entering the real-time audio callback.
    let mut synth = Box::new(SynthState::new(sample_rate));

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
                            *dst = T::from_sample(src);
                        }
                    }
                    1 => {
                        for (dst, lr) in out_chunk.iter_mut().zip(stereo_slice.as_chunks::<2>().0) {
                            *dst = T::from_sample(0.5 * (lr[0] + lr[1]));
                        }
                    }
                    _ => {
                        let zero = T::from_sample(0.0f32);
                        for (frame_dst, lr) in out_chunk
                            .chunks_exact_mut(channels)
                            .zip(stereo_slice.as_chunks::<2>().0)
                        {
                            frame_dst[0] = T::from_sample(lr[0]);
                            frame_dst[1] = T::from_sample(lr[1]);
                            for extra in &mut frame_dst[2..] {
                                *extra = zero;
                            }
                        }
                    }
                }
            }
        },
        |_err| {
            // Silently ignore device disconnect/underrun callbacks in real-time context.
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
        engine.play_portal_travel(DimensionId::Umbra);
        engine.play_thunder(0.25);
        assert!(!engine.is_active());
    }
}
