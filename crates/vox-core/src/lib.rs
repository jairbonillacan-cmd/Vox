use std::fmt;
use std::path::{Path, PathBuf};

use glam::{IVec3, Vec3};
use serde::{Deserialize, Serialize};

/// Coordenada global de voxel en 64 bits para soportar mundos gigantescos
/// sin pérdida de precisión flotante.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct WorldPos {
    pub x: i64,
    pub y: i64,
    pub z: i64,
}

impl WorldPos {
    pub const ZERO: Self = Self { x: 0, y: 0, z: 0 };

    #[inline]
    pub const fn new(x: i64, y: i64, z: i64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn as_vec3(self) -> Vec3 {
        Vec3::new(self.x as f32, self.y as f32, self.z as f32)
    }
}

/// Coordenada de chunk (cada chunk cubre 64×64×64 voxels).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct ChunkPos(pub IVec3);

impl ChunkPos {
    pub const ZERO: Self = Self(IVec3::ZERO);

    #[inline]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self(IVec3::new(x, y, z))
    }

    #[inline]
    pub fn from_world_pos(pos: WorldPos, chunk_size: i64) -> Self {
        Self::new(
            pos.x.div_euclid(chunk_size) as i32,
            pos.y.div_euclid(chunk_size) as i32,
            pos.z.div_euclid(chunk_size) as i32,
        )
    }
}

/// Rutas de datos portables del juego (evita dispersar archivos en %APPDATA% durante desarrollo).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortablePaths {
    pub root: PathBuf,
    pub saves: PathBuf,
    pub logs: PathBuf,
    pub config: PathBuf,
    pub packs: PathBuf,
}

impl PortablePaths {
    pub fn from_root(root: impl AsRef<Path>) -> Self {
        let root = root.as_ref().to_path_buf();
        Self {
            saves: root.join("saves"),
            logs: root.join("logs"),
            config: root.join("config"),
            packs: root.join("packs"),
            root,
        }
    }

    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.root)?;
        std::fs::create_dir_all(&self.saves)?;
        std::fs::create_dir_all(&self.logs)?;
        std::fs::create_dir_all(&self.config)?;
        std::fs::create_dir_all(&self.packs)?;
        Ok(())
    }
}

/// Configuración de simulación y rendimiento del motor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    pub tick_rate_hz: u32,
    pub render_distance_chunks: u32,
    pub lod_distance_km: f32,
    pub worker_threads: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            tick_rate_hz: 60,
            render_distance_chunks: 16,
            lod_distance_km: 4.0,
            worker_threads: 0, // 0 = auto (todos los hilos lógicos disponibles)
        }
    }
}

/// Catálogo completo de los 24 biomas de Vox Engine v2.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BiomeId {
    #[default]
    BirchWhisperForest = 0,
    GoldenAutumnWoodland = 1,
    AncientRedwoodCanopy = 2,
    MistyPineTaiga = 3,
    CherryBlossomSanctuary = 4,
    EmeraldBambooValley = 5,
    LushMossyJungle = 6,
    LavenderHighlandMeadows = 7,
    SunlitSavannaPlateau = 8,
    StratifiedRedCanyon = 9,
    GoldenSandDunes = 10,
    CoastalSeaArches = 11,
    TurquoiseCoralAtoll = 12,
    AlpineSnowPeaks = 13,
    FrozenIceSpires = 14,
    VolcanicBasaltCaldera = 15,
    ObsidianAshWastes = 16,
    BioluminescentMushroomForest = 17,
    CrystalKarstHighlands = 18,
    SunkenCypressSwamp = 19,
    ChalkWhiteCliffs = 20,
    ShatteredSkyPillars = 21,
    AncientAqueductValley = 22,
    BioluminescentAbyssGrotto = 23,
}

impl BiomeId {
    pub const COUNT: usize = 24;

    pub const ALL: [BiomeId; 24] = [
        Self::BirchWhisperForest,
        Self::GoldenAutumnWoodland,
        Self::AncientRedwoodCanopy,
        Self::MistyPineTaiga,
        Self::CherryBlossomSanctuary,
        Self::EmeraldBambooValley,
        Self::LushMossyJungle,
        Self::LavenderHighlandMeadows,
        Self::SunlitSavannaPlateau,
        Self::StratifiedRedCanyon,
        Self::GoldenSandDunes,
        Self::CoastalSeaArches,
        Self::TurquoiseCoralAtoll,
        Self::AlpineSnowPeaks,
        Self::FrozenIceSpires,
        Self::VolcanicBasaltCaldera,
        Self::ObsidianAshWastes,
        Self::BioluminescentMushroomForest,
        Self::CrystalKarstHighlands,
        Self::SunkenCypressSwamp,
        Self::ChalkWhiteCliffs,
        Self::ShatteredSkyPillars,
        Self::AncientAqueductValley,
        Self::BioluminescentAbyssGrotto,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::BirchWhisperForest => "birch_whisper_forest",
            Self::GoldenAutumnWoodland => "golden_autumn_woodland",
            Self::AncientRedwoodCanopy => "ancient_redwood_canopy",
            Self::MistyPineTaiga => "misty_pine_taiga",
            Self::CherryBlossomSanctuary => "cherry_blossom_sanctuary",
            Self::EmeraldBambooValley => "emerald_bamboo_valley",
            Self::LushMossyJungle => "lush_mossy_jungle",
            Self::LavenderHighlandMeadows => "lavender_highland_meadows",
            Self::SunlitSavannaPlateau => "sunlit_savanna_plateau",
            Self::StratifiedRedCanyon => "stratified_red_canyon",
            Self::GoldenSandDunes => "golden_sand_dunes",
            Self::CoastalSeaArches => "coastal_sea_arches",
            Self::TurquoiseCoralAtoll => "turquoise_coral_atoll",
            Self::AlpineSnowPeaks => "alpine_snow_peaks",
            Self::FrozenIceSpires => "frozen_ice_spires",
            Self::VolcanicBasaltCaldera => "volcanic_basalt_caldera",
            Self::ObsidianAshWastes => "obsidian_ash_wastes",
            Self::BioluminescentMushroomForest => "bioluminescent_mushroom_forest",
            Self::CrystalKarstHighlands => "crystal_karst_highlands",
            Self::SunkenCypressSwamp => "sunken_cypress_swamp",
            Self::ChalkWhiteCliffs => "chalk_white_cliffs",
            Self::ShatteredSkyPillars => "shattered_sky_pillars",
            Self::AncientAqueductValley => "ancient_aqueduct_valley",
            Self::BioluminescentAbyssGrotto => "bioluminescent_abyss_grotto",
        }
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        let normalized = slug.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        Self::ALL.into_iter().find(|b| b.slug() == normalized)
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::BirchWhisperForest => "Birch Whisper Forest",
            Self::GoldenAutumnWoodland => "Golden Autumn Woodland",
            Self::AncientRedwoodCanopy => "Ancient Redwood Canopy",
            Self::MistyPineTaiga => "Misty Pine Taiga",
            Self::CherryBlossomSanctuary => "Cherry Blossom Sanctuary",
            Self::EmeraldBambooValley => "Emerald Bamboo Valley",
            Self::LushMossyJungle => "Lush Mossy Jungle",
            Self::LavenderHighlandMeadows => "Lavender Highland Meadows",
            Self::SunlitSavannaPlateau => "Sunlit Savanna Plateau",
            Self::StratifiedRedCanyon => "Stratified Red Canyon",
            Self::GoldenSandDunes => "Golden Sand Dunes",
            Self::CoastalSeaArches => "Coastal Sea Arches",
            Self::TurquoiseCoralAtoll => "Turquoise Coral Atoll",
            Self::AlpineSnowPeaks => "Alpine Snow Peaks",
            Self::FrozenIceSpires => "Frozen Ice Spires",
            Self::VolcanicBasaltCaldera => "Volcanic Basalt Caldera",
            Self::ObsidianAshWastes => "Obsidian Ash Wastes",
            Self::BioluminescentMushroomForest => "Bioluminescent Mushroom Forest",
            Self::CrystalKarstHighlands => "Crystal Karst Highlands",
            Self::SunkenCypressSwamp => "Sunken Cypress Swamp",
            Self::ChalkWhiteCliffs => "Chalk White Cliffs",
            Self::ShatteredSkyPillars => "Shattered Sky Pillars",
            Self::AncientAqueductValley => "Ancient Aqueduct Valley",
            Self::BioluminescentAbyssGrotto => "Bioluminescent Abyss Grotto",
        }
    }

    pub const fn category(self) -> &'static str {
        match self {
            Self::BirchWhisperForest
            | Self::GoldenAutumnWoodland
            | Self::AncientRedwoodCanopy
            | Self::MistyPineTaiga
            | Self::CherryBlossomSanctuary
            | Self::EmeraldBambooValley
            | Self::LushMossyJungle => "Forest",
            Self::LavenderHighlandMeadows | Self::SunlitSavannaPlateau => "Highland",
            Self::StratifiedRedCanyon | Self::GoldenSandDunes => "Arid",
            Self::CoastalSeaArches | Self::TurquoiseCoralAtoll | Self::ChalkWhiteCliffs => "Coastal",
            Self::AlpineSnowPeaks | Self::FrozenIceSpires => "Frozen",
            Self::VolcanicBasaltCaldera | Self::ObsidianAshWastes => "Volcanic",
            Self::BioluminescentMushroomForest
            | Self::CrystalKarstHighlands
            | Self::SunkenCypressSwamp => "Mystic",
            Self::ShatteredSkyPillars | Self::AncientAqueductValley => "Monumental",
            Self::BioluminescentAbyssGrotto => "Subterranean",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::BirchWhisperForest => {
                "Sunlit groves of tall white birches, blue wildflowers, and golden clearings."
            }
            Self::GoldenAutumnWoodland => {
                "Amber and crimson canopies over warm woodland clearings."
            }
            Self::AncientRedwoodCanopy => {
                "Towering 35-50 block redwoods with buttressed roots and forest ferns."
            }
            Self::MistyPineTaiga => {
                "Tiered evergreens, podzol earth, mossy boulders, and cool mountain mist."
            }
            Self::CherryBlossomSanctuary => {
                "Pink cherry groves on gentle terraced hillsides and tranquil ponds."
            }
            Self::EmeraldBambooValley => {
                "Stepped valleys dense with towering emerald bamboo stalks."
            }
            Self::LushMossyJungle => {
                "Dense tropical canopy with giant trees, creeping moss, and overgrown ruins."
            }
            Self::LavenderHighlandMeadows => {
                "Rolling highland hills carpeted in violet lavender and tall grass."
            }
            Self::SunlitSavannaPlateau => {
                "Flat sunlit mesas dotted with wide-crowned acacias and golden grass."
            }
            Self::StratifiedRedCanyon => {
                "Deep canyons carved through red, orange, and ochre terracotta strata."
            }
            Self::GoldenSandDunes => {
                "Wind-sculpted golden dunes with palm oases and ancient desert obelisks."
            }
            Self::CoastalSeaArches => {
                "Slate sea cliffs, natural ocean arches, and rocky coastal islets."
            }
            Self::TurquoiseCoralAtoll => {
                "White sand atolls ringing vivid coral reefs beneath crystal-clear lagoons."
            }
            Self::AlpineSnowPeaks => {
                "Jagged snow-capped ridges, dark slate crags, and high glacial basins."
            }
            Self::FrozenIceSpires => {
                "Subzero tundra studded with jagged spires of translucent glacial ice."
            }
            Self::VolcanicBasaltCaldera => {
                "Hexagonal Voronoi basalt columns, ash slopes, and glowing magma pools."
            }
            Self::ObsidianAshWastes => {
                "Stark obsidian badlands fractured by incandescent volcanic fissures."
            }
            Self::BioluminescentMushroomForest => {
                "Giant cyan and magenta mushrooms illuminating a mystical twilight grove."
            }
            Self::CrystalKarstHighlands => {
                "Limestone karst towers with open sinkholes into glowing amethyst caverns."
            }
            Self::SunkenCypressSwamp => {
                "Rooted cypress trees rising from dark lily-covered waters and dim lanterns."
            }
            Self::ChalkWhiteCliffs => {
                "Dramatic white chalk bluffs crowned with windswept emerald meadows."
            }
            Self::ShatteredSkyPillars => {
                "Monumental stone spires linked by natural rock bridges and hanging flora."
            }
            Self::AncientAqueductValley => {
                "Sweeping river valleys spanned by weathered multi-arch stone aqueducts."
            }
            Self::BioluminescentAbyssGrotto => {
                "Deep underground caverns with angular rock vaults, lakes, and glowing colonies."
            }
        }
    }
}

impl fmt::Display for BiomeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

/// Dimensiones jugables de Vox Engine v4.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DimensionId {
    #[default]
    Overworld = 0,
    Aetherium = 1,
    Umbra = 2,
}

impl DimensionId {
    pub const COUNT: usize = 3;

    pub const ALL: [DimensionId; 3] = [Self::Overworld, Self::Aetherium, Self::Umbra];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Overworld => "overworld",
            Self::Aetherium => "aetherium",
            Self::Umbra => "umbra",
        }
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        let normalized = slug.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        Self::ALL.into_iter().find(|d| d.slug() == normalized)
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Overworld => "Overworld",
            Self::Aetherium => "Aetherium",
            Self::Umbra => "Umbra",
        }
    }

    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::Overworld => "Monumental 24-Biome World",
            Self::Aetherium => "Floating Sky Islands",
            Self::Umbra => "Volcanic & Bioluminescent Underrealm",
        }
    }

    #[inline]
    pub const fn gravity_scale(self) -> f32 {
        match self {
            Self::Overworld => 1.0,
            Self::Aetherium => 0.65,
            Self::Umbra => 1.0,
        }
    }

    #[inline]
    pub const fn y_range(self) -> (i64, i64) {
        match self {
            Self::Overworld => (-256, 320),
            Self::Aetherium => (-64, 256),
            Self::Umbra => (-128, 192),
        }
    }

    #[inline]
    pub const fn chunk_y_range(self) -> (i32, i32) {
        match self {
            Self::Overworld => (-4, 4),
            Self::Aetherium => (-1, 3),
            Self::Umbra => (-2, 2),
        }
    }
}

impl fmt::Display for DimensionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

/// Estados climáticos dinámicos de Vox Engine v4.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum WeatherKind {
    #[default]
    Clear = 0,
    Overcast = 1,
    Rain = 2,
    Thunderstorm = 3,
    Snow = 4,
    Sandstorm = 5,
}

impl WeatherKind {
    pub const COUNT: usize = 6;

    pub const ALL: [WeatherKind; 6] = [
        Self::Clear,
        Self::Overcast,
        Self::Rain,
        Self::Thunderstorm,
        Self::Snow,
        Self::Sandstorm,
    ];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::Overcast => "overcast",
            Self::Rain => "rain",
            Self::Thunderstorm => "thunderstorm",
            Self::Snow => "snow",
            Self::Sandstorm => "sandstorm",
        }
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        let normalized = slug.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        Self::ALL.into_iter().find(|w| w.slug() == normalized)
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Clear => "Despejado",
            Self::Overcast => "Nublado",
            Self::Rain => "Lluvia",
            Self::Thunderstorm => "Tormenta",
            Self::Snow => "Nieve",
            Self::Sandstorm => "Tormenta de Arena",
        }
    }

    #[inline]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

impl fmt::Display for WeatherKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

/// Estado instantáneo interpolado del sistema meteorológico compartido entre simulación, audio y GPU.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WeatherState {
    pub kind: WeatherKind,
    /// Intensidad meteorológica general (`0.0..=1.0`).
    pub intensity: f32,
    /// Humedad acumulada en superficies PBR (`0.0..=1.0`).
    pub wetness: f32,
    /// Pulso instantáneo de relámpago (`0.0..=1.0`).
    pub lightning_flash: f32,
    /// Fuerza del viento afectando follaje, nubes y partículas (`0.0..=2.0`).
    pub wind_strength: f32,
    /// Densidad atmosférica de niebla climática (`0.0..=1.0`).
    pub fog_density: f32,
}

impl Default for WeatherState {
    fn default() -> Self {
        Self {
            kind: WeatherKind::Clear,
            intensity: 0.0,
            wetness: 0.0,
            lightning_flash: 0.0,
            wind_strength: 0.35,
            fog_density: 0.0,
        }
    }
}

impl WeatherState {
    pub fn sanitized(mut self) -> Self {
        self.intensity = sanitize_f32(self.intensity, 0.0, 0.0, 1.0);
        self.wetness = sanitize_f32(self.wetness, 0.0, 0.0, 1.0);
        self.lightning_flash = sanitize_f32(self.lightning_flash, 0.0, 0.0, 1.0);
        self.wind_strength = sanitize_f32(self.wind_strength, 0.35, 0.0, 2.0);
        self.fog_density = sanitize_f32(self.fog_density, 0.0, 0.0, 1.0);
        self
    }
}

/// Ajustes de mezcla de audio persistentes (`settings.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioSettings {
    pub master_volume: f32,
    pub music_volume: f32,
    pub sfx_volume: f32,
    pub ambient_volume: f32,
    pub muted: bool,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            master_volume: 0.75,
            music_volume: 0.55,
            sfx_volume: 0.85,
            ambient_volume: 0.70,
            muted: false,
        }
    }
}

impl AudioSettings {
    pub fn sanitized(mut self) -> Self {
        let def = Self::default();
        self.master_volume = sanitize_f32(self.master_volume, def.master_volume, 0.0, 1.0);
        self.music_volume = sanitize_f32(self.music_volume, def.music_volume, 0.0, 1.0);
        self.sfx_volume = sanitize_f32(self.sfx_volume, def.sfx_volume, 0.0, 1.0);
        self.ambient_volume = sanitize_f32(self.ambient_volume, def.ambient_volume, 0.0, 1.0);
        self
    }
}

/// Perfilado por etapas en microsegundos (CPU + GPU timestamp queries) para el HUD F3.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameStageTimings {
    pub sim_physics_us: u32,
    pub mobs_ai_us: u32,
    pub chunk_stream_us: u32,
    pub brickmap_us: u32,
    pub gpu_shadow_rtgi_us: u32,
    pub gpu_opaque_us: u32,
    pub gpu_water_fx_us: u32,
    pub gpu_post_ui_us: u32,
    pub gpu_total_us: u32,
    pub gpu_timestamps_supported: bool,
}

#[inline]
fn sanitize_f32(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

/// Presets gráficos preconfigurados para el menú ESC y el Launcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GraphicsPreset {
    Low,
    Medium,
    #[default]
    High,
    Ultra,
    Extreme,
}

impl GraphicsPreset {
    pub const ALL: [GraphicsPreset; 5] = [
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Ultra,
        Self::Extreme,
    ];

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
            Self::Extreme => "Extreme (RX 9060 XT)",
        }
    }
}

/// Nivel de detalle del shader de agua (absorción Beer-Lambert, refracción y espuma).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum WaterQuality {
    Low,
    Medium,
    #[default]
    High,
}

impl WaterQuality {
    pub const ALL: [WaterQuality; 3] = [Self::Low, Self::Medium, Self::High];

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
        }
    }

    #[inline]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Low => 0,
            Self::Medium => 1,
            Self::High => 2,
        }
    }
}

/// Ajustes gráficos compartidos entre `vox-launcher`, `vox-render`, `vox-ui` y `vox-client`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphicsSettings {
    pub preset: GraphicsPreset,
    /// Radio de chunks visibles (`4..=14`).
    pub render_distance_chunks: u32,
    /// Muestras MSAA (`1`, `2`, o `4`).
    pub msaa_samples: u32,
    /// Sombras solares ray-traced DDA contra `GpuBrickmap`.
    pub rt_sun_shadows: bool,
    /// Pasos máximos DDA para sombras solares.
    pub rt_shadow_steps: u32,
    /// Iluminación global indirecta mediante World-Space Cached Light Probes.
    pub probe_gi_enabled: bool,
    /// Presupuesto de Light Probes actualizadas por frame.
    pub probe_updates_per_frame: u32,
    /// Intensidad de bloom físico (`0.0..=1.5`).
    pub bloom_intensity: f32,
    /// Calidad del pase refractivo de agua.
    pub water_quality: WaterQuality,
    /// Sombras proyectadas por las nubes macro 16×16.
    pub cloud_shadows: bool,
    /// Sincronización vertical.
    pub vsync: bool,
    /// Límite de FPS (`0` = sin límite).
    pub fps_limit: u32,
    /// Factor de resolución interna (`0.5..=1.5`).
    pub render_scale: f32,
    /// Campo de visión vertical en grados (`45.0..=115.0`).
    pub fov_deg: f32,
    /// Hora del día en horas (`0.0..24.0`, donde `7.5` = mañana dorada, `12.0` = mediodía).
    pub time_of_day: f32,
    /// Avance automático suave del ciclo día/noche.
    pub auto_day_cycle: bool,
    /// Evolución meteorológica automática según bioma y tiempo.
    pub weather_auto: bool,
    /// Clima forzado manualmente (`None` = automático).
    pub weather_override: Option<WeatherKind>,
    /// Rayos crepusculares volumétricos (god-rays) en espacio de pantalla/cielo.
    pub volumetric_godrays: bool,
    /// Realce adaptativo de nitidez post-AA (TAA/CAS sharpen).
    pub taa_sharpen: bool,
}

impl GraphicsSettings {
    pub fn from_preset(preset: GraphicsPreset) -> Self {
        match preset {
            GraphicsPreset::Low => Self {
                preset,
                render_distance_chunks: 5,
                msaa_samples: 1,
                rt_sun_shadows: false,
                rt_shadow_steps: 48,
                probe_gi_enabled: false,
                probe_updates_per_frame: 32,
                bloom_intensity: 0.0,
                water_quality: WaterQuality::Low,
                cloud_shadows: false,
                vsync: false,
                fps_limit: 0,
                render_scale: 0.85,
                fov_deg: 72.0,
                time_of_day: 7.5,
                auto_day_cycle: true,
                weather_auto: true,
                weather_override: None,
                volumetric_godrays: false,
                taa_sharpen: false,
            },
            GraphicsPreset::Medium => Self {
                preset,
                render_distance_chunks: 7,
                msaa_samples: 2,
                rt_sun_shadows: true,
                rt_shadow_steps: 96,
                probe_gi_enabled: true,
                probe_updates_per_frame: 64,
                bloom_intensity: 0.25,
                water_quality: WaterQuality::Medium,
                cloud_shadows: true,
                vsync: false,
                fps_limit: 0,
                render_scale: 1.0,
                fov_deg: 72.0,
                time_of_day: 7.5,
                auto_day_cycle: true,
                weather_auto: true,
                weather_override: None,
                volumetric_godrays: true,
                taa_sharpen: true,
            },
            GraphicsPreset::High => Self {
                preset,
                render_distance_chunks: 9,
                msaa_samples: 4,
                rt_sun_shadows: true,
                rt_shadow_steps: 128,
                probe_gi_enabled: true,
                probe_updates_per_frame: 128,
                bloom_intensity: 0.30,
                water_quality: WaterQuality::High,
                cloud_shadows: true,
                vsync: false,
                fps_limit: 0,
                render_scale: 1.0,
                fov_deg: 72.0,
                time_of_day: 7.5,
                auto_day_cycle: true,
                weather_auto: true,
                weather_override: None,
                volumetric_godrays: true,
                taa_sharpen: true,
            },
            GraphicsPreset::Ultra => Self {
                preset,
                render_distance_chunks: 11,
                msaa_samples: 4,
                rt_sun_shadows: true,
                rt_shadow_steps: 192,
                probe_gi_enabled: true,
                probe_updates_per_frame: 192,
                bloom_intensity: 0.35,
                water_quality: WaterQuality::High,
                cloud_shadows: true,
                vsync: false,
                fps_limit: 0,
                render_scale: 1.0,
                fov_deg: 72.0,
                time_of_day: 7.5,
                auto_day_cycle: true,
                weather_auto: true,
                weather_override: None,
                volumetric_godrays: true,
                taa_sharpen: true,
            },
            GraphicsPreset::Extreme => Self {
                preset,
                render_distance_chunks: 14,
                msaa_samples: 4,
                rt_sun_shadows: true,
                rt_shadow_steps: 256,
                probe_gi_enabled: true,
                probe_updates_per_frame: 256,
                bloom_intensity: 0.40,
                water_quality: WaterQuality::High,
                cloud_shadows: true,
                vsync: false,
                fps_limit: 0,
                render_scale: 1.0,
                fov_deg: 72.0,
                time_of_day: 7.5,
                auto_day_cycle: true,
                weather_auto: true,
                weather_override: None,
                volumetric_godrays: true,
                taa_sharpen: true,
            },
        }
    }

    /// Normaliza todos los rangos para evitar valores fuera de límites de GPU.
    pub fn sanitized(mut self) -> Self {
        let fallback = Self::from_preset(self.preset);
        self.render_distance_chunks = self.render_distance_chunks.clamp(4, 14);
        self.msaa_samples = match self.msaa_samples {
            0..=1 => 1,
            2..=3 => 2,
            _ => 4,
        };
        self.rt_shadow_steps = self.rt_shadow_steps.clamp(16, 384);
        self.probe_updates_per_frame = self.probe_updates_per_frame.clamp(16, 512);
        self.bloom_intensity =
            sanitize_f32(self.bloom_intensity, fallback.bloom_intensity, 0.0, 1.5);
        self.render_scale = sanitize_f32(self.render_scale, fallback.render_scale, 0.5, 1.5);
        self.fov_deg = sanitize_f32(self.fov_deg, fallback.fov_deg, 45.0, 115.0);
        self.time_of_day = if self.time_of_day.is_finite() {
            self.time_of_day.rem_euclid(24.0)
        } else {
            fallback.time_of_day
        };
        self
    }
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self::from_preset(GraphicsPreset::High)
    }
}

/// Ajustes de jugabilidad, controles y HUD.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GameplaySettings {
    pub mouse_sensitivity: f32,
    pub invert_y: bool,
    pub start_in_walk_mode: bool,
    pub show_debug_hud: bool,
}

impl GameplaySettings {
    pub fn sanitized(mut self) -> Self {
        self.mouse_sensitivity = sanitize_f32(self.mouse_sensitivity, 1.0, 0.1, 5.0);
        self
    }
}

impl Default for GameplaySettings {
    fn default() -> Self {
        Self {
            mouse_sensitivity: 1.0,
            invert_y: false,
            start_in_walk_mode: true,
            show_debug_hud: false,
        }
    }
}

/// Configuración persistente unificada guardada en `.vox-data/config/settings.toml`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GameSettings {
    pub graphics: GraphicsSettings,
    pub gameplay: GameplaySettings,
    pub audio: AudioSettings,
}

impl GameSettings {
    pub fn default_settings_path(paths: &PortablePaths) -> PathBuf {
        paths.config.join("settings.toml")
    }

    pub fn sanitized(self) -> Self {
        Self {
            graphics: self.graphics.sanitized(),
            gameplay: self.gameplay.sanitized(),
            audio: self.audio.sanitized(),
        }
    }

    pub fn load_or_default(path: impl AsRef<Path>) -> Self {
        use std::io::Read;
        const MAX_SETTINGS_FILE_BYTES: usize = 256 * 1024;

        let Ok(file) = std::fs::File::open(path.as_ref()) else {
            return Self::default();
        };
        let Ok(meta) = file.metadata() else {
            return Self::default();
        };
        if !meta.is_file() || meta.len() > MAX_SETTINGS_FILE_BYTES as u64 {
            return Self::default();
        }

        let mut bytes = Vec::with_capacity((meta.len() as usize).min(MAX_SETTINGS_FILE_BYTES));
        if file
            .take((MAX_SETTINGS_FILE_BYTES as u64) + 1)
            .read_to_end(&mut bytes)
            .is_err()
            || bytes.len() > MAX_SETTINGS_FILE_BYTES
        {
            return Self::default();
        }
        let Ok(raw) = String::from_utf8(bytes) else {
            return Self::default();
        };
        toml::from_str::<Self>(&raw)
            .map(Self::sanitized)
            .unwrap_or_default()
    }

    pub fn save(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let serialized = toml::to_string_pretty(self).map_err(std::io::Error::other)?;
        std::fs::write(path, serialized)
    }
}

/// Parámetros de lanzamiento de un mundo compartidos entre `vox-launcher` y `vox-client`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldLaunchArgs {
    pub profile_name: String,
    pub world_name: String,
    pub seed: u64,
    pub start_biome: Option<BiomeId>,
    pub start_dimension: DimensionId,
}

impl Default for WorldLaunchArgs {
    fn default() -> Self {
        Self {
            profile_name: "High".to_string(),
            world_name: "vox-world".to_string(),
            seed: 2026,
            start_biome: None,
            start_dimension: DimensionId::Overworld,
        }
    }
}

impl WorldLaunchArgs {
    /// Convierte los argumentos de lanzamiento a flags CLI para `vox-client`.
    pub fn to_cli_args(&self) -> Vec<String> {
        let mut args = vec![
            "--profile".to_string(),
            self.profile_name.clone(),
            "--world".to_string(),
            self.world_name.clone(),
            "--seed".to_string(),
            self.seed.to_string(),
        ];
        if let Some(biome) = self.start_biome {
            args.push("--biome".to_string());
            args.push(biome.slug().to_string());
        }
        if self.start_dimension != DimensionId::Overworld {
            args.push("--dimension".to_string());
            args.push(self.start_dimension.slug().to_string());
        }
        args
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn biome_catalog_has_24_unique_biomes_with_slug_roundtrip() {
        assert_eq!(BiomeId::ALL.len(), 24);
        assert_eq!(BiomeId::COUNT, 24);

        let mut slugs = HashSet::new();
        for (i, biome) in BiomeId::ALL.into_iter().enumerate() {
            assert_eq!(biome.index(), i);
            let slug = biome.slug();
            assert!(!slug.is_empty());
            assert!(slugs.insert(slug), "duplicate biome slug: {slug}");
            assert_eq!(BiomeId::from_slug(slug), Some(biome));
            assert_eq!(
                BiomeId::from_slug(&slug.replace('_', "-").to_ascii_uppercase()),
                Some(biome)
            );
            assert!(!biome.display_name().is_empty());
            assert!(!biome.category().is_empty());
            assert!(!biome.description().is_empty());
        }
        assert_eq!(BiomeId::from_slug("nonexistent_biome"), None);
    }

    #[test]
    fn graphics_presets_and_sanitization_work() {
        for preset in GraphicsPreset::ALL {
            let cfg = GraphicsSettings::from_preset(preset);
            assert_eq!(cfg.preset, preset);
            assert!((4..=14).contains(&cfg.render_distance_chunks));
            assert!(matches!(cfg.msaa_samples, 1 | 2 | 4));
            assert!(!preset.display_name().is_empty());
        }

        let dirty = GraphicsSettings {
            render_distance_chunks: 99,
            msaa_samples: 3,
            rt_shadow_steps: 2,
            probe_updates_per_frame: 9999,
            bloom_intensity: -2.0,
            render_scale: 4.0,
            fov_deg: 200.0,
            time_of_day: 27.5,
            ..GraphicsSettings::default()
        }
        .sanitized();

        assert_eq!(dirty.render_distance_chunks, 14);
        assert_eq!(dirty.msaa_samples, 2);
        assert_eq!(dirty.rt_shadow_steps, 16);
        assert_eq!(dirty.probe_updates_per_frame, 512);
        assert_eq!(dirty.bloom_intensity, 0.0);
        assert_eq!(dirty.render_scale, 1.5);
        assert_eq!(dirty.fov_deg, 115.0);
        assert!((dirty.time_of_day - 3.5).abs() < 1e-5);
    }

    #[test]
    fn game_settings_save_and_load_roundtrip() {
        let tmp_root = std::env::temp_dir().join(format!(
            "vox_core_settings_test_{}",
            std::process::id()
        ));
        let paths = PortablePaths::from_root(&tmp_root);
        let settings_path = GameSettings::default_settings_path(&paths);

        // Missing file falls back to defaults (with walk mode enabled).
        let default_loaded = GameSettings::load_or_default(&settings_path);
        assert!(default_loaded.gameplay.start_in_walk_mode);
        assert_eq!(default_loaded.graphics.preset, GraphicsPreset::High);

        let custom = GameSettings {
            graphics: GraphicsSettings {
                preset: GraphicsPreset::Ultra,
                render_distance_chunks: 12,
                msaa_samples: 4,
                time_of_day: 16.25,
                auto_day_cycle: false,
                ..GraphicsSettings::from_preset(GraphicsPreset::Ultra)
            },
            gameplay: GameplaySettings {
                mouse_sensitivity: 1.4,
                invert_y: true,
                start_in_walk_mode: false,
                show_debug_hud: true,
            },
            audio: AudioSettings {
                master_volume: 0.65,
                music_volume: 0.40,
                sfx_volume: 0.90,
                ambient_volume: 0.60,
                muted: false,
            },
        };

        custom.save(&settings_path).expect("save settings.toml");
        let reloaded = GameSettings::load_or_default(&settings_path);
        assert_eq!(reloaded, custom);

        // Oversized settings.toml (> 256 KiB) falls back cleanly to defaults.
        let huge = vec![b' '; 256 * 1024 + 64];
        std::fs::write(&settings_path, huge).expect("write oversized settings");
        assert_eq!(
            GameSettings::load_or_default(&settings_path),
            GameSettings::default()
        );

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn world_launch_args_formats_cli_flags() {
        let args = WorldLaunchArgs {
            profile_name: "Ultra".to_string(),
            world_name: "emerald_valley".to_string(),
            seed: 98765,
            start_biome: Some(BiomeId::CherryBlossomSanctuary),
            start_dimension: DimensionId::Overworld,
        };
        assert_eq!(
            args.to_cli_args(),
            vec![
                "--profile",
                "Ultra",
                "--world",
                "emerald_valley",
                "--seed",
                "98765",
                "--biome",
                "cherry_blossom_sanctuary",
            ]
        );

        let aether_args = WorldLaunchArgs {
            start_dimension: DimensionId::Aetherium,
            ..args
        };
        assert_eq!(
            aether_args.to_cli_args(),
            vec![
                "--profile",
                "Ultra",
                "--world",
                "emerald_valley",
                "--seed",
                "98765",
                "--biome",
                "cherry_blossom_sanctuary",
                "--dimension",
                "aetherium",
            ]
        );
    }

    #[test]
    fn dimensions_weather_audio_and_timings_contracts_work() {
        assert_eq!(DimensionId::COUNT, 3);
        assert_eq!(DimensionId::ALL.len(), 3);
        for (i, dim) in DimensionId::ALL.into_iter().enumerate() {
            assert_eq!(dim.index(), i);
            assert_eq!(DimensionId::from_slug(dim.slug()), Some(dim));
            assert_eq!(
                DimensionId::from_slug(&dim.slug().to_ascii_uppercase()),
                Some(dim)
            );
            assert!(!dim.display_name().is_empty());
            assert!(!dim.subtitle().is_empty());
            assert!(dim.gravity_scale() > 0.0);
            let (y0, y1) = dim.y_range();
            assert!(y0 < y1);
            let (cy0, cy1) = dim.chunk_y_range();
            assert!(cy0 < cy1);
        }
        assert_eq!(DimensionId::Overworld.gravity_scale(), 1.0);
        assert_eq!(DimensionId::Aetherium.gravity_scale(), 0.65);
        assert_eq!(DimensionId::Umbra.y_range(), (-128, 192));

        assert_eq!(WeatherKind::ALL.len(), 6);
        for (i, w) in WeatherKind::ALL.into_iter().enumerate() {
            assert_eq!(w.as_u32(), i as u32);
            assert_eq!(WeatherKind::from_slug(w.slug()), Some(w));
            assert!(!w.display_name().is_empty());
            assert_eq!(format!("{w}"), w.display_name());
        }

        let ws = WeatherState::default();
        assert_eq!(ws.kind, WeatherKind::Clear);
        assert!((ws.wind_strength - 0.35).abs() < 1e-6);

        let dirty_audio = AudioSettings {
            master_volume: f32::NAN,
            music_volume: -1.0,
            sfx_volume: 4.5,
            ambient_volume: f32::INFINITY,
            muted: true,
        }
        .sanitized();
        assert_eq!(dirty_audio.master_volume, AudioSettings::default().master_volume);
        assert_eq!(dirty_audio.music_volume, 0.0);
        assert_eq!(dirty_audio.sfx_volume, 1.0);
        assert_eq!(dirty_audio.ambient_volume, AudioSettings::default().ambient_volume);
        assert!(dirty_audio.muted);

        // Legacy TOML without [audio] or v4 graphics fields must still deserialize cleanly.
        let legacy_toml = r#"
[graphics]
preset = "Medium"
render_distance_chunks = 7

[gameplay]
mouse_sensitivity = 1.25
"#;
        let parsed: GameSettings = toml::from_str(legacy_toml).expect("parse legacy settings");
        assert_eq!(parsed.graphics.preset, GraphicsPreset::Medium);
        assert!(parsed.graphics.weather_auto);
        assert_eq!(parsed.graphics.weather_override, None);
        assert_eq!(parsed.audio, AudioSettings::default());

        let low = GraphicsSettings::from_preset(GraphicsPreset::Low);
        assert!(!low.volumetric_godrays);
        assert!(!low.taa_sharpen);
        let med = GraphicsSettings::from_preset(GraphicsPreset::Medium);
        assert!(med.volumetric_godrays);
        assert!(med.taa_sharpen);

        let timings = FrameStageTimings::default();
        assert_eq!(timings.gpu_total_us, 0);
        assert!(!timings.gpu_timestamps_supported);
    }
}
