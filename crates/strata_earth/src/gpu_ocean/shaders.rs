/// WGSL compute kernels for 3-cascade JONSWAP+TMA+Hasselmann spectrum initialization,
/// dispersion time evolution, shared-memory radix-2 Stockham IFFT (N=128 & N=256),
/// Jacobian wave-folding foam + choppy displacement packing, and Toksvig/LEAN mip generation.
pub const OCEAN_FFT_COMPUTE_WGSL: &str = include_str!("shaders/ocean_fft_compute.wgsl");

/// Separate compute shader for 2×2 box-filtering Toksvig/LEAN slope variance mip levels.
pub const OCEAN_MIP_COMPUTE_WGSL: &str = include_str!("shaders/ocean_mip_compute.wgsl");

/// Dedicated Radial CDLOD Ocean Surface shader (~90 ALU fragment).
pub const OCEAN_SURFACE_WGSL: &str = include_str!("shaders/ocean_surface.wgsl");
