const TAU: f32 = 6.28318530718;

struct SplashSimParams {
    // x = max_particles, y = emitter_count, z = frame_index_lo, w = reset_all (0/1)
    counts: vec4<u32>,
    // x = dt_s, y = time_s, z = wind_speed_mps, w = swell_omega
    timing: vec4<f32>,
    // xyz = wind_vel_ecef (m/s), w = 0
    wind_ecef: vec4<f32>,
    // xyz = anchor_up_ecef, w = 0
    up_ecef: vec4<f32>,
};

struct GpuCliffEmitter {
    // xyz = pos relative to relief anchor ECEF (m), w = cliff_height_m
    pos_height: vec4<f32>,
    // xyz = seaward horizontal unit dir in ECEF, w = steepness (0..1)
    seaward_steep: vec4<f32>,
    // xyz = tangent horizontal unit dir in ECEF, w = wave_exposure (0..1)
    tangent_exp: vec4<f32>,
    // x = phase_seed (0..1), yzw = reserved
    misc: vec4<f32>,
};

struct SplashParticle {
    // xyz = pos relative to relief anchor ECEF (m), w = age_s
    pos_age: vec4<f32>,
    // xyz = vel (m/s), w = max_life_s (<= 0 means dead)
    vel_life: vec4<f32>,
    // x = base_size_m, y = kind (0 = dense jet, 1 = spray mist), z = seed, w = intensity
    pmeta: vec4<f32>,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> sim: SplashSimParams;
@group(0) @binding(1) var<storage, read> emitters: array<GpuCliffEmitter>;
@group(0) @binding(2) var<storage, read_write> particles: array<SplashParticle>;
@group(0) @binding(3) var<storage, read_write> live_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> indirect: DrawIndirectArgs;

fn hash_u32(v_in: u32) -> u32 {
    var v = v_in;
    v ^= v >> 16u;
    v *= 0x7feb352du;
    v ^= v >> 15u;
    v *= 0x846ca68bu;
    v ^= v >> 16u;
    return v;
}

fn rand01(seed: u32) -> f32 {
    return f32(hash_u32(seed) & 0x00ffffffu) / 16777216.0;
}

@compute @workgroup_size(1, 1, 1)
fn cs_reset_indirect() {
    indirect.vertex_count = 6u;
    atomicStore(&indirect.instance_count, 0u);
    indirect.first_vertex = 0u;
    indirect.first_instance = 0u;
}

@compute @workgroup_size(128, 1, 1)
fn cs_simulate_cliff_splashes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= sim.counts.x {
        return;
    }
    let dt = clamp(sim.timing.x, 0.0, 0.1);
    var p = particles[idx];

    if sim.counts.w != 0u {
        p.vel_life.w = 0.0;
        p.pos_age.w = 0.0;
    }

    var alive = p.vel_life.w > 0.0 && p.pos_age.w < p.vel_life.w;
    if alive {
        let is_mist = p.pmeta.y > 0.5;
        let g = select(9.81, 2.35, is_mist);
        let drag = select(0.55, 1.35, is_mist);
        var vel = p.vel_life.xyz;
        vel -= sim.up_ecef.xyz * (g * dt);
        let wind_pull = select(0.18, 0.82, is_mist);
        vel += (sim.wind_ecef.xyz - vel) * clamp(wind_pull * drag * dt, 0.0, 0.6);
        let pos = p.pos_age.xyz + vel * dt;
        let age = p.pos_age.w + dt;

        p.pos_age = vec4<f32>(pos, age);
        p.vel_life = vec4<f32>(vel, p.vel_life.w);
        alive = age < p.vel_life.w;
    }

    if !alive && sim.counts.y > 0u {
        let seed_base = idx * 1664525u + sim.counts.z * 1013904223u + 374761393u;
        let em_idx = idx % sim.counts.y;
        let em = emitters[em_idx];

        // Explosive burst gate synchronized to incoming swell phase at each cliff emitter.
        let phase = sim.timing.y * sim.timing.w + em.misc.x * TAU;
        let swell_burst = pow(0.5 + 0.5 * sin(phase), 4.0);
        let r_gate = rand01(seed_base + 1u);
        let wind_boost = clamp(0.45 + sim.timing.z / 16.0, 0.45, 1.65);
        let spawn_prob = clamp(
            (0.06 + 0.72 * swell_burst) * em.seaward_steep.w * em.tangent_exp.w * wind_boost * (dt * 24.0 + 0.12),
            0.0,
            0.95,
        );

        if r_gate < spawn_prob {
            let r_kind = rand01(seed_base + 2u);
            let r_up = rand01(seed_base + 3u);
            let r_sea = rand01(seed_base + 4u);
            let r_tan = rand01(seed_base + 5u) * 2.0 - 1.0;
            let r_off = rand01(seed_base + 6u) * 2.0 - 1.0;
            let r_life = rand01(seed_base + 7u);
            let r_size = rand01(seed_base + 8u);

            // 65% dense upward-erupting whitewater jets + 35% billowing sea-spray mist veils.
            let is_mist = r_kind >= 0.65;
            let height_scale = clamp(0.65 + em.pos_height.w / 65.0, 0.65, 1.75);
            let burst_energy = (0.55 + 0.65 * swell_burst) * height_scale * em.tangent_exp.w;

            let v_up = select(
                (6.0 + 14.0 * r_up) * burst_energy,
                (3.0 + 7.5 * r_up) * burst_energy,
                is_mist,
            );
            let v_sea = select(
                (2.2 + 6.8 * r_sea) * (0.6 + 0.4 * burst_energy),
                (1.0 + 3.5 * r_sea),
                is_mist,
            );
            let v_tan = r_tan * select(4.8, 3.2, is_mist);

            let vel = sim.up_ecef.xyz * v_up
                + em.seaward_steep.xyz * v_sea
                + em.tangent_exp.xyz * v_tan
                + sim.wind_ecef.xyz * select(0.15, 0.55, is_mist);

            let spawn_pos = em.pos_height.xyz
                + em.tangent_exp.xyz * (r_off * 6.5)
                + em.seaward_steep.xyz * (1.0 + r_sea * 3.5)
                + sim.up_ecef.xyz * (0.4 + r_up * 1.4);

            let life = select(1.25 + 1.75 * r_life, 2.5 + 2.8 * r_life, is_mist);
            let base_size = select(1.6 + 2.4 * r_size, 4.8 + 6.5 * r_size, is_mist);
            let intensity = clamp(0.55 + 0.45 * swell_burst * em.seaward_steep.w, 0.35, 1.0);

            p.pos_age = vec4<f32>(spawn_pos, 0.0);
            p.vel_life = vec4<f32>(vel, life);
            p.pmeta = vec4<f32>(base_size, select(0.0, 1.0, is_mist), rand01(seed_base + 9u), intensity);
            alive = true;
        }
    }

    particles[idx] = p;
    if alive {
        let slot = atomicAdd(&indirect.instance_count, 1u);
        if slot < sim.counts.x {
            live_indices[slot] = idx;
        }
    }
}
