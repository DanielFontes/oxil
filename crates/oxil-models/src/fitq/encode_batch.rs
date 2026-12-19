//! Multi-threaded batched unweighted FITQ matrix encoder (saturates Metal GPU double-buffering).

use crate::ModelError;
use crate::fitq::code::{TRELLIS_TILE_STEPS, TRELLIS_TILE_VALUES, TrellisCode};
use crate::fitq::encode_matrix::{
    EncodedPackedMatrix, FitqTileBackend, init_row_scales, pack_rotated_tiles,
    polish_packed_streams,
};
use crate::fitq::encode_trellis::FitqEffort;
use crate::fitq::rotation::{pack_signs, rotate_f64_to_f32};

/// Encodes a batch of `[rows, cols]` matrices with multi-threaded CPU rotation/polish and a single
/// mega-batched GPU trellis dispatch (100% bit-exact with [`crate::fitq::encode_packed_matrix`]).
#[allow(clippy::too_many_arguments)]
pub fn encode_batch_packed_matrices(
    weights_batch: &[&[f32]],
    rows: usize,
    cols: usize,
    code: TrellisCode,
    rot_in: usize,
    rot_out: usize,
    sig_ins: &[&[u8]],
    sig_outs: &[&[u8]],
    effort: FitqEffort,
    backend: &dyn FitqTileBackend,
) -> Result<Vec<EncodedPackedMatrix>, ModelError> {
    let batch_n = weights_batch.len();
    if batch_n == 0 {
        return Ok(Vec::new());
    }
    if sig_ins.len() != batch_n
        || sig_outs.len() != batch_n
        || rows == 0
        || cols == 0
        || !rows.is_multiple_of(16)
        || !cols.is_multiple_of(16)
    {
        return Err(ModelError::InvalidShape(format!(
            "encode_batch_packed_matrices invalid batch={batch_n} [{rows},{cols}]"
        )));
    }
    let n_tiles = (rows / 16) * (cols / 16);
    let w_tile = code.tile_words();
    let unit = code.default_unit();
    let n_threads = std::thread::available_parallelism()
        .map_or(8, std::num::NonZero::get)
        .min(8)
        .min(batch_n.max(1));

    let mut rotated_all: Vec<Vec<f32>> = vec![Vec::new(); batch_n];
    let mut s16_all: Vec<Vec<u16>> = vec![Vec::new(); batch_n];
    let mut osigns_all: Vec<Option<Vec<u32>>> = vec![None; batch_n];
    let mut all_targets = vec![[0.0_f32; TRELLIS_TILE_VALUES]; batch_n * n_tiles];
    let mut all_weights = vec![[1.0_f32; TRELLIS_TILE_STEPS]; batch_n * n_tiles];

    std::thread::scope(|scope| -> Result<(), ModelError> {
        let chunk = batch_n.div_ceil(n_threads);
        let mut handles = Vec::new();
        let mut r_rem = rotated_all.as_mut_slice();
        let mut s_rem = s16_all.as_mut_slice();
        let mut o_rem = osigns_all.as_mut_slice();
        let mut t_rem = all_targets.as_mut_slice();
        let mut w_rem = all_weights.as_mut_slice();
        let mut base = 0usize;
        while base < batch_n {
            let take = chunk.min(batch_n - base);
            let (r_ch, r_rest) = r_rem.split_at_mut(take);
            let (s_ch, s_rest) = s_rem.split_at_mut(take);
            let (o_ch, o_rest) = o_rem.split_at_mut(take);
            let (t_ch, t_rest) = t_rem.split_at_mut(take * n_tiles);
            let (w_ch, w_rest) = w_rem.split_at_mut(take * n_tiles);
            r_rem = r_rest;
            s_rem = s_rest;
            o_rem = o_rest;
            t_rem = t_rest;
            w_rem = w_rest;
            let wb = &weights_batch[base..base + take];
            let si = &sig_ins[base..base + take];
            let so = &sig_outs[base..base + take];
            handles.push(scope.spawn(move || -> Result<(), ModelError> {
                for i in 0..take {
                    let rot = rotate_f64_to_f32(
                        wb[i],
                        rows,
                        cols,
                        Some(si[i]),
                        rot_in,
                        Some(so[i]),
                        rot_out,
                    )?;
                    let s16 = init_row_scales(&rot, rows, cols, code);
                    pack_rotated_tiles(
                        &rot,
                        &s16,
                        rows,
                        cols,
                        code,
                        &mut t_ch[i * n_tiles..(i + 1) * n_tiles],
                        &mut w_ch[i * n_tiles..(i + 1) * n_tiles],
                    );
                    o_ch[i] = if rot_out > 1 {
                        Some(pack_signs(so[i])?)
                    } else {
                        None
                    };
                    r_ch[i] = rot;
                    s_ch[i] = s16;
                }
                Ok(())
            }));
            base += take;
        }
        for h in handles {
            h.join()
                .map_err(|_| ModelError::UnsupportedFormat("fitq prep worker panicked".into()))??;
        }
        Ok(())
    })?;

    let mat_words = n_tiles * w_tile;
    let mut all_streams = vec![0u32; batch_n * mat_words];
    backend.encode_tiles_batch(&all_targets, &all_weights, code, effort, &mut all_streams)?;

    let mut s32_all: Vec<Vec<f32>> = vec![Vec::new(); batch_n];
    let mut sqnr_all: Vec<f64> = vec![0.0_f64; batch_n];
    std::thread::scope(|scope| -> Result<(), ModelError> {
        let chunk = batch_n.div_ceil(n_threads);
        let mut handles = Vec::new();
        let mut st_rem = all_streams.as_mut_slice();
        let mut s16_rem = s16_all.as_mut_slice();
        let mut s32_rem = s32_all.as_mut_slice();
        let mut db_rem = sqnr_all.as_mut_slice();
        let mut base = 0usize;
        while base < batch_n {
            let take = chunk.min(batch_n - base);
            let (st_ch, st_rest) = st_rem.split_at_mut(take * mat_words);
            let (s16_ch, s16_rest) = s16_rem.split_at_mut(take);
            let (s32_ch, s32_rest) = s32_rem.split_at_mut(take);
            let (db_ch, db_rest) = db_rem.split_at_mut(take);
            st_rem = st_rest;
            s16_rem = s16_rest;
            s32_rem = s32_rest;
            db_rem = db_rest;
            let rot_ch = &rotated_all[base..base + take];
            handles.push(scope.spawn(move || -> Result<(), ModelError> {
                for i in 0..take {
                    let (s32, sq) = polish_packed_streams(
                        &rot_ch[i],
                        rows,
                        cols,
                        code,
                        &mut st_ch[i * mat_words..(i + 1) * mat_words],
                        &mut s16_ch[i],
                    )?;
                    s32_ch[i] = s32;
                    db_ch[i] = sq;
                }
                Ok(())
            }));
            base += take;
        }
        for h in handles {
            h.join().map_err(|_| {
                ModelError::UnsupportedFormat("fitq polish worker panicked".into())
            })??;
        }
        Ok(())
    })?;

    let mut out = Vec::with_capacity(batch_n);
    for i in 0..batch_n {
        out.push(EncodedPackedMatrix {
            streams: all_streams[i * mat_words..(i + 1) * mat_words].to_vec(),
            s_row_f16: std::mem::take(&mut s16_all[i]),
            s_row_f32: std::mem::take(&mut s32_all[i]),
            out_signs: osigns_all[i].take(),
            unit,
            sqnr_db: sqnr_all[i],
        });
    }
    Ok(out)
}
