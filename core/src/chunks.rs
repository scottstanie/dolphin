//! Inflate an in-memory subset of HDF5 chunks. The caller uses HDF5 for
//! indexing, metadata, filter validation and reading the compressed bytes.
use crate::Error;
use libdeflater::Decompressor;
use num_complex::Complex32 as C;
use rayon::prelude::*;

fn unshuffle(bytes: &[u8], out: &mut [C]) {
    // HDF5 stores the first byte of every sample, then the second, etc.
    let n = out.len();
    let channels: [&[u8]; 8] = std::array::from_fn(|i| &bytes[i * n..(i + 1) * n]);
    let [a, b, c, d, e, f, g, h] = channels;
    for (i, pixel) in out.iter_mut().enumerate() {
        *pixel = C::new(
            f32::from_le_bytes([a[i], b[i], c[i], d[i]]),
            f32::from_le_bytes([e[i], f[i], g[i], h[i]]),
        );
    }
}

/// Decode shuffled, zlib-compressed little-endian complex64 chunks to one
/// date-major SLC block. Supply every intersecting chunk, ordered first by
/// date, then by chunk row and column. The offset locates the top-left sample
/// within the first chunk. Chunks at image edges must include HDF5 padding.
pub fn decode_h5_chunks(
    chunks: &[&[u8]],
    shape: [usize; 3],
    chunk_shape: [usize; 2],
    offset: [usize; 2],
) -> Result<Vec<C>, Error> {
    decode_window(chunks, shape, chunk_shape, offset, None).map(|(data, _)| data)
}

/// Decode a window starting on a chunk column boundary. Return the window
/// and the entire final chunk column (including right padding), both in
/// date-major order, cropped vertically. For a neighboring window with
/// exactly the same dates and rows, supply this column as `prefix` and omit
/// its chunks from each input row. Pass an empty prefix on the first call.
pub fn decode_h5_strip(
    chunks: &[&[u8]],
    shape: [usize; 3],
    chunk_shape: [usize; 2],
    row_offset: usize,
    prefix: &[C],
) -> Result<(Vec<C>, Vec<C>), Error> {
    decode_window(chunks, shape, chunk_shape, [row_offset, 0], Some(prefix))
}

fn decode_window(
    chunks: &[&[u8]],
    [bands, rows, cols]: [usize; 3],
    [h, w]: [usize; 2],
    [dy, dx]: [usize; 2],
    prefix: Option<&[C]>,
) -> Result<(Vec<C>, Vec<C>), Error> {
    let invalid = Error::Invalid("inconsistent chunk geometry or number of HDF5 chunks");
    if bands == 0 || rows == 0 || cols == 0 || dy >= h || dx >= w {
        return Err(invalid);
    }
    // Bound scratch memory per worker even when passed invalid metadata.
    let Some(bytes) = h.checked_mul(w).and_then(|n| n.checked_mul(size_of::<C>())) else {
        return Err(invalid);
    };
    if bytes > 64 * 1024 * 1024 {
        return Err(Error::Invalid("HDF5 chunks must be at most 64 MiB"));
    }
    let (Some(bottom), Some(right)) = (dy.checked_add(rows), dx.checked_add(cols)) else {
        return Err(invalid);
    };
    let nx = right.div_ceil(w);
    let ny = bottom.div_ceil(h);
    // The regular decoder never allocates a boundary column.
    let mut column = Vec::new();
    if let Some(first) = prefix {
        let Some(len) = bands.checked_mul(rows).and_then(|n| n.checked_mul(w)) else {
            return Err(invalid);
        };
        if nx < 2
            || len > 24 * 1024 * 1024 / size_of::<C>()
            || (!first.is_empty() && first.len() != len)
        {
            return Err(Error::Invalid("invalid HDF5 boundary column"));
        }
        column.resize(len, C::default());
    }
    let prefix = prefix.unwrap_or_default();
    let skip = usize::from(!prefix.is_empty());
    let count = nx - skip;
    if count.checked_mul(ny).and_then(|n| n.checked_mul(bands)) != Some(chunks.len()) {
        return Err(invalid);
    }
    let Some(len) = bands.checked_mul(rows).and_then(|n| n.checked_mul(cols)) else {
        return Err(invalid);
    };
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| invalid)?;
    data.resize(len, C::default());
    let scratch = || {
        (
            Decompressor::new(),
            vec![0u8; bytes],
            vec![C::default(); h * w],
        )
    };
    type Band<'a> = (usize, &'a mut [C], &'a [&'a [u8]], Option<&'a mut [C]>);
    let decode_band = |(decoder, raw, tile): &mut (Decompressor, Vec<u8>, Vec<C>),
                       (date, band, inputs, mut last): Band<'_>| {
        if !prefix.is_empty() {
            let start = date * rows * w;
            let first = &prefix[start..start + rows * w];
            for (dest, source) in band.chunks_exact_mut(cols).zip(first.chunks_exact(w)) {
                dest[..w].copy_from_slice(source);
            }
        }
        // Adjacent chunks outside a burst often contain identical
        // padding. Reuse the tile only for byte-identical streams.
        let mut previous = None;
        for (index, &input) in inputs.iter().enumerate() {
            if previous != Some(input) {
                if decoder.zlib_decompress(input, raw) != Ok(bytes) {
                    return Err(Error::Invalid("invalid zlib stream or HDF5 chunk length"));
                }
                unshuffle(raw, tile);
                previous = Some(input);
            }
            let top = index / count * h;
            let left = (index % count + skip) * w;
            let x = left.max(dx);
            let width = w.min(right - left) - (x - left);
            for y in top.max(dy)..top + h.min(bottom - top) {
                let src = (y - top) * w + x - left;
                let dst = (y - dy) * cols + x - dx;
                band[dst..dst + width].copy_from_slice(&tile[src..src + width]);
                if left + width == right
                    && let Some(edge) = &mut last
                {
                    let at = (y - dy) * w;
                    edge[at..at + w].copy_from_slice(&tile[src..src + w]);
                }
            }
        }
        Ok(())
    };
    let stride = (column.len() / bands).max(1);
    let mut edges = column.chunks_mut(stride);
    let jobs = data
        .chunks_mut(rows * cols)
        .zip(chunks.chunks(count * ny))
        .enumerate()
        .map(|(date, (band, inputs))| (date, band, inputs, edges.next()));
    // With one Rayon worker the prefetch thread can decode its own bands
    // without queuing a whole block ahead of the current neighbor search.
    if rayon::current_num_threads() == 1 {
        let mut state = scratch();
        for job in jobs {
            decode_band(&mut state, job)?;
        }
    } else {
        jobs.collect::<Vec<_>>()
            .into_par_iter()
            .try_for_each_init(scratch, decode_band)?;
    }
    Ok((data, column))
}

#[cfg(test)]
mod tests {
    use super::*;
    use libdeflater::{CompressionLvl, Compressor};

    #[test]
    fn unaligned_window() {
        let mut encoder = Compressor::new(CompressionLvl::default());
        let mut chunks = Vec::new();
        for start in [0, 2, 8, 10] {
            let mut raw = [0; 32];
            for (i, n) in [start, start + 1, start + 4, start + 5]
                .into_iter()
                .enumerate()
            {
                let v = n as f32 + 0.25;
                for (j, b) in v
                    .to_le_bytes()
                    .into_iter()
                    .chain((-v).to_le_bytes())
                    .enumerate()
                {
                    raw[4 * j + i] = b;
                }
            }
            let mut z = vec![0; encoder.zlib_compress_bound(raw.len())];
            let len = encoder.zlib_compress(&raw, &mut z).unwrap();
            z.truncate(len);
            chunks.push(z);
        }
        let refs: Vec<_> = chunks.iter().map(Vec::as_slice).collect();
        let found = decode_h5_chunks(&refs, [1, 2, 3], [2, 2], [1, 1]).unwrap();
        let expected = [5.25, 6.25, 7.25, 9.25, 10.25, 11.25].map(|x| C::new(x, -x));
        assert_eq!(found, expected);
    }

    #[test]
    fn repeated_and_changed_chunks() {
        let mut encoder = Compressor::new(CompressionLvl::default());
        let mut encode = |x: f32| {
            let mut raw = [0; 8];
            raw[..4].copy_from_slice(&x.to_le_bytes());
            let mut z = vec![0; encoder.zlib_compress_bound(raw.len())];
            let len = encoder.zlib_compress(&raw, &mut z).unwrap();
            z.truncate(len);
            z
        };
        let a = encode(1.25);
        let b = encode(-3.25);
        let refs = [a.as_slice(), &a, &b, &b, &b, &a];
        let expected = [1.25, 1.25, -3.25, -3.25, -3.25, 1.25].map(|x| C::new(x, 0.0));
        for threads in [1, 2] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let decode = |chunks: &[&[u8]]| decode_h5_chunks(chunks, [2, 1, 3], [1, 1], [0, 0]);
                assert_eq!(decode(&refs).unwrap(), expected);
                let mut corrupt = refs;
                corrupt[4] = b"invalid";
                assert!(decode(&corrupt).is_err());
            });
        }
    }

    #[test]
    fn reject_invalid_inputs() {
        for shape in [[1, 1, 1], [0, 3, 2], [1, usize::MAX, 5]] {
            assert!(decode_h5_chunks(&[b"invalid"], shape, [3, 3], [1, 1]).is_err());
        }
        assert!(decode_h5_chunks(&[], [1, 1, 1], [0, 0], [0, 0]).is_err());
    }

    #[test]
    fn reuse_padded_column() {
        let mut encoder = Compressor::new(CompressionLvl::default());
        let mut raw = [0; 32];
        for (i, x) in [1.25f32, -0.5, 7.0, -2.0].iter().enumerate() {
            for (j, b) in x.to_le_bytes().into_iter().enumerate() {
                raw[j * 4 + i] = b;
            }
        }
        let mut buf = vec![0; encoder.zlib_compress_bound(raw.len())];
        let n = encoder.zlib_compress(&raw, &mut buf).unwrap();
        let stream = &buf[..n];
        let (first, tail) = decode_h5_strip(&[stream; 8], [2, 2, 3], [2, 2], 1, &[]).unwrap();
        let expected = [7.0, -2.0, 1.25, -0.5].map(|x| C::new(x, 0.0));
        assert_eq!(tail, expected.repeat(2));
        let (again, last) = decode_h5_strip(&[stream; 4], [2, 2, 3], [2, 2], 1, &tail).unwrap();
        assert_eq!(first, again);
        assert_eq!(tail, last);
    }
    #[test]
    fn invalid_prefix() {
        let sample = [C::default()];
        assert!(decode_h5_strip(&[], [1, 1, 1], [1, 1], 0, &sample).is_err());
        assert!(decode_h5_strip(&[b"bad"], [1, 2, 2], [2, 1], 0, &sample).is_err());
        assert!(decode_h5_strip(&[], [1, usize::MAX, 3], [1, 2], 0, &sample).is_err());
        assert!(decode_h5_strip(&[], [1, 4096, 1025], [1, 1024], 0, &[]).is_err());
    }
}
