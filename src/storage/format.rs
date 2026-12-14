use std::ops::Range;

use crate::{Error, MemoryMeta, Mutation, Result, VectorStorage};

pub(crate) const SEGMENT_HEADER: &[u8; 8] = b"MEMH\x01\0\0\0";
pub(crate) const FRAME_HEADER_SIZE: usize = 12;
pub(crate) const MAX_BATCH_BYTES: usize = 64 * 1024 * 1024;
// A metadata blob fits inside a 64 MiB batch. Flags in its length leave
// the original seven-field bincode payload and unflagged WAL bytes intact.
const STANDALONE: u32 = 1 << 31;
// Only ambiguous named keys with an embedding need this distinction. Older
// vectors for these records can contain another record's session header.
const PLAIN_VECTOR: u32 = 1 << 30;
/// Compact SQ8 header: [step: f32, norm: f32, residual: f32] in little-endian.
pub(crate) const SQ8_HEADER_BYTES: usize = 12;

pub(crate) fn frame_header(payload: &[u8]) -> [u8; FRAME_HEADER_SIZE] {
    let len = payload.len() as u32;
    let mut header = [0; FRAME_HEADER_SIZE];
    header[..4].copy_from_slice(&len.to_le_bytes());
    header[4..8].copy_from_slice(&(!len).to_le_bytes());
    header[8..].copy_from_slice(&crc32fast::hash(payload).to_le_bytes());
    header
}

pub(crate) fn frame_info(header: [u8; FRAME_HEADER_SIZE]) -> Result<(usize, u32)> {
    let len = u32::from_le_bytes(header[..4].try_into().unwrap());
    let guard = u32::from_le_bytes(header[4..8].try_into().unwrap());
    if guard != !len || !(12..=MAX_BATCH_BYTES).contains(&(len as usize)) {
        return Err(Error::Corrupt("invalid batch length".into()));
    }
    let checksum = u32::from_le_bytes(header[8..].try_into().unwrap());
    Ok((len as usize, checksum))
}

pub(crate) enum Operation<'a> {
    Write {
        id: &'a str,
        key: &'a str,
        source: &'a str,
        body: &'a str,
        meta: Option<Box<crate::MemoryMeta>>,
        supersedes: Option<&'a str>,
    },
    Retract {
        key: &'a str,
        expected_id: &'a str,
    },
}

impl<'a> Operation<'a> {
    pub(crate) fn key(&self) -> &'a str {
        match self {
            Self::Write { key, .. } | Self::Retract { key, .. } => key,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum StoredEmbedding<'a> {
    None,
    /// Raw little-endian f32 coordinates (length = dim * 4).
    Fp32(&'a [u8]),
    /// Compact SQ8 payload: 12-byte [step, norm, residual] f32 header + dim i8 codes.
    Sq8 {
        dim: usize,
        bytes: &'a [u8],
    },
}

impl<'a> StoredEmbedding<'a> {
    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::None)
    }
}

pub(crate) struct Entry<'a> {
    pub(crate) indexed: bool,
    pub(crate) legacy_context: bool,
    pub(crate) operation: Operation<'a>,
    pub(crate) span: Range<usize>,
    pub(crate) embedding: StoredEmbedding<'a>,
}

/// Normalize a nonzero finite FP32 vector and quantize it into symmetric SQ8
/// codes with a mathematically guaranteed upper-bound residual norm.
pub(crate) fn quantize_sq8(vector: &[f32]) -> Result<([f32; 3], Vec<i8>)> {
    if vector.is_empty() {
        return Err(Error::Conflict("embedding must be nonempty".into()));
    }
    let mut sum_sq = 0.0f64;
    for &x in vector {
        if !x.is_finite() {
            return Err(Error::Conflict("embedding must be finite".into()));
        }
        sum_sq += f64::from(x) * f64::from(x);
    }
    let inv_norm = sum_sq.sqrt();
    if inv_norm == 0.0 || !inv_norm.is_finite() {
        return Err(Error::Conflict(
            "embedding must be nonzero and match the store dimension".into(),
        ));
    }
    let mut normalized = Vec::with_capacity(vector.len());
    let mut max_abs = 0.0f32;
    for &x in vector {
        let v = (f64::from(x) / inv_norm) as f32;
        max_abs = max_abs.max(v.abs());
        normalized.push(v);
    }
    let step = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let step_f64 = f64::from(step);
    let mut codes = Vec::with_capacity(vector.len());
    let (mut norm_sq, mut res_sq) = (0.0f64, 0.0f64);
    for v in normalized {
        let vf = f64::from(v);
        let code = (vf / step_f64).round().clamp(-127.0, 127.0) as i8;
        codes.push(code);
        norm_sq += vf * vf;
        let diff = vf - step_f64 * f64::from(code);
        res_sq += diff * diff;
    }
    let norm = norm_sq.sqrt() as f32;
    let residual = (res_sq.sqrt() as f32).next_up();
    Ok(([step, norm, residual], codes))
}

pub(crate) fn decode_sq8(bytes: &[u8]) -> ([f32; 3], &[i8]) {
    debug_assert!(bytes.len() > SQ8_HEADER_BYTES);
    let step = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let norm = f32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let residual = f32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let codes: &[i8] = bytemuck::cast_slice(&bytes[SQ8_HEADER_BYTES..]);
    ([step, norm, residual], codes)
}

pub(crate) fn dequantize_sq8(bytes: &[u8]) -> Vec<f32> {
    let ([step, _, _], codes) = decode_sq8(bytes);
    codes.iter().map(|&c| step * f32::from(c)).collect()
}

#[cfg(test)]
pub(crate) fn encode_batch(
    mutations: &[Mutation],
    embeddings: Option<&[Option<&[f32]>]>,
) -> Result<Vec<u8>> {
    encode_batch_with_storage(mutations, embeddings, VectorStorage::Fp32)
}

pub(crate) fn encode_batch_with_storage(
    mutations: &[Mutation],
    embeddings: Option<&[Option<&[f32]>]>,
    storage: VectorStorage,
) -> Result<Vec<u8>> {
    crate::metadata::validate_originals(mutations)?;
    encode_entries(mutations, embeddings, storage)
}

// Only the internal view writer may encode derived keys. Validation of the
// records, embeddings and WAL format is identical on both paths.
pub(super) fn encode_entries(
    mutations: &[Mutation],
    embeddings: Option<&[Option<&[f32]>]>,
    storage: VectorStorage,
) -> Result<Vec<u8>> {
    if let Some(embeddings) = embeddings {
        if embeddings.len() != mutations.len() {
            return Err(Error::Conflict(
                "one embedding slot is required per mutation".into(),
            ));
        }
        if embeddings.iter().flatten().any(|vector| vector.is_empty()) {
            return Err(Error::Conflict("embedding must be nonempty".into()));
        }
    }
    let count = u32::try_from(mutations.len()).map_err(|_| Error::BatchTooLarge)?;
    // The writer assigns a revision after the request reaches the front of the queue.
    let mut payload = vec![0; 8];
    payload.extend_from_slice(&count.to_le_bytes());
    for (index, mutation) in mutations.iter().enumerate() {
        let embedding = embeddings.and_then(|values| values[index]);
        match mutation {
            Mutation::Put(memory) | Mutation::Replace { memory, .. } => {
                memory.validate_metadata()?;
                let supersedes = match mutation {
                    Mutation::Replace { expected_id, .. } => Some(expected_id.as_str()),
                    _ => None,
                };
                let tag = match (supersedes.is_some(), embedding.is_some(), storage) {
                    (false, false, _) => 1,
                    (true, false, _) => 2,
                    (false, true, VectorStorage::Fp32) => 4,
                    (true, true, VectorStorage::Fp32) => 5,
                    (false, true, VectorStorage::CompactSq8) => 8,
                    (true, true, VectorStorage::CompactSq8) => 9,
                };
                payload.push(if memory.meta.is_some() {
                    tag | 0x80
                } else {
                    tag
                });
                for value in [&memory.id, &memory.key, &memory.source, &memory.body] {
                    encode_str(&mut payload, value)?;
                }
                if let Some(id) = supersedes {
                    encode_str(&mut payload, id)?;
                }
                if let Some(meta) = &memory.meta {
                    use bincode::Options as _;
                    let MemoryMeta {
                        session_id,
                        turn_index,
                        timestamp_ms,
                        role,
                        tags,
                        namespace,
                        entities,
                        standalone,
                    } = meta.as_ref();
                    let data = bincode::DefaultOptions::new()
                        .with_limit(MAX_BATCH_BYTES as u64)
                        .serialize(&(
                            session_id,
                            turn_index,
                            timestamp_ms,
                            role,
                            tags,
                            namespace,
                            entities,
                        ))
                        .map_err(|_| Error::BatchTooLarge)?;
                    if data.len() + 4 > MAX_BATCH_BYTES.saturating_sub(payload.len()) {
                        return Err(Error::BatchTooLarge);
                    }
                    let mut length = data.len() as u32;
                    if *standalone {
                        length |= STANDALONE;
                    } else if embedding.is_some() && meta.scoped_empty_session(&memory.key) {
                        length |= PLAIN_VECTOR;
                    }
                    payload.extend_from_slice(&length.to_le_bytes());
                    payload.extend(data);
                }
                if let Some(vector) = embedding {
                    match storage {
                        VectorStorage::Fp32 => {
                            let remaining = MAX_BATCH_BYTES.saturating_sub(payload.len());
                            if remaining < 4 || vector.len() > (remaining - 4) / 4 {
                                return Err(Error::BatchTooLarge);
                            }
                            payload.extend_from_slice(&(vector.len() as u32).to_le_bytes());
                            for value in vector {
                                payload.extend_from_slice(&value.to_le_bytes());
                            }
                        }
                        VectorStorage::CompactSq8 => {
                            let ([step, norm, residual], codes) = quantize_sq8(vector)?;
                            let needed = 4usize
                                .saturating_add(SQ8_HEADER_BYTES)
                                .saturating_add(codes.len());
                            if needed > MAX_BATCH_BYTES.saturating_sub(payload.len()) {
                                return Err(Error::BatchTooLarge);
                            }
                            payload.extend_from_slice(&(codes.len() as u32).to_le_bytes());
                            payload.extend_from_slice(&step.to_le_bytes());
                            payload.extend_from_slice(&norm.to_le_bytes());
                            payload.extend_from_slice(&residual.to_le_bytes());
                            payload.extend_from_slice(bytemuck::cast_slice(&codes));
                        }
                    }
                }
            }
            Mutation::Retract { key, expected_id } => {
                if embedding.is_some() {
                    return Err(Error::Conflict(
                        "a retraction cannot have an embedding".into(),
                    ));
                }
                payload.push(3);
                encode_str(&mut payload, key)?;
                encode_str(&mut payload, expected_id)?;
            }
        }
    }
    Ok(payload)
}

/// Hash the operation stream exactly as a mutation-only consumer sees it.
/// Spans include the original serialized metadata but exclude vector bytes.
/// Normalize only the embedding tags, preserving the metadata bit and the
/// distinction between indexed and internal rows.
pub(super) fn mutation_hash(previous: u32, payload: &[u8], entries: &[Entry<'_>]) -> u32 {
    let mut hash = crc32fast::Hasher::new_with_initial(previous);
    if entries.iter().all(|e| e.embedding.is_empty()) {
        hash.update(payload);
    } else {
        hash.update(&payload[..entries[0].span.start]); // revision and count
        for entry in entries {
            let bytes = &payload[entry.span.clone()];
            let tag = match bytes[0] & 0x7f {
                4 | 8 => 1,
                5 | 9 => 2,
                other => other,
            };
            hash.update(&[(bytes[0] & 0x80) | tag]);
            hash.update(&bytes[1..]);
        }
    }
    hash.finalize()
}

/// Rewrite a WAL frame payload, stripping any raw FP32 embeddings (tags 4/5)
/// into compact SQ8 embeddings (tags 8/9) while preserving exact revisions and operations.
pub(crate) fn compact_payload_to_sq8(
    payload: &[u8],
) -> Result<(std::borrow::Cow<'_, [u8]>, usize)> {
    let (revision, entries) = decode_batch(payload)?;
    if !entries
        .iter()
        .any(|e| matches!(e.embedding, StoredEmbedding::Fp32(_)))
    {
        return Ok((payload.into(), 0));
    }
    let mut compacted = 0usize;
    let mut out = Vec::with_capacity(payload.len());
    out.extend_from_slice(&revision.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for entry in entries {
        let tag = payload[entry.span.start];
        let annotated = tag & 0x80;
        match entry.embedding {
            StoredEmbedding::Fp32(raw) => {
                let values: Vec<f32> = crate::storage::embedding_values(raw).collect();
                let ([step, norm, residual], codes) = quantize_sq8(&values)?;
                let new_tag = annotated
                    | match tag & 0x7f {
                        4 => 8,
                        5 => 9,
                        _ => return Err(Error::Corrupt("unexpected FP32 tag".into())),
                    };
                out.push(new_tag);
                out.extend_from_slice(&payload[entry.span.start + 1..entry.span.end]);
                out.extend_from_slice(&(codes.len() as u32).to_le_bytes());
                out.extend_from_slice(&step.to_le_bytes());
                out.extend_from_slice(&norm.to_le_bytes());
                out.extend_from_slice(&residual.to_le_bytes());
                out.extend_from_slice(bytemuck::cast_slice(&codes));
                compacted += 1;
            }
            StoredEmbedding::Sq8 { dim, bytes } => {
                out.extend_from_slice(&payload[entry.span]);
                out.extend_from_slice(&(dim as u32).to_le_bytes());
                out.extend_from_slice(bytes);
            }
            StoredEmbedding::None => {
                out.extend_from_slice(&payload[entry.span]);
            }
        }
    }
    // Very small embeddings can grow when the SQ8 scale header is added.
    if out.len() > MAX_BATCH_BYTES {
        return Err(Error::BatchTooLarge);
    }
    Ok((out.into(), compacted))
}

fn encode_str(payload: &mut Vec<u8>, text: &str) -> Result<()> {
    let remaining = MAX_BATCH_BYTES.saturating_sub(payload.len());
    if remaining < 4 || text.len() > remaining - 4 {
        return Err(Error::BatchTooLarge);
    }
    payload.extend_from_slice(&(text.len() as u32).to_le_bytes());
    payload.extend_from_slice(text.as_bytes());
    Ok(())
}

pub(crate) fn decode_batch(payload: &[u8]) -> Result<(u64, Vec<Entry<'_>>)> {
    let mut decoder = Decoder { payload, offset: 0 };
    let revision = u64::from_le_bytes(decoder.take(8)?.try_into().unwrap());
    let count = decoder.u32()? as usize;
    // A retraction is the smallest possible entry: one tag and two string lengths.
    if count == 0 || count > (payload.len() - decoder.offset) / 9 {
        return Err(Error::Corrupt("invalid mutation count".into()));
    }
    let mut entries = Vec::new();
    for _ in 0..count {
        let start = decoder.offset;
        let (operation, legacy_context) = decoder.operation()?;
        let span = start..decoder.offset;
        let embedding = match payload[start] & 0x7f {
            4 | 5 => {
                let count = decoder.u32()? as usize;
                let len = count
                    .checked_mul(4)
                    .filter(|len| *len > 0)
                    .ok_or_else(|| Error::Corrupt("invalid embedding length".into()))?;
                StoredEmbedding::Fp32(decoder.take(len)?)
            }
            8 | 9 => {
                let dim = decoder.u32()? as usize;
                if dim == 0 {
                    return Err(Error::Corrupt("invalid compact embedding length".into()));
                }
                let len = dim
                    .checked_add(SQ8_HEADER_BYTES)
                    .ok_or_else(|| Error::Corrupt("invalid compact embedding length".into()))?;
                StoredEmbedding::Sq8 {
                    dim,
                    bytes: decoder.take(len)?,
                }
            }
            _ => StoredEmbedding::None,
        };
        entries.push(Entry {
            indexed: !matches!(payload[start] & 0x7f, 6 | 7),
            legacy_context,
            operation,
            span,
            embedding,
        });
    }
    decoder.end()?;
    Ok((revision, entries))
}

pub(crate) fn decode_operation(payload: &[u8]) -> Result<Operation<'_>> {
    let mut decoder = Decoder { payload, offset: 0 };
    let (operation, _) = decoder.operation()?;
    decoder.end()?;
    Ok(operation)
}

struct Decoder<'a> {
    payload: &'a [u8],
    offset: usize,
}

impl<'a> Decoder<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        if len > self.payload.len() - self.offset {
            return Err(Error::Corrupt("truncated mutation".into()));
        }
        let start = self.offset;
        self.offset += len;
        Ok(&self.payload[start..self.offset])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<&'a str> {
        let len = self.u32()? as usize;
        std::str::from_utf8(self.take(len)?)
            .map_err(|_| Error::Corrupt("invalid UTF-8 in mutation".into()))
    }

    fn operation(&mut self) -> Result<(Operation<'a>, bool)> {
        let tag = self.take(1)?[0];
        let annotated = tag & 0x80 != 0;
        let tag = tag & 0x7f;
        let mut plain_vector = false;
        let operation = match tag {
            1 | 2 | 4 | 5 | 6 | 7 | 8 | 9 => Operation::Write {
                id: self.string()?,
                key: self.string()?,
                source: self.string()?,
                body: self.string()?,
                supersedes: if matches!(tag, 2 | 5 | 7 | 9) {
                    Some(self.string()?)
                } else {
                    None
                },
                meta: if annotated {
                    use bincode::Options as _;
                    let length = self.u32()?;
                    plain_vector = length & PLAIN_VECTOR != 0;
                    let len = (length & !(STANDALONE | PLAIN_VECTOR)) as usize;
                    let data = self.take(len)?;
                    let (session_id, turn_index, timestamp_ms, role, tags, namespace, entities) =
                        bincode::DefaultOptions::new()
                            .with_limit(len as u64)
                            .deserialize(data)
                            .map_err(|_| Error::Corrupt("invalid memory metadata".into()))?;
                    Some(Box::new(MemoryMeta {
                        session_id,
                        turn_index,
                        timestamp_ms,
                        role,
                        tags,
                        namespace,
                        entities,
                        standalone: length & STANDALONE != 0,
                    }))
                } else {
                    None
                },
            },
            3 if !annotated => Operation::Retract {
                key: self.string()?,
                expected_id: self.string()?,
            },
            _ => return Err(Error::Corrupt("unknown mutation type".into())),
        };
        let ambiguous = matches!(tag, 4 | 5 | 8 | 9)
            && matches!(&operation, Operation::Write { key, meta: Some(m), .. } if m.scoped_empty_session(key));
        if plain_vector && !ambiguous {
            return Err(Error::Corrupt("unexpected plain vector flag".into()));
        }
        Ok((operation, ambiguous && !plain_vector))
    }

    fn end(&self) -> Result<()> {
        if self.offset != self.payload.len() {
            return Err(Error::Corrupt("extra bytes after mutation data".into()));
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "engine"))]
pub(crate) fn scoped_vector_frame(key: &str, legacy: bool) -> Result<Vec<u8>> {
    let m = crate::Memory {
        id: key.into(),
        key: key.into(),
        body: "bread".into(),
        ..Default::default()
    }
    .with_metadata(MemoryMeta {
        namespace: Some("team".into()),
        ..Default::default()
    });
    let mut payload = encode_batch(&[Mutation::Put(m)], Some(&[Some(&[1.; 32])]))?;
    // The pre-upgrade frame is byte-identical except for the metadata flag.
    let mut reader = Decoder {
        payload: &payload,
        offset: 13,
    };
    for _ in 0..4 {
        reader.string()?;
    }
    let offset = reader.offset;
    let length = reader.u32()?;
    assert_ne!(length & PLAIN_VECTOR, 0);
    if legacy {
        payload[offset..offset + 4].copy_from_slice(&(length & !PLAIN_VECTOR).to_le_bytes());
    }
    assert_eq!(decode_batch(&payload)?.1[0].legacy_context, legacy);
    Ok(payload)
}

#[test]
fn legacy_metadata_bytes_stay_stable_and_standalone_round_trips() -> Result<()> {
    // Frozen seven-field encoding from the pre-standalone format, including
    // a signed timestamp, namespace and both repeated fields.
    let legacy = b"\x01\x01S\x01\x07\x01\x11\x01\x01u\x01\x01x\x01\x01a\x01\x01e";
    for standalone in [false, true] {
        let meta = MemoryMeta {
            session_id: Some("S".into()),
            turn_index: Some(7),
            timestamp_ms: Some(-9),
            role: Some("u".into()),
            tags: vec!["x".into()],
            namespace: Some("a".into()),
            entities: vec!["e".into()],
            standalone,
        };
        let json = serde_json::to_value(&meta).unwrap();
        assert_eq!(json.get("standalone").is_some(), standalone);
        assert_eq!(serde_json::from_value::<MemoryMeta>(json).unwrap(), meta);
        let binary = bincode::serialize(&meta).unwrap();
        assert_eq!(bincode::deserialize::<MemoryMeta>(&binary).unwrap(), meta);
        let memory = crate::Memory {
            id: "a".into(),
            key: "k".into(),
            body: "x".into(),
            ..Default::default()
        }
        .with_metadata(meta.clone());
        let payload = encode_entries(&[Mutation::Put(memory)], None, VectorStorage::Fp32)?;
        let length = legacy.len() as u32 | if standalone { STANDALONE } else { 0 };
        // Batch header, tag, four length-prefixed strings with three bytes of data.
        let at = 12 + 1 + 4 * 4 + 3;
        assert_eq!(&payload[at..at + 4], &length.to_le_bytes());
        assert_eq!(&payload[at + 4..], legacy);
        let (_, entries) = decode_batch(&payload)?;
        let Operation::Write { meta: decoded, .. } = &entries[0].operation else {
            unreachable!()
        };
        assert_eq!(decoded.as_deref(), Some(&meta));
    }
    Ok(())
}
