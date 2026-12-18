//! Tier C wire format. Tuple dictionary excludes the ten membership bits.
//! Sparse contiguous runs use a 6-bit dictionary index (63 escapes to u16).
use crate::preview::Transition;

pub const ROWS: usize = 1300;
pub type Row = [f32; 71];
pub type Error = &'static str;

// Original f32 projection. Invalid and unrepresentable components stay +0.
pub fn project(t: &Transition, mask: u32) -> Row {
    let mut row = [0.; 71];
    if t.activations_valid {
        row[..5].copy_from_slice(&[
            1.,
            mask as f32,
            t.played as f32,
            t.faces as f32,
            t.held as f32,
        ]);
    }
    for (k, v) in [t.cash, t.consumables.map(f64::from), t.cards.map(f64::from)]
        .into_iter()
        .enumerate()
    {
        if let Some(x) = v.filter(|&x| x.is_finite() && (x as f32) as f64 == x) {
            row[5 + 2 * k] = 1.;
            row[6 + 2 * k] = x as f32;
        }
    }
    for (slot, c) in row[11..].chunks_exact_mut(6).zip(&t.counters) {
        if c.valid
            && [c.chips, c.mult, c.x_mult, c.extra]
                .iter()
                .all(|&x| x.is_finite() && (x as f32) as f64 == x)
        {
            slot.copy_from_slice(&[
                1.,
                c.chips as f32,
                c.mult as f32,
                c.x_mult as f32,
                c.extra as f32,
                c.reset as u8 as f32,
            ]);
        }
    }
    row
}

#[derive(Default)]
pub struct Encoder {
    dictionary: Vec<Vec<u8>>,
    entries: Vec<(u16, u16, u16)>,
}

impl Encoder {
    pub fn push(&mut self, index: usize, t: &Transition, mask: u32) {
        assert!(index < ROWS && mask < 1024);
        let row = project(t, mask);
        // Two 71-bit maps: ones (including validity/reset), then raw f32 exceptions.
        let mut tuple = [0u8; 18 + 71 * 4];
        let mut len = 18;
        for (i, x) in row.iter().enumerate() {
            if i == 1 || x.to_bits() == 0 {
                continue;
            }
            let raw = *x != 1.;
            tuple[9 * raw as usize + i / 8] |= 1 << (i % 8);
            if raw {
                tuple[len..len + 4].copy_from_slice(&x.to_le_bytes());
                len += 4;
            }
        }
        if tuple[..9] == [0; 9] && len == 18 {
            return;
        }
        let key = &tuple[..len];
        let id = self
            .dictionary
            .iter()
            .position(|v| v == key)
            .unwrap_or_else(|| {
                self.dictionary.push(key.to_vec());
                self.dictionary.len() - 1
            });
        self.entries.push((index as u16, id as u16, row[1] as u16));
    }

    pub fn finish(mut self, capacity: usize) -> Result<Vec<u8>, Error> {
        self.entries.sort_unstable();
        let mut out = (self.dictionary.len() as u16).to_le_bytes().to_vec();
        for tuple in self.dictionary {
            out.extend(tuple);
        }
        let mut rest = self.entries.as_slice();
        while let Some(&(start, id, mask)) = rest.first() {
            let mut n = 1;
            while n < rest.len() && rest[n].0 == start + n as u16 {
                n += 1;
            }
            if n < rest.len() && rest[n].0 < start + n as u16 {
                return Err("duplicate action");
            }
            let repeated = rest[..n].iter().all(|&(_, d, m)| (d, m) == (id, mask));
            out.extend(start.to_le_bytes());
            out.extend(((n as u16) | ((repeated as u16) << 15)).to_le_bytes());
            for &(_, d, m) in &rest[..if repeated { 1 } else { n }] {
                out.extend(((d.min(63) << 10) | m).to_le_bytes());
                if d >= 63 {
                    out.extend(d.to_le_bytes());
                }
            }
            rest = &rest[n..];
        }
        if out.len() > capacity {
            return Err("tier-c capacity exceeded");
        }
        Ok(out)
    }
}

fn take<const N: usize>(input: &mut &[u8]) -> Result<[u8; N], Error> {
    input
        .split_off(..N)
        .ok_or("truncated tier-c")?
        .try_into()
        .map_err(|_| "invalid field width")
}

/// Decode one decision, delivering only nonzero rows. Missing indices are all +0.
pub fn decode(mut input: &[u8], mut emit: impl FnMut(usize, Row)) -> Result<(), Error> {
    let count = u16::from_le_bytes(take(&mut input)?) as usize;
    if count > ROWS {
        return Err("oversized dictionary");
    }
    let mut dictionary = Vec::with_capacity(count);
    for _ in 0..count {
        let bits = take::<18>(&mut input)?;
        let mut row = [0.; 71];
        for (i, x) in row.iter_mut().enumerate() {
            let bit = 1 << (i % 8);
            if bits[i / 8] & bit != 0 {
                *x = 1.;
            }
            if bits[9 + i / 8] & bit != 0 {
                *x = f32::from_le_bytes(take(&mut input)?);
            }
        }
        dictionary.push(row);
    }
    let mut end = 0;
    while !input.is_empty() {
        let start = u16::from_le_bytes(take(&mut input)?) as usize;
        let run = u16::from_le_bytes(take(&mut input)?);
        let n = (run & 0x7fff) as usize;
        if n == 0 || start < end || start + n > ROWS {
            return Err("invalid action run");
        }
        end = start + n;
        let mut row = [0.; 71];
        for i in start..end {
            if i == start || run & 0x8000 == 0 {
                let word = u16::from_le_bytes(take(&mut input)?);
                let mut id = word >> 10;
                if id == 63 {
                    id = u16::from_le_bytes(take(&mut input)?);
                }
                row = *dictionary.get(id as usize).ok_or("invalid tuple index")?;
                row[1] = (word & 1023) as f32;
            }
            emit(i, row);
        }
    }
    Ok(())
}
