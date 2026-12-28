//! Direct numeric addressing within sparse pages. Fully retired pages are released.
use std::sync::Arc;

const PAGE: u64 = 128;

#[derive(Clone, Default)]
pub(super) struct DocNames(im::HashMap<u64, Arc<Page>>);

#[derive(Clone, Default)]
struct Page {
    slots: Vec<Option<Arc<str>>>,
    lengths: Vec<u32>,
    live: u128,
    terms: usize,
}

impl DocNames {
    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.0
            .values()
            .flat_map(|page| page.slots.iter().filter_map(Option::as_deref))
    }
    pub fn insert(&mut self, doc: u64, name: Arc<str>, length: usize) {
        let page = Arc::make_mut(self.0.entry(doc / PAGE).or_default());
        let slot = (doc % PAGE) as usize;
        if page.slots.len() <= slot {
            page.slots.resize(slot + 1, None);
            page.lengths.resize(slot + 1, 0);
        }
        debug_assert!(page.slots[slot].is_none());
        page.slots[slot] = Some(name);
        page.live |= 1 << slot;
        page.lengths[slot] = length as u32;
        page.terms += length;
    }
    pub fn remove(&mut self, doc: &u64) {
        let key = *doc / PAGE;
        let page = Arc::make_mut(self.0.get_mut(&key).expect("live document page"));
        let slot = (*doc % PAGE) as usize;
        page.slots[slot] = None;
        page.live &= !(1 << slot);
        page.terms -= std::mem::take(&mut page.lengths[slot]) as usize;
        if page.live == 0 {
            self.0.remove(&key);
        }
    }
    pub fn live_mask(&self, page: u64) -> u128 {
        self.0.get(&page).map_or(0, |p| p.live)
    }

    /// Lengths are available even after the forward table is frozen. A full
    /// page takes one lookup, and a partial page touches only matching slots.
    pub fn terms(&self, page: u64, mut bits: u128) -> usize {
        let page = &self.0[&page];
        debug_assert_eq!(bits & !page.live, 0);
        if bits == page.live {
            return page.terms;
        }
        let mut terms = 0;
        while bits != 0 {
            terms += page.lengths[bits.trailing_zeros() as usize] as usize;
            bits &= bits - 1;
        }
        terms
    }
    pub(super) fn get(&self, doc: u64) -> Option<&str> {
        self.shared(doc).map(AsRef::as_ref)
    }
    pub(super) fn shared(&self, doc: u64) -> Option<&Arc<str>> {
        self.0
            .get(&(doc / PAGE))?
            .slots
            .get((doc % PAGE) as usize)?
            .as_ref()
    }
    pub fn contains_key(&self, doc: &u64) -> bool {
        self.get(*doc).is_some()
    }
}
impl std::ops::Index<&u64> for DocNames {
    type Output = str;
    fn index(&self, doc: &u64) -> &str {
        self.get(*doc).expect("live document number")
    }
}

// Four-byte document handles on the normal path. Rare histories beyond u32::MAX
// use a sparse overflow table while preserving their on-disk 64-bit generations.
#[derive(Clone, Default)]
pub(super) struct VectorIds {
    small: im::OrdMap<u64, u32>,
    overflow: im::HashMap<u64, u64>,
}
impl VectorIds {
    pub fn insert(&mut self, generation: u64, number: u64) {
        self.small
            .insert(generation, u32::try_from(number).unwrap_or(u32::MAX));
        if number >= u64::from(u32::MAX) {
            self.overflow.insert(generation, number);
        }
    }
    pub fn remove(&mut self, k: &u64) {
        self.small.remove(k);
        self.overflow.remove(k);
    }
    pub fn get(&self, k: &u64) -> u64 {
        self.try_get(k).expect("live vector generation")
    }
    pub fn try_get(&self, k: &u64) -> Option<u64> {
        let n = *self.small.get(k)?;
        if n == u32::MAX {
            self.overflow.get(k).copied()
        } else {
            Some(u64::from(n))
        }
    }
    #[cfg(all(feature = "engine", test))]
    pub fn len(&self) -> usize {
        self.small.len()
    }
    pub fn range(&self, r: impl std::ops::RangeBounds<u64>) -> impl Iterator<Item = u64> + '_ {
        self.small.range(r).map(|(k, _)| *k)
    }
}
