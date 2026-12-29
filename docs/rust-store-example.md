# Rust Store example / Rust 存储示例

[English README](../README.md) · [中文 README](../README.zh-CN.md)

## Embedded Store (`memoryh`)

Requires Rust **1.89+** (Edition 2024):

```toml
[dependencies]
memoryh = { git = "https://github.com/dumboai-studio/MemoryH.git" }
# Full semantic engine: features = ["engine"]
```

```rust
use memoryh::{Memory, Mutation, Options, Query, SearchMethod, SearchOptions, Store};

fn main() -> memoryh::Result<()> {
    let mut store = Store::open("memoryh-data", Options::default())?;

    // Write and atomically supersede: v1 hides from active search while staying auditable
    store.apply(&[Mutation::Put(Memory {
        id: "coffee-v1".into(),
        key: "prefs.coffee".into(),
        source: "2026-06-01".into(),
        body: "Iced Americano, no milk".into(),
        ..Memory::default()
    })])?;
    store.apply(&[Mutation::Replace {
        expected_id: "coffee-v1".into(),
        memory: Memory {
            id: "coffee-v2".into(),
            key: "prefs.coffee".into(),
            source: "2026-06-15".into(),
            body: "Hot oat-milk latte, no sugar".into(),
            ..Memory::default()
        },
    }])?;

    let hits = store.retrieve(
        &[Query { text: "oat-milk latte", embedding: None }],
        &SearchOptions::default(),
        SearchMethod::Keywords,
    )?;
    println!("Current: {}", hits[0].memory.body);
    println!("History: {}", store.get_by_id("coffee-v1")?.unwrap().memory.body);
    Ok(())
}
```
