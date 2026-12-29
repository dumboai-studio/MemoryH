import assert from 'node:assert/strict'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { MemoryH } from '../index.js'

async function directory(t) {
  const dir = await mkdtemp(join(tmpdir(), 'memoryh-node-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  return dir
}

test('concurrent retries, draining close and durable receipts across reopen', async t => {
  const dir = await directory(t)
  const db = await MemoryH.open(dir)
  const args = { key: 'prefs.editor', body: 'Use vim', request_id: 'save-1' }
  const writes = Array.from({ length: 4 }, () => db.remember(args))
  const closed = db.close()
  assert.equal(db.close(), closed)
  await assert.rejects(db.recall({ query: 'editor' }), /closed/)
  const results = await Promise.all(writes)
  assert.equal(new Set(results.map(r => r.id)).size, 1)
  await closed

  const next = await MemoryH.open(dir)
  try {
    assert.equal((await next.remember(args)).replayed, true)
    await assert.rejects(next.remember({ ...args, body: 'changed' }), /request_id/)
    const [record] = (await next.recall({ query: 'vim', max_chars: 3 })).records
    assert.equal(record.kind, 'preference')
    assert.equal(record.truncated, true)
    assert.equal(record.id, results[0].id)
    assert.equal((await next.audit()).revision, 1)
  } finally {
    await next.close()
  }
})

test('scoped search, pagination and version history use the same store', async t => {
  const dir = await directory(t)
  const db = await MemoryH.open(dir, { namespace: 'team' })
  try {
    await assert.rejects(MemoryH.open(dir), /already open/)
    const key = 'team/a'
    const first = await db.put({ key, id: 'v1', body: 'needle', timestamp_ms: 1789112192324 })
    await db.put({ key: 'team/b', body: 'needle' })
    await db.put({ key: 'personal/a', body: 'needle', namespace: 'personal' })
    assert.equal((await db.search({ query: 'needle' })).count, 2)
    await assert.rejects(db.search({ query: 'needle', limit: 1 }), /limit/)
    const page = await db.listMemories({ limit: 1 })
    assert.equal(page.records[0].meta.timestamp_ms, 1789112192324)
    const rest = await db.listMemories({ after: page.next_after })
    assert.deepEqual(rest.records.map(r => r.key), ['team/b'])
    assert.equal(rest.next_after, null)
    const edit = { key, expected_id: first.id, body: 'updated' }
    const updated = await db.replace(edit)
    await assert.rejects(db.replace(edit), /conflict/)
    await db.retract({ key, expected_id: updated.id })
    assert.equal((await db.get({ key })).found, false)
    assert.equal((await db.get({ key, revision: first.revision })).record.body, 'needle')
    assert.equal((await db.get({ id: updated.id })).record.body, 'updated')
    const { versions } = await db.audit({ key, include_records: true })
    assert.deepEqual(versions.map(v => v.id), [first.id, updated.id, null])
    assert.equal(versions[0].record.body, 'needle')
    await db.compact()
  } finally {
    await db.close()
  }
})

test('invalid model settings cannot silently open a keyword store', async t => {
  const dir = await directory(t)
  const config = join(dir, 'missing.toml')
  await assert.rejects(MemoryH.open(dir, { config }), /engine mode/)
  await assert.rejects(MemoryH.open(dir, { mode: 'engine', config }), /missing.toml/)
})

test('Graph Beta cannot open a store as an engine or bypass the store guard', async t => {
  const dir = await directory(t)
  await assert.rejects(MemoryH.open(dir, { graph: true }), /requires engine mode/)
  const db = await MemoryH.open(dir)
  try {
    await assert.rejects(db.graph(), /requires engine mode/)
    await assert.rejects(db.related({ memory_id: 'a' }), /requires engine mode/)
  } finally {
    await db.close()
  }
})

const config = process.env.MEMORYH_TEST_NODE_CONFIG

test('Graph Beta uses the engine scope, checks arguments and drains before close', { skip: !config }, async t => {
  const dir = await directory(t)
  // Keep the fixture ungrouped even on hosts configured for background distillation.
  const original = process.env.MEMORYH_DERIVED_VIEWS
  process.env.MEMORYH_DERIVED_VIEWS = '0'
  t.after(() => {
    if (original === undefined) delete process.env.MEMORYH_DERIVED_VIEWS
    else process.env.MEMORYH_DERIVED_VIEWS = original
  })
  const options = { mode: 'engine', namespace: 'work', config }
  const db = await MemoryH.open(dir, { ...options, graph: true })
  try {
    await db.put({ id: 'a', key: 'work/a', body: 'Atlas checkout', tags: ['ui'], timestamp_ms: 25 })
    await db.put({ id: 'b', key: 'work/b', body: 'Composer layout' })
    await db.put({ id: 'c', key: 'personal', body: 'Private note', namespace: null })
    const first = await db.graph({ limit: 1 })
    assert.equal(first.next_after, 'memory:a')
    assert.equal(first.nodes[0].memory_id, 'a')
    assert.deepEqual((await db.graph({ after: first.next_after })).nodes.map(n => n.memory_id), ['b'])
    assert.deepEqual((await db.graph({ namespace: null })).nodes.map(n => n.memory_id), ['c'])
    assert.deepEqual((await db.graph({ node_id: 'memory:c' })).nodes, [])
    assert.deepEqual((await db.graph({ tags: ['ui'], as_of_ms: 24 })).nodes, [])
    assert.deepEqual((await db.graph({ node_id: 'memory:a', tags: ['ui'], as_of_ms: 25 })).nodes, first.nodes)
    assert.deepEqual(await db.related({ memory_id: 'a' }), [])
    await assert.rejects(db.graph({ namespce: 'work' }), /namespce/)
    await assert.rejects(db.graph({ question_date: 'bad' }), /question_date/)
    await assert.rejects(db.graph({ limit: 101 }), /limit/)
    await assert.rejects(db.related({ node_id: 'memory:a' }), /node_id/)
    await assert.rejects(db.related({}), /memory_id/)
    const pending = db.graph()
    const closing = db.close()
    assert.equal((await pending).nodes.length, 2)
    await closing
    await assert.rejects(db.graph(), /closed/)
  } finally {
    await db.close()
  }

  const off = await MemoryH.open(dir, { ...options, graph: false })
  try {
    await assert.rejects(off.graph(), /Graph Beta is disabled/)
    await assert.rejects(off.related({ memory_id: 'a' }), /Graph Beta is disabled/)
    assert.equal((await off.listMemories()).records.length, 2)
  } finally {
    await off.close()
  }
})

test('model-backed Chinese recall and read-only keyword reopen', { skip: !config }, async t => {
  const dir = await directory(t)
  const db = await MemoryH.open(dir, { mode: 'engine', config })
  try {
    await db.remember({ key: 'mobile', body: '支付按钮要避开底部手势条。', standalone: true })
    await db.remember({ key: 'drink', body: '我不喝咖啡。', standalone: true })
    const result = await db.recall({ query: '手机付款按键被遮挡怎么办？', top_k: 1 })
    assert.equal(result.mode, 'engine')
    assert.equal(result.records[0].key, 'mobile')
  } finally {
    await db.close()
  }
  const reader = await MemoryH.open(dir)
  try {
    assert.equal((await reader.audit()).read_only, true)
    await assert.rejects(reader.remember({ key: 'x', body: 'x' }), /read-only/)
  } finally {
    await reader.close()
  }
})

test('remember reuses the matching active key without creating an alias', async t => {
  const db = await MemoryH.open(await directory(t), { namespace: 'work' })
  try {
    const first = await db.remember({ key: 'first', body: 'Test both themes' })
    const duplicate = await db.remember({ key: 'second', body: 'Test both themes' })
    assert.equal(duplicate.status, 'duplicate')
    assert.equal(duplicate.written, false)
    assert.equal(duplicate.key, 'first')
    assert.equal(duplicate.id, first.id)
    assert.equal((await db.audit()).revision, 1)
  } finally {
    await db.close()
  }
})

test('apply commits one ordered batch and stale edits leave no prefix', async t => {
  const db = await MemoryH.open(await directory(t), { namespace: 'team' })
  try {
    const { revision, results } = await db.apply({ mutations: [
      { op: 'put', key: 'prefs.editor', id: 'vim', body: 'vim', tags: ['ui'] },
      { op: 'replace', key: 'prefs.editor', expected_id: 'vim', body: 'nano' },
      { op: 'put', key: 'scratch', id: 'temporary', body: 'discard' },
      { op: 'retract', key: 'scratch', expected_id: 'temporary' }
    ] })
    assert.deepEqual(results.map(r => r.revision), [revision, revision, revision, revision])
    assert.equal(results[1].supersedes, 'vim')
    assert.equal(results[3].retracted_id, 'temporary')
    await assert.rejects(db.apply({ mutations: [
      { op: 'put', key: 'uncommitted', body: 'skipped' },
      { op: 'retract', key: 'prefs.editor', expected_id: 'vim' }
    ] }), /conflict/)
    const { records } = await db.listMemories()
    assert.deepEqual(records.map(r => r.key), ['prefs.editor'])
    assert.deepEqual(records[0].meta.tags, ['ui', 'preference'])
    assert.equal(records[0].id, results[1].id)
    assert.deepEqual((await db.listMemories({ tags: ['ui', 'preference'] })).records, records)
    assert.deepEqual((await db.listMemories({ tags: ['ui', 'missing'] })).records, [])
  } finally {
    await db.close()
  }
})
