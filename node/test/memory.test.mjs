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

const config = process.env.MEMORYH_TEST_NODE_CONFIG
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
