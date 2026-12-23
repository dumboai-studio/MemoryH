import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'
import { mkdtemp, mkdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createRequire } from 'node:module'
import { test } from 'node:test'
import { isMlxReady, mlxEnvironment, setupMlxSync } from '../mlx.js'

const apple = process.platform === 'darwin' && process.arch === 'arm64'
const require = createRequire(import.meta.url)

test('checking setup does not load the addon, change paths or create model files', async t => {
  const root = await mkdtemp(join(tmpdir(), 'memoryh models-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const models = join(root, 'models')
  assert.equal(isMlxReady(models), false)
  assert.equal(existsSync(models), false)
  assert.equal(require.cache[require.resolve('../index.js')], undefined)
  if (!apple) {
    assert.throws(() => setupMlxSync(models), /Apple Silicon/)
    assert.throws(() => mlxEnvironment(models), /Apple Silicon/)
    return
  }
  const before = process.env.MEMORYH_SCANN_LIB
  const env = mlxEnvironment(models)
  assert.equal(env.MEMORYH_MODEL_DIR, models)
  assert.equal(env.MEMORYH_MLX_LIB, join(models, 'mlx-native/libmemoryh-mlx-ffi.dylib'))
  assert.equal(process.env.MEMORYH_SCANN_LIB, before)
  if (!existsSync(env.MEMORYH_SCANN_LIB)) return // addon-only development build
  for (const [dir, files] of [
    ['mlx-native', ['libmlx.dylib', 'mlx.metallib', 'libmemoryh-mlx-ffi.dylib']],
    ...['qwen', 'yuanbao'].map(dir => [dir, ['config.json', 'tokenizer.json', 'model.safetensors']]),
  ]) {
    await mkdir(join(models, dir), { recursive: true })
    for (const file of files) {
      assert.equal(isMlxReady(models), false)
      await writeFile(join(models, dir, file), '')
    }
  }
  assert.equal(isMlxReady(models), true)
})
