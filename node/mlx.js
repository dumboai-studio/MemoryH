'use strict'

// This entry point also serves apps that check setup before loading the addon.
const { execFileSync } = require('node:child_process')
const { existsSync } = require('node:fs')
const { join, resolve } = require('node:path')

const supported = process.platform === 'darwin' && process.arch === 'arm64'
const runtime = join(__dirname, 'native/darwin-arm64')
const scann = join(runtime, 'lib/libscann_core.dylib')
const adapter = 'mlx-native/libmemoryh-mlx-ffi.dylib'

function mlxEnvironment(modelDir) {
  if (!supported) throw new Error('MLX requires an Apple Silicon Mac')
  if (!modelDir) throw new TypeError('A model directory is required')
  const models = resolve(modelDir)
  return {
    MEMORYH_MODEL_DIR: models,
    MEMORYH_MLX_LIB: join(models, adapter),
    MEMORYH_SCANN_LIB: scann,
  }
}

function isMlxReady(modelDir) {
  if (!supported || !existsSync(scann)) return false
  const { MEMORYH_MODEL_DIR: models } = mlxEnvironment(modelDir)
  return [adapter, 'mlx-native/libmlx.dylib', 'mlx-native/mlx.metallib']
    .every(file => existsSync(join(models, file))) &&
    ['qwen', 'yuanbao'].every(model => ['config.json', 'tokenizer.json', 'model.safetensors']
      .every(file => existsSync(join(models, model, file))))
}

function setupMlxSync(modelDir) {
  const { MEMORYH_MODEL_DIR: models } = mlxEnvironment(modelDir)
  const options = { cwd: runtime, stdio: 'inherit' }
  execFileSync('/usr/bin/shasum', ['-a', '256', '-c', 'SHA256SUMS'], options)
  // The adapter must sit next to Apple's libmlx for @loader_path resolution.
  execFileSync('/bin/bash', ['-c', 'umask 077; exec /bin/bash scripts/prepare-mlx.sh "$1"', 'memoryh', models], options)
  if (!isMlxReady(models)) throw new Error('Incomplete MLX setup')
}

exports.mlxEnvironment = mlxEnvironment
exports.isMlxReady = isMlxReady
exports.setupMlxSync = setupMlxSync
