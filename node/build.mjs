import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync } from 'node:fs'

// Keep the original Mach-O layout on Apple Silicon, as for the Python extension.
const flags = process.platform === 'darwin' ? [
  '--config', 'profile.release.package.memoryh.strip="none"',
  '--config', 'profile.release.package.memoryh-node.strip="none"',
] : []
const output = execFileSync('cargo', [
  'build', '--locked', '--release', '-p', 'memoryh-node',
  '--message-format=json-render-diagnostics', ...flags,
], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] })

// Ask Cargo for the actual path, including custom target directories.
const addon = output.trim().split('\n').map(line => JSON.parse(line)).find(
  entry => entry.reason === 'compiler-artifact' && entry.target.name === 'memoryh_node'
)
if (!addon) throw new Error('Missing memoryh-node build artifact')
mkdirSync('native', { recursive: true })
const binary = addon.filenames.find(path => /\.(dylib|so|dll)$/.test(path))
copyFileSync(binary, `native/${process.platform}-${process.arch}.node`)
copyFileSync('../LICENSE', 'LICENSE')
