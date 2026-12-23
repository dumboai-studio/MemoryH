/** Resolve paths for the local MLX engine without modifying process.env. */
export function mlxEnvironment(modelDir: string): {
  MEMORYH_MODEL_DIR: string
  MEMORYH_MLX_LIB: string
  MEMORYH_SCANN_LIB: string
}
/** Check for installed files without loading the native addon or any models. */
export function isMlxReady(modelDir: string): boolean
/** Verify and prepare the Metal runtime and models. Call from a setup command. */
export function setupMlxSync(modelDir: string): void
