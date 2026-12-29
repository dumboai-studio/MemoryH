type Mode = 'store' | 'engine'
type VectorStorage = 'fp32' | 'compact_sq8'
type Scope = { namespace?: string | null }

export type OpenOptions = {
  namespace?: string
  vector_storage?: VectorStorage
  cache_bytes?: number
  segment_bytes?: number
} & (
  | { mode?: 'store', config?: never, threads?: never, graph?: false }
  | {
      mode: 'engine'
      config?: string
      threads?: number
      /** Beta. Overrides MEMORYH_GRAPH for this engine. Disabled by default. */
      graph?: boolean
    }
)

export interface Metadata {
  namespace: string | null
  tags: string[]
  entities: string[]
  session_id: string | null
  role: string | null
  turn_index: number | null
  timestamp_ms: number | null
  standalone?: boolean
}

export interface Write extends Partial<Metadata> {
  key: string
  body: string
  source?: string
}

export type Mutation =
  | (Write & { op: 'put', id?: string })
  | (Write & { op: 'replace', id?: string, expected_id: string })
  | { op: 'retract', key: string, expected_id: string }

export type MutationResult =
  | (Version & { status: 'committed' })
  | (Version & { status: 'replaced', supersedes: string })
  | { status: 'retracted', key: string, revision: number, retracted_id: string }

export type RememberResult =
  | (Version & {
      status: 'created' | 'replaced' | 'unchanged'
      replayed?: boolean
      active?: boolean
    })
  | (Version & {
      status: 'duplicate'
      written: false
      replayed?: boolean
      active?: boolean
    })
  | {
      status: 'similar_found'
      written: false
      confirmation_token: string
      candidates: Array<Version & { body: string }>
    }

interface QueryScope extends Scope {
  tags?: string[]
  question_date?: string
  as_of_ms?: number
}

export interface Search extends QueryScope {
  query: string
  top_k?: number
  hybrid?: boolean
}

/** Beta. Use node_id for expansion and next_after from the previous page for pagination. */
export interface GraphQuery extends QueryScope {
  node_id?: string
  after?: string
  limit?: number
}

export interface RelatedQuery extends QueryScope {
  memory_id: string
  limit?: number
}

export type GraphNode =
  | { kind: 'topic' | 'entity', id: string, label: string }
  | { kind: 'memory', id: string, memory_id: string, key: string, body: string }

export interface GraphEdge {
  from: string
  to: string
  source_ids: string[]
}

export interface GraphPage {
  revision: number
  distilled_through_revision: number
  nodes: GraphNode[]
  edges: GraphEdge[]
  next_after: string | null
}

export interface RelationReason {
  node_id: string
  source_ids: string[]
}

export interface RelatedMemory {
  id: string
  key: string
  body: string
  reasons: RelationReason[]
}

interface Version {
  key: string
  id: string
  revision: number
  supersedes?: string
}

export interface MemoryRecord extends Version {
  body: string
  source: string
  meta?: Metadata
}

export interface RecallRecord extends Version {
  body: string
  kind: 'history' | 'preference' | 'project'
  reason: 'query' | 'background'
  truncated: boolean
  source?: string
  source_ids?: string[]
}

interface Hits<T> {
  mode: Mode
  count: number
  records: T[]
}

export interface SearchResult extends Hits<MemoryRecord> {
  delivery_blocks?: { text: string, anchor_ids: string[], source_ids: string[], line_sources?: string[][] }[]
  recomputed_vectors?: number
  scoped_vectors?: number
}

export interface History {
  key: string
  current_revision: number
  versions: Array<{ revision: number } & (
    | { action: 'write', id: string, record?: MemoryRecord }
    | { action: 'retract', id: null }
  )>
}

export interface StoreInfo {
  mode: Mode
  revision: number
  dir: string
  read_only: boolean
  default_namespace: string | null
  vector_storage: VectorStorage
}

export class MemoryH {
  private constructor()
  static open(path: string, options?: OpenOptions): Promise<MemoryH>

  remember(args: Write & {
    expected_id?: string, request_id?: string, confirm_distinct?: string
  }): Promise<RememberResult>
  recall(args: Search & {
    project?: string, include_preferences?: boolean, max_chars?: number
  }): Promise<Hits<RecallRecord>>
  search(args: Search): Promise<SearchResult>
  /** Beta. Read one page or expand a node. Requires graph-enabled engine mode. */
  graph(args?: GraphQuery): Promise<GraphPage>
  /** Beta. Find related originals by version ID, with supporting evidence. */
  related(args: RelatedQuery): Promise<RelatedMemory[]>
  listMemories(args?: { namespace?: string, tags?: string[], after?: string, limit?: number }): Promise<{
    records: MemoryRecord[], next_after: string | null
  }>
  get(args: { key: string, revision?: number } | { id: string }): Promise<
    { found: false } | { found: true, record: MemoryRecord }
  >
  audit(): Promise<StoreInfo>
  audit(args: { key: string, include_records?: boolean }): Promise<History>
  /** Commit 1–128 raw writes atomically. Results follow input order. */
  apply(args: { mutations: Mutation[] }): Promise<{ revision: number, results: MutationResult[] }>
  put(args: Write & { id?: string }): Promise<Version & { status: 'committed' }>
  replace(args: Write & { id?: string, expected_id: string }): Promise<Version & { status: 'replaced' }>
  retract(args: { key: string, expected_id: string }): Promise<{
    status: 'retracted', key: string, revision: number, retracted_id: string
  }>
  compact(args?: {
    compact_vectors?: boolean, keep_recent_fp32?: number, rotate_active?: boolean, archive_keep_recent?: number
  }): Promise<{
    compacted_segments: number, compacted_vectors: number, bytes_before: number, bytes_after: number,
    archived_segments: number
  }>
  close(): Promise<void>
}
