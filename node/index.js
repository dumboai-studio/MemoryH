'use strict'

const target = `${process.platform}-${process.arch}`
const native = require(`./native/${target}.node`)

class MemoryH {
  #handle
  #pending = new Set()
  #closing

  static async open(path, options = {}) {
    return new MemoryH(await native.open(path, options))
  }

  constructor(handle) {
    if (!(handle instanceof native.Handle)) throw new TypeError('Use MemoryH.open(path, options)')
    this.#handle = handle
  }

  async #call(name, args) {
    if (this.#closing) throw new Error('MemoryH is closed')
    const pending = this.#handle.call(name, args)
    this.#pending.add(pending)
    try {
      return await pending
    } finally {
      this.#pending.delete(pending)
    }
  }

  remember(args) { return this.#call('remember', args) }
  recall(args) { return this.#call('recall', args) }
  search(args) { return this.#call('search', args) }
  graph(args = {}) { return this.#call('graph', args) }
  related(args) { return this.#call('related', args) }
  listMemories(args = {}) { return this.#call('list', args) }
  get(args) { return this.#call('get', args) }
  audit(args = {}) { return this.#call('audit', args) }
  apply(args) { return this.#call('apply', args) }
  put(args) { return this.#call('put', args) }
  replace(args) { return this.#call('replace', args) }
  retract(args) { return this.#call('retract', args) }
  compact(args = {}) { return this.#call('compact', args) }

  close() {
    // Drain accepted work before releasing the directory lock, even if a call failed.
    return this.#closing ??= Promise.allSettled(this.#pending).then(async () => {
      await this.#handle.close()
    })
  }
}

exports.MemoryH = MemoryH
