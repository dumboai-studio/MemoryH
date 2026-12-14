# 会话前文与检索一致性验收

## 对外约定

MemoryEngine 默认以一次查询固定的已提交版本、可见范围和绑定的文档编码器为准。先按命名空间、标签、时间和排除条件选择活跃原文，再按会话坐标构造输入。独立记录不继承前文。同一会话向前最多 16 轮，按从近到远取 8 个非空来源，有序去重，最多保留 12 个实体。正文、角色、日期和前文按写入时相同的格式编码。原始 Store 接收调用方提供的向量，没有编码器，仍由调用方负责向量语义。两种入口共享词法规则。

原始日志保留写入时的版本和向量，包含同批中更早写入的影响。检索可以复用与本次输入相符的向量。输入失效时，旧分数不得参与候选截断、补位或重排。有效向量必须能进入竞争，即使旧分数在候选池外、词法无命中或可选复算预算为零。需要的新向量无法取得时返回错误。查询不能看见未提交的中间版本。

### 通过条件

| 类别 | 必须满足 |
| --- | --- |
| 独立重建 | 用公开 API 将最终可见原文按会话顺序写入空库，不读取被测索引的前文、变更标记或缓存。确定性编码器下，逐条核对实际输入及候选资格。固定间隔分数的样例要求向量首条、词法命中和最终首条一致。浮点误差、量化与近似分区的排序精度另测。 |
| 事务与历史 | 保持最终可见版本、模型及查询相同，比较一次提交、手动切分、128 条自动分批、临时同名来源两种撤回顺序、同键替换与撤回重写、跨会话和命名空间迁移。旧向量能否复用只取决于输入。版本历史、写入时编码和中间提交可见性按真实操作保留。 |
| 可见性 | 默认、具名、标签、时间、排除标签和组合范围逐一对照。没有隐藏任何记录的范围条件不得改变前文有效性。至少覆盖 128 条竞争记录、FP32 和 CompactSq8、预算 0 和 16。 |
| 持久化 | 热读、重开、压缩、仅 WAL 重放和旧检查点升级后结果一致。缺失、损坏、错配的派生向量不能导致旧分数复活。更新不新增用户版本、不改写既有原始历史。旧快照回填不能污染新输入。 |
| 词法 | 正文总词数为零时，仍能查到可见继承实体。额外写入或撤回无关正文不能让该唯一匹配消失。覆盖全库、标签及隐藏来源。 |
| 成本 | 顺序追加不为既有后文重复编码。一次提交只处理受影响的旧、新坐标向后 16 轮内的活跃行，按最终输入去重。64 个会话共 960 条变化记录，每条不同输入正常刷新一次。完成刷新后，首次查询、重复查询和压缩重开均不重新编码这些前文，关闭内存 LRU 也一样。显式过滤形成的额外输入按需计算。可选 SQ8 复算单独计数，不超过每问预算。 |
| 质量 | 检索回归和 LongMemEval-S 500 题分别报告，记录实际执行范围、可比基线与差异。受控模型和历史答题结果不能代替新版本的端到端成绩。 |

### 验收方法

小规模属性测试和随机写入序列每次提交后从原始事实重新推导预期。独立空库对照不调用生产代码的失效判定。保存失败种子、操作顺序和范围。性能单独记录写入时新增的编码文本数、查询时新增的编码文本数、持久化体积与耗时。遇到差异先定位违反的约定；若要调整业务语义，先更新约定及独立对照。

## 验收入口

[独立重建用例](../tests/context_rebuild.rs)从公开接口写入、过滤和检索。它在另一目录把保留的原文按会话顺序写入空库，检查受控模型收到的文本、关键词排名和向量候选。主样例里旧前文会让 `D:3` 落在 128 条干扰记录之外，去掉该前文后 `D:3` 必须排第一。两种写法、两种移出顺序、四种事务切分、两种格式和两个预算共 64 组。另用随机编辑后的 180 个视图逐一和空库比较。FP32 样例分数容差为 `1e-6`，包含量化向量的样例为 `0.01`。这些容差只用于此处的固定测试向量。

[逐行参考模型](../src/retrieval/consistency.rs)保存每个版本写入时的有序实体，每次提交后从活跃原文直接计算新的窗口。它不维护替代关系或生产索引中的失效状态。测试穷举 151,808 种来源排除组合，再用随机操作核对每次提交和重开后的实际输入与失效集合。[事务切分测试](../src/retrieval/consistency/cuts.rs)在同一写入流的四个位置枚举 16 种切分，包含 40 组会话和两种格式，共 1,280 组。

[批量写入测试](../tests/engine_visibility/source_changes.rs)记录 960 条真实送入回调的文本。[引擎切分测试](../tests/engine_visibility/transaction_cuts.rs)覆盖一次写入、手动切分、中间压缩重开、自动分批和仅回放 WAL。[BM25 用例](../tests/store.rs)检查空词表、标签、撤回和重开。[并发及故障测试](../tests/context_rebuild.rs)检查不同写入方各自刷新的范围、旧读者延迟回填、提交后推理失败、缓存损坏、跨批去重和导入只提交前缀。

下列核心用例使用临时目录、固定回调与 CPU 扫描，无需远端模型。将 `MEMORYH_TEST_CONTEXT_CASES` 设为 `1`、`MEMORYH_TEST_CONTEXT_SEED` 设为失败种子可单独重放。

```sh
cargo test --locked --release --all-features --lib retrieval::consistency::
cargo test --locked --release --all-features --lib retrieval::tests::context_tests
cargo test --locked --release --all-features --test context_rebuild --test engine_visibility
cargo test --locked --release --test store inherited_terms_survive_an_empty_visible_body_vocabulary
cargo test --locked --release --features mcp --bin memoryh-mcp inherited_keyword
MEMORYH_TEST_CONTEXT_SEED=0 MEMORYH_TEST_CONTEXT_CASES=256 \
  cargo test --locked --release --all-features --lib randomized_writes_match_a_full_rebuild_after_every_commit
```

有本地模型时，单独运行 `qwen_matches_independent_literal_inputs_after_edit_filter_and_retraction`。它把日期、角色和前文手写进独立记录的正文，在不提供会话元数据的空库中用 Qwen 建立对照。更正、标签过滤、压缩重开和撤回后，逐次核对目标在首个向量通道中的分数。参考记录使用 FP32，已修正的向量分数容差为 `1e-5`。设置 `ONNX_RUNTIME_LIB` 指向本机 CPU 运行库，或者指定 `MEMORYH_ENCODER_MPS_DIR` 使用 GGML。清除 `MEMORYH_EMBED_BASE_URL` 等远端模型配置后执行。

```sh
cargo test --locked --release --all-features --test context_rebuild qwen_matches -- --ignored --nocapture
```

[LongMemEval-S 检索程序](../benchmarks/suites/longmemeval/longmemeval-everos-retrieve.py)另用真实本地模型。选择新的 `MEMORYH_EVEROS_OUT` 和空的 `MEMORYH_EVEROS_SNAPSHOTS` 目录，核对冻结的源文件、二进制、输入数据及模型校验值。每题独立建库，检查 500 个唯一问题的 Top 20 原始发言和检索错误。证据覆盖率按[报告程序](../benchmarks/suites/longmemeval/longmemeval-everos-report.py)的定义统计，排除 30 道拒答题，要求覆盖一道题的全部标注会话才算命中。另记录前文打分、可选 SQ8 复算及有无清点降级。作答准确率需要额外完成生成和判分。
