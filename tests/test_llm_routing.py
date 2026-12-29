import importlib.util
import inspect
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.llm_routing import needs_bundled_splitter, routing_manifest


# Callback-based tests need only the two pinned tokenizers. The native
# integration can use either a full GGML installation or the ONNX CPU stack.
GGML = os.environ.get("MEMORYH_TEST_GGML_DIR")
TOKENIZERS = os.environ.get("MEMORYH_TEST_TOKENIZERS_DIR") or GGML
ONNX = os.environ.get("MEMORYH_TEST_ONNX_DIR")


class GenerationRoutingTest(unittest.TestCase):
    def test_reasoner_keeps_local_service_and_manifest_excludes_credentials(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(needs_bundled_splitter())
            self.assertEqual(routing_manifest(), {})
            os.environ.update(MEMORYH_REASONER_BASE_URL="https://proxy.example/v1",
                              MEMORYH_REASONER_MODEL="reasoner")
            self.assertTrue(needs_bundled_splitter())
            manifest = routing_manifest()
            os.environ["MEMORYH_REASONER_API_KEY"] = "fixture"
            os.environ["MEMORYH_REASONER_HEADERS"] = '{"x-key":"fixture"}'
            self.assertEqual(routing_manifest(), manifest)
            os.environ["MEMORYH_INVENTORY_BASE_URL"] = "https://inventory.example/v1"
            os.environ["MEMORYH_DISTILL_BASE_URL"] = "https://distill.example/v1"
            self.assertFalse(needs_bundled_splitter())
            self.assertNotEqual(routing_manifest(), manifest)

    @unittest.skipUnless(GGML or ONNX, "requires the engine Python extension and local models")
    def test_python_callbacks_with_native_retraction_and_as_of_search(self):
        from memoryh_store import MemoryEngine

        root = Path(__file__).resolve().parents[1] / "target"
        generated = threading.Event()

        def plan(request):
            self.assertEqual(request["role"], "plan")
            self.assertGreater(request["timeout_s"], 0)
            return {"intent": "lookup", "keywords": ["tea", "coffee"],
                    "subquestions": [], "bridge_needed": False}

        def distill(request):
            self.assertEqual(request["role"], "distill")
            generated.set()
            return {key: [] for key in request["schema"]["properties"]}

        env = {k: v for k, v in os.environ.items() if not k.startswith("MEMORYH_")}
        if GGML:
            env.update(MEMORYH_ENCODER_MPS_DIR=GGML, MEMORYH_YUANBAO_MPS_DIR=GGML,
                       MEMORYH_ENCODER_INSTANCES="1")
        models = root / "memoryh-models" if GGML else Path(ONNX)
        runtime = env.get("ONNX_RUNTIME_LIB", root / "ort-cpu/build/Release/libonnxruntime.1.32.0.dylib")
        with tempfile.TemporaryDirectory() as path, patch.dict(os.environ, env, clear=True):
            store = MemoryEngine(path, models / "qwen", models / ("yuanbao" if GGML else "reranker"),
                                 runtime, callbacks={"plan": ("remote_api", plan), "distill": ("remote_api", distill)})
            try:
                store.apply([("a", "D0:1", "2025-01-01", "user: My favorite drink was tea.", None),
                             ("b", "D1:1", "2025-08-01", "user: My favorite drink is coffee.", None)])
                def search():
                    return store.search("Which drink is my favorite?", 5, question_date="2025-02-01")
                self.assertEqual([row[0] for row in search()], ["a"])
                self.assertTrue(generated.wait(8))
                store.retract("D0:1", "a")
                self.assertEqual(search(), [])
            finally:
                store.close()


class HostInferenceTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("memoryh_store"), "requires the Python extension")
    def test_model_config_errors_precede_opening_the_store(self):
        import memoryh_store

        if not hasattr(memoryh_store, "MemoryEngine"):
            self.skipTest("requires the engine feature")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"HOME": tmp}, clear=True):
            data = Path(tmp) / "data"
            load = memoryh_store.MemoryEngine.from_config
            with self.assertRaisesRegex(RuntimeError, "no model configuration"):
                load(data)
            os.environ["MEMORYH_CONFIG"] = str(Path(tmp) / "missing.toml")
            with self.assertRaisesRegex(RuntimeError, "missing.toml"):
                load(data)
            explicit = Path(tmp) / "explicit.toml"
            explicit.write_text("[unknown]")
            with self.assertRaisesRegex(RuntimeError, "explicit.toml"):
                load(data, explicit)
            self.assertFalse(data.exists())

    @unittest.skipUnless(importlib.util.find_spec("memoryh_store"), "requires the Python extension")
    def test_engine_keyword_only_options_and_constructor_errors(self):
        import memoryh_store

        if not hasattr(memoryh_store, "MemoryEngine"):
            self.skipTest("requires the engine feature")
        engine = memoryh_store.MemoryEngine

        def keywords(method):
            return {name: p.default for name, p in inspect.signature(method).parameters.items()
                    if p.kind is inspect.Parameter.KEYWORD_ONLY}

        self.assertEqual(keywords(engine), dict(
            callbacks=None, cache_bytes=None, segment_bytes=None, embedding_space=None,
            embedding_dimension=1024, rerank_family="yuanbao", rerank_concurrency=1, vector_storage="fp32", graph=None,
        ))
        scope = dict(question_date=None, namespace=None, tags=None, as_of_ms=None)
        self.assertIsNone(keywords(engine.from_config)["graph"])
        self.assertEqual(keywords(engine.search), scope)
        self.assertEqual(keywords(engine.search_blocks), dict(scope, hybrid=False))
        with tempfile.TemporaryDirectory() as tmp:
            paths = [tmp] * 4
            with self.assertRaises(TypeError):
                engine(*paths, 4, None)
            for name, value in (("options", {}), ("callbacks", 5), ("vector_storage", None),
                                ("embedding_dimension", None), ("segment_bytes", "64")):
                with self.subTest(name=name), self.assertRaisesRegex(TypeError, name):
                    engine(*paths, **{name: value})
            with self.assertRaises(OverflowError):
                engine(*paths, rerank_concurrency=-1)

    @staticmethod
    def needle_callbacks():
        return {
            "embedding": ("remote_api", lambda req: [[1.] + [0.] * 1023 for _ in req["texts"]]),
            "rerank": ("remote_api", lambda req: [1.] * len(req["pairs"])),
            "plan": ("remote_api", lambda req: {
                "intent": "lookup", "keywords": ["needle"], "subquestions": [], "bridge_needed": False
            }),
        }

    @unittest.skipUnless(importlib.util.find_spec("memoryh_store"), "requires the Python extension")
    def test_agent_operations_share_versions_and_scope_with_raw_reads(self):
        import memoryh_store

        if not hasattr(memoryh_store, "MemoryEngine"):
            self.skipTest("requires the engine feature")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "MEMORYH_DERIVED_VIEWS": "0", "MEMORYH_QUERY_PLANNING": "0"
        }, clear=True):
            engine = memoryh_store.MemoryEngine(tmp, tmp, tmp, tmp, callbacks=self.needle_callbacks(),
                                                embedding_space="needle-v1", rerank_family="probability")
            try:
                key = "prefs.editor"
                saved = engine.remember(key, "needle vim", namespace="work", request_id="one")
                engine.remember("other", "needle emacs", namespace="personal")
                reply = engine.remember(key, "needle vim", namespace="work", request_id="one")
                self.assertTrue(reply["replayed"])
                self.assertEqual(engine.history(key), [(1, saved["id"])])
                records = engine.recall("needle", namespace="work", max_chars=6)["records"]
                self.assertEqual([(r["id"], r["kind"], r["body"]) for r in records],
                                 [(saved["id"], "preference", "needle")])
                self.assertEqual(engine.recall("needle", namespace="work", include_preferences=False)["count"], 0)
                self.assertEqual(engine.list_memories(namespace="work")["records"][0]["id"], saved["id"])
                batch = engine.apply_mutations([
                    {"op": "put", "id": "p1", "key": "color", "body": "blue", "tags": ["ui"],
                     "namespace": "work"},
                    {"op": "replace", "key": "color", "body": "green", "expected_id": "p1"},
                    {"op": "retract", "key": key, "expected_id": saved["id"]},
                ])
                self.assertEqual([r["revision"] for r in batch["results"]], [batch["revision"]] * 3)
                self.assertEqual(batch["results"][2]["retracted_id"], saved["id"])
                with self.assertRaisesRegex(ValueError, "conflict"):
                    engine.apply_mutations([
                        {"op": "put", "key": "partial", "body": "must not commit"},
                        {"op": "retract", "key": "color", "expected_id": "p1"},
                    ])
                self.assertFalse(engine.history("partial"))
                page = engine.list_memories(namespace="work", tags=["ui"])
                self.assertEqual([row["body"] for row in page["records"]], ["green"])
                self.assertEqual(engine.list_memories(namespace="work", tags=["preference"])["records"], [])
                with self.assertRaisesRegex(ValueError, "namespce"):
                    engine.remember(key, "bad", namespce="work")
            finally:
                engine.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                engine.recall("needle")

    @unittest.skipUnless(importlib.util.find_spec("memoryh_store"), "requires the Python extension")
    def test_graph_beta_is_opt_in_per_engine_and_independent_of_recall(self):
        import memoryh_store

        if not hasattr(memoryh_store, "MemoryEngine"):
            self.skipTest("requires the engine feature")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "MEMORYH_DERIVED_VIEWS": "0", "MEMORYH_QUERY_PLANNING": "0"
        }, clear=True):
            def opened(**options):
                return memoryh_store.MemoryEngine(tmp, tmp, tmp, tmp, callbacks=self.needle_callbacks(),
                                                  embedding_space="graph-v1", rerank_family="probability",
                                                  **options)

            engine = opened()
            try:
                saved = engine.remember("test", "needle")
                os.environ["MEMORYH_GRAPH"] = "1"
                with self.assertRaisesRegex(ValueError, "MEMORYH_GRAPH=1"):
                    engine.graph()
                with self.assertRaisesRegex(ValueError, "Graph Beta is disabled"):
                    engine.related(saved["id"])
                expected = engine.recall("needle")
            finally:
                engine.close()

            for flag, options, enabled in [("1", {}, True), ("1", {"graph": False}, False),
                                           ("0", {"graph": True}, True), ("0", {}, False)]:
                os.environ["MEMORYH_GRAPH"] = flag
                engine = opened(**options)
                try:
                    if enabled:
                        self.assertEqual(engine.graph()["nodes"][0]["memory_id"], saved["id"])
                        self.assertEqual(engine.related(saved["id"]), [])
                    else:
                        with self.assertRaisesRegex(ValueError, "disabled"):
                            engine.graph()
                    self.assertEqual(engine.recall("needle"), expected)
                    self.assertEqual(engine.history("test"), [(1, saved["id"])])
                finally:
                    engine.close()
            self.assertFalse((Path(tmp) / ".memoryh-views-v2").exists())

    @unittest.skipUnless(importlib.util.find_spec("memoryh_store"), "requires the Python extension")
    def test_graph_and_related_scope_and_standalone_leaves(self):
        import memoryh_store

        if not hasattr(memoryh_store, "MemoryEngine"):
            self.skipTest("requires the engine feature")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "MEMORYH_DERIVED_VIEWS": "0"
        }, clear=True):
            engine = memoryh_store.MemoryEngine(tmp, tmp, tmp, tmp, callbacks=self.needle_callbacks(),
                                                embedding_space="graph-v1", rerank_family="probability", graph=True)
            try:
                saved = engine.remember("release", "test both themes", namespace="work", standalone=True,
                                        timestamp_ms=25, tags=["ui"])
                self.assertEqual(engine.graph()["nodes"], [])
                self.assertEqual(engine.graph(namespace="work", as_of_ms=24)["nodes"], [])
                self.assertEqual(engine.graph(namespace="work", tags=["other"])["nodes"], [])
                page = engine.graph(limit=1, namespace="work", tags=["ui"], as_of_ms=25)
                self.assertEqual(page["nodes"], [dict(id="memory:" + saved["id"], kind="memory",
                                 key="release", memory_id=saved["id"], body="test both themes")])
                self.assertIsNone(page["next_after"])
                self.assertEqual(engine.graph(page["nodes"][0]["id"], namespace="work"), page)
                self.assertEqual(engine.related(memory_id=saved["id"], namespace="work"), [])
                with self.assertRaises(TypeError):
                    engine.graph(namespce="work")
                with self.assertRaises(ValueError):
                    engine.related("x", limit=0)
            finally:
                engine.close()

    @unittest.skipUnless(importlib.util.find_spec("memoryh_store"), "requires the Python extension")
    def test_cross_key_review_rechecks_versions_and_replays_confirmed_create(self):
        import memoryh_store

        if not hasattr(memoryh_store, "MemoryEngine"):
            self.skipTest("requires the engine feature")
        encoded, ranked = [], []

        def encode(req):
            encoded.extend(req["texts"])
            return [[1.] + [0.] * 31 for _ in req["texts"]]

        def rank(req):
            ranked.extend(req["pairs"])
            return [0.01 if q == "unrelated" else 0.99 for q, _ in req["pairs"]]

        callbacks = {"embedding": ("remote_api", encode), "rerank": ("remote_api", rank)}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "MEMORYH_DERIVED_VIEWS": "0"
        }, clear=True):
            def open_engine():
                return memoryh_store.MemoryEngine(tmp, tmp, tmp, tmp, callbacks=callbacks,
                                                 embedding_space="review-v1", embedding_dimension=32,
                                                 rerank_family="probability")

            engine = open_engine()
            args = dict(key="platform", body="Minimum iOS is now 17", namespace="work", request_id="ios")
            try:
                engine.remember("hidden", "Minimum iOS is now 17", namespace="private")
                first = engine.remember("ios", "Minimum iOS is 16", namespace="work")
                encoded.clear()
                duplicate = engine.remember("clone", "Minimum iOS is 16", namespace="work")
                self.assertEqual((duplicate["status"], duplicate["id"]), ("duplicate", first["id"]))
                self.assertFalse(encoded)
                found = engine.remember(**args)
                self.assertEqual(found["status"], "similar_found")
                self.assertFalse(found["written"])
                self.assertEqual(found["candidates"], [dict(key="ios", body="Minimum iOS is 16",
                                                             id=first["id"], revision=2)])
                self.assertEqual(engine.history("platform"), [])
                token = found["confirmation_token"]
                other = dict(args, key="alternative", request_id="other")
                self.assertEqual(engine.remember(**other, confirm_distinct=token)["status"], "similar_found")
                with self.assertRaises(ValueError):
                    engine.remember(**dict(args, tags=["changed"]), confirm_distinct=token)
                with self.assertRaises(ValueError):
                    engine.remember("ios", "overwrite", namespace="work", confirm_distinct=token)
                updated = engine.remember("ios", "Minimum iOS is 16.1", namespace="work",
                                          expected_id=first["id"])
                refreshed = engine.remember(**args, confirm_distinct=token)
                self.assertEqual(refreshed["status"], "similar_found")
                self.assertNotEqual(refreshed["confirmation_token"], token)
                self.assertEqual(refreshed["candidates"][0]["id"], updated["id"])
                self.assertEqual(engine.history("platform"), [])
                confirmed = dict(args, confirm_distinct=refreshed["confirmation_token"])
                created = engine.remember(**confirmed)
                self.assertEqual(created["status"], "created")
                self.assertEqual(engine.history("ios")[-1][1], updated["id"])
                self.assertEqual(engine.remember("other", "unrelated", namespace="work")["status"], "created")
                self.assertEqual(encoded.count("unrelated"), 1)
                engine.retract("platform", created["id"])
            finally:
                engine.close()
            encoded.clear()
            ranked.clear()
            engine = open_engine()
            try:
                replay = engine.remember(**confirmed)
                self.assertEqual(replay["id"], created["id"])
                self.assertTrue(replay["replayed"])
                self.assertFalse(replay["active"])
                self.assertFalse(encoded or ranked)
            finally:
                engine.close()

    @unittest.skipUnless(importlib.util.find_spec("memoryh_store"), "requires the Python extension")
    def test_only_earlier_writes_can_supply_a_missing_guard(self):
        import memoryh_store

        if not hasattr(memoryh_store, "MemoryEngine"):
            self.skipTest("requires the engine feature")
        calls = []

        def encode(request):
            calls.extend(request["texts"])
            return [[1.] + [0.] * 31 for _ in request["texts"]]

        callbacks = self.needle_callbacks()
        callbacks["embedding"] = ("remote_api", encode)
        old = ("old", "D:1", "", "I met Barbara", None)
        moved = ("new", "D:1", "", "moving away", "old")
        for method in ("apply", "ingest"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp, \
                    patch.dict(os.environ, {"MEMORYH_DERIVED_VIEWS": "0"}, clear=True):
                engine = memoryh_store.MemoryEngine(tmp, tmp, tmp, tmp, callbacks=callbacks,
                                                    embedding_space="guard-v1", embedding_dimension=32,
                                                    rerank_family="log_odds")
                try:
                    write = getattr(engine, method)
                    calls.clear()
                    with self.assertRaisesRegex(ValueError, "memory mutation conflict"):
                        write([moved, old], metadata=[{"namespace": "other"}, None])
                    self.assertEqual(calls, [])
                    self.assertEqual(engine.history("D:1"), [])
                    self.assertEqual(write([old, moved], metadata=[None, {"namespace": "other"}]), 1)
                    self.assertEqual(engine.get_at("D:1", 1)["id"], "new")
                finally:
                    engine.close()

    @unittest.skipUnless(importlib.util.find_spec("memoryh_store"), "requires the Python extension")
    def test_external_embedding_identity_follows_the_selected_encoder(self):
        import memoryh_store

        if not hasattr(memoryh_store, "MemoryEngine"):
            self.skipTest("requires the engine feature")
        http = dict(MEMORYH_EMBED_BASE_URL="http://127.0.0.1:1/v1", MEMORYH_EMBED_MODEL="basis-a")
        callbacks = self.needle_callbacks()
        ranking = {k: v for k, v in callbacks.items() if k != "embedding"}

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"MEMORYH_DERIVED_VIEWS": "0"}, clear=True):
            db = Path(tmp) / "store"

            def open_engine(adapters=ranking, **opts):
                return memoryh_store.MemoryEngine(db, tmp, tmp, tmp, callbacks=adapters,
                                                  rerank_family="log_odds", **opts)

            with self.assertRaisesRegex(ValueError, "embedding_space"):
                open_engine(callbacks)
            with self.assertRaisesRegex(RuntimeError, "callback or HTTP"):
                open_engine(embedding_space="basis-a")
            with self.assertRaisesRegex(RuntimeError, "callback or HTTP"):
                open_engine(embedding_dimension=1024)
            with self.assertRaisesRegex(RuntimeError, "dimension"):
                open_engine(callbacks, embedding_space=memoryh_store.FP16_MARKER, embedding_dimension=32)
            with patch.dict(os.environ, http):
                with self.assertRaisesRegex(RuntimeError, "MEMORYH_EMBED_SPACE"):
                    open_engine()
                with self.assertRaisesRegex(RuntimeError, "MEMORYH_EMBED_SPACE"):
                    open_engine(embedding_dimension=32)
                self.assertFalse(db.exists())
                open_engine(embedding_space="basis-a").close()
                self.assertTrue((db / "MEMORYH_EMBED_SPACE_basis-a").is_file())
                os.environ["MEMORYH_EMBED_MODEL"] = "basis-b"
                with self.assertRaisesRegex(RuntimeError, "different embedding space"):
                    open_engine(embedding_space="basis-b")
                os.environ["MEMORYH_EMBED_SPACE"] = "basis-b"
                with self.assertRaisesRegex(RuntimeError, "conflicts"):
                    open_engine(embedding_space="basis-a")
                os.environ["MEMORYH_EMBED_SPACE"] = "basis-a"
                os.environ["MEMORYH_EMBED_DIMENSION"] = "32"
                with self.assertRaisesRegex(RuntimeError, "conflicts"):
                    open_engine(embedding_dimension=1024)
                # The actual selected callback takes precedence over HTTP settings.
                engine = open_engine(callbacks, embedding_space="basis-a")
                try:
                    self.assertEqual(engine.apply([("a", "note", "", "needle", None)]), 1)
                finally:
                    engine.close()
                with self.assertRaisesRegex(RuntimeError, "different or unknown"):
                    open_engine()  # Environment's dimension is 32, the stored rows are 1024.
                os.environ["MEMORYH_EMBED_DIMENSION"] = "1024"
                open_engine().close()
                open_engine(embedding_space="basis-a", embedding_dimension=1024).close()
                os.environ["MEMORYH_EMBED_DIMENSION"] = "0"
                with self.assertRaisesRegex(RuntimeError, "positive"):
                    open_engine()
            with self.assertRaisesRegex(RuntimeError, "different embedding space"):
                open_engine(callbacks, embedding_space="basis-b")
            self.assertFalse((db / "MEMORYH_EMBED_SPACE_basis-b").exists())

    @unittest.skipUnless(TOKENIZERS, "requires the Python extension and tokenizers")
    def test_engine_search_options_validate_and_scope_both_result_formats(self):
        from memoryh_store import MemoryEngine

        assets = Path(TOKENIZERS)
        stamp = 1735689600000
        rows = [("match", "work", ["a", "b"], stamp), ("private", "private", ["a", "b"], stamp),
                ("missing", "work", ["a"], stamp), ("later", "work", ["a", "b"], stamp + 1)]
        scope = dict(question_date="2025-01-02", namespace="work", tags=["a", "b"], as_of_ms=stamp)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"MEMORYH_DERIVED_VIEWS": "0"}):
            engine = MemoryEngine(tmp, assets / "qwen", assets / "yuanbao", Path(tmp) / "absent-ort",
                                  callbacks=self.needle_callbacks(), embedding_space="needle-v1")
            try:
                engine.apply(
                    [(name, f"note.{name}", "", f"needle {name}", None) for name, *_ in rows],
                    metadata=[dict(namespace=ns, tags=tags, timestamp_ms=ms) for _, ns, tags, ms in rows],
                )
                self.assertEqual([r[0] for r in engine.search("needle", k=5, **scope)], ["match"])
                self.assertEqual(engine.search("needle", 5, **dict(scope, question_date="2024-12-31")), [])
                for hybrid in (False, True):
                    blocks = engine.search_blocks("needle", 5, hybrid=hybrid, **scope)
                    self.assertEqual([b["source_ids"] for b in blocks], [["match"]])
                for search in (engine.search, engine.search_blocks):
                    with self.assertRaises(TypeError):
                        search("needle", 5, "2025-01-02")
                    with self.assertRaisesRegex(TypeError, "namespce"):
                        search("needle", question_date="invalid", namespce="work")
                    with self.assertRaisesRegex(TypeError, "namespace"):
                        search("needle", tags="a", namespace=42)
                    with self.assertRaisesRegex(TypeError, "tags"):
                        search("needle", tags="a")
                    for date in ("invalid", "2025-01-01T00:00:00Z", "2025-02-29",
                                 "2025-+1-+1", "2025-01-01 through 2025-02-01"):
                        with self.subTest(date=date), self.assertRaisesRegex(ValueError, "question_date"):
                            search("needle", question_date=date)
                with self.assertRaisesRegex(TypeError, "hybrid"):
                    engine.search("needle", hybrid=True)
            finally:
                engine.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                engine.search("needle", question_date="invalid")

    @unittest.skipUnless(TOKENIZERS, "requires the Python extension and tokenizers")
    def test_engine_compacts_existing_vectors_and_reopens_with_compact_writes(self):
        from memoryh_store import MemoryEngine, Store

        assets = Path(TOKENIZERS)
        callbacks = self.needle_callbacks()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"MEMORYH_DERIVED_VIEWS": "0"}):
            def open_engine(**kwargs):
                return MemoryEngine(tmp, assets / "qwen", assets / "yuanbao", Path(tmp) / "absent-ort",
                                    callbacks=callbacks, embedding_space="needle-v1", segment_bytes=64, **kwargs)

            with self.assertRaisesRegex(ValueError, "vector_storage"):
                open_engine(vector_storage="int4")
            engine = open_engine()
            try:
                for i in range(3):
                    engine.apply([(str(i), f"note.{i}", "", f"needle {i}", None)])
                sealed = engine.compact_sealed_vectors(keep_recent_fp32=1)
                self.assertEqual(sealed["compacted_segments"], 1)
                self.assertEqual(sealed["compacted_vectors"], 1)
                self.assertLess(sealed["bytes_after"], sealed["bytes_before"])
                self.assertEqual(engine.compact_vectors()["compacted_vectors"], 2)
            finally:
                engine.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                engine.compact_vectors()
            plain = Store(tmp)
            try:
                with self.assertRaisesRegex(ValueError, "embedding model"):
                    plain.apply([("bad", "note.0", "", "overwrite", "0")])
                self.assertIn(("0", "note.0"), plain.visible_keys())
                self.assertIsNone(plain.read("bad"))
            finally:
                plain.close()
            engine = open_engine(vector_storage="compact_sq8")
            try:
                engine.apply([("3", "note.3", "", "needle 3", None)])
                self.assertEqual(engine.compact_vectors()["compacted_vectors"], 0)
                self.assertEqual(engine.get_at("note.0", 1)["body"], "needle 0")
                self.assertEqual({r[0] for r in engine.search("needle", 4)}, {"0", "1", "2", "3"})
            finally:
                engine.close()

    @unittest.skipUnless(TOKENIZERS, "requires the Python extension and tokenizers")
    def test_host_inference_with_only_tokenizers(self):
        from memoryh_store import FP16_MARKER, MemoryEngine

        assets = Path(TOKENIZERS)
        observed = set()

        def embed(request):
            observed.add("embedding")
            self.assertGreater(request["timeout_s"], 0)
            for text in request["texts"]:
                if text.startswith("assistant:"):
                    self.assertIn("…", text)
                    self.assertTrue(text.endswith("tail"))
            return [[2.] + [0.] * 1023 for _ in request["texts"]]

        def rank(request):
            observed.add("rerank")
            self.assertTrue(request["instruction"])
            return [7. if "needle" in doc else -2. for _, doc in request["pairs"]]

        def plan(request):
            return {"intent": "lookup", "keywords": ["needle", "item"],
                    "subquestions": [], "bridge_needed": False}

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"MEMORYH_DERIVED_VIEWS": "0"}):
            calls = {role: ("remote_api", cb) for role, cb in [("embedding", embed), ("rerank", rank), ("plan", plan)]}
            store = MemoryEngine(tmp, assets / "qwen", assets / "yuanbao", Path(tmp) / "absent-ort",
                                 callbacks=calls, embedding_space=FP16_MARKER)
            try:
                text = "assistant: needle " + "notes " * 1500 + "tail"
                store.apply([("raw", "D0:0", "2025-01-01", text, None),
                             ("later", "D1:0", "2025-08-01", "user: future needle", None)])
                result = store.search("Which needle?", 3, question_date="2025-02-01")
                self.assertEqual([r[0] for r in result], ["raw"])
                self.assertIn(text, result[0])
                self.assertEqual(observed, {"embedding", "rerank"})
                store.retract("D0:0", "raw")
                self.assertEqual(store.search("Which needle?", 3, question_date="2025-02-01"), [])
            finally:
                store.close()
