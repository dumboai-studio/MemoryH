//! SDK-only reads. Keep Graph Beta out of the server operation registry.
use super::{MemoryService, ServiceError, backend::query_context, opt_str, opt_u64, req_str};
use crate::engine::{MemoryEngine, QueryContext};
use serde_json::{Map, Value, json};

impl MemoryService {
    fn graph_query(
        &self,
        args: &Map<String, Value>,
        fields: &[&str],
        default_limit: u64,
    ) -> Result<(&MemoryEngine, QueryContext, usize), ServiceError> {
        let engine = self.engine().ok_or("Graph Beta requires engine mode")?;
        for field in args.keys() {
            if !matches!(
                field.as_str(),
                "namespace" | "tags" | "question_date" | "as_of_ms" | "limit"
            ) && !fields.contains(&field.as_str())
            {
                return Err(format!("unsupported parameter `{field}`").into());
            }
        }
        let context = query_context(args, self.query_filter(args)?)?;
        let limit = opt_u64(args, "limit")?.unwrap_or(default_limit);
        let limit = usize::try_from(limit).map_err(|_| "limit must be between 1 and 100")?;
        Ok((engine, context, limit))
    }

    /// **Beta**. Browse or expand a graph page, using the service namespace by default.
    pub fn graph(&self, args: &Map<String, Value>) -> Result<Value, ServiceError> {
        let (engine, context, limit) = self.graph_query(args, &["node_id", "after"], 100)?;
        let node = opt_str(args, "node_id")?;
        let after = opt_str(args, "after")?.unwrap_or_default();
        let page = engine.graph(node.as_deref(), &after, limit, &context)?;
        Ok(json!(page))
    }

    /// **Beta**. Find originals sharing a topic or entity with a visible version.
    pub fn related(&self, args: &Map<String, Value>) -> Result<Value, ServiceError> {
        let (engine, context, limit) = self.graph_query(args, &["memory_id"], 10)?;
        let id = req_str(args, "memory_id")?;
        Ok(json!(engine.related(&id, limit, &context)?))
    }
}
