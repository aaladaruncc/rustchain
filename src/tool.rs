use async_trait::async_trait;
use serde_json::Value;
use std::fmt::Debug;

/// A trait representing a tool that an agent can use.
#[async_trait]
pub trait Tool: Send + Sync + Debug {
    /// The name of the tool (e.g., "calculator").
    fn name(&self) -> &str;

    /// A description of what the tool does and how to use it.
    fn description(&self) -> &str;

    /// Execute the tool with the given input.
    async fn call(&self, input: Value) -> Result<Value, anyhow::Error>;
}
